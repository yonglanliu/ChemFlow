"""Orchestration: two clicked heads -> LinkInvent -> scored, ranked linker list.

This is the single entry point used by the CLI and by both desktop dialogs.
"""

from __future__ import annotations

import csv
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

from chemflow.generative.reinvent.config import DEFAULTS, _deep_merge, build_toml, validate_config
from chemflow.generative.reinvent.linker.fit3d import FitContext, fit_candidates, mark_not_fitted
from chemflow.generative.reinvent.linker.heads import HeadSpec, warhead_line
from chemflow.generative.reinvent.linker.results import LinkerCandidate, read_candidates
from chemflow.generative.reinvent.linker.scores import (
    FIT_COLUMNS,
    LINKER_COLUMNS,
    PROPERTY_COLUMNS,
    format_value,
    score_candidates,
)
from chemflow.generative.reinvent.run import build_command, find_results, stage_inputs


@dataclass
class DesignOptions:
    reinvent_command: str             # full path to the `reinvent` executable
    prior_file: str                   # linkinvent.prior
    workdir: str
    out_dir: str = "linker_design"
    num_smiles: int = 200             # linkers sampled for this warhead pair
    device: str = "cpu"
    seed: int | None = 42
    sample_strategy: str = "multinomial"
    min_length: int | None = None     # keep linkers with at least this many bonds (None = any)
    max_length: int | None = None     # ... and at most this many
    min_rings: int | None = None      # rings in the linker (1/1 = exactly one ring)
    max_rings: int | None = None
    want_in_window: int = 0           # >0: resample with new seeds until this many fit the window
    max_rounds: int = 12              # ... giving up after this many rounds
    sdf_path: str | None = None       # cumulative SDF; "" disables, None = <out_dir>/sampled_linkers.sdf
    fit_workers: int | None = None    # processes for the 3D fit; None/0 = one per core, 1 = serial
    steer: Any = None                 # SteerParams: first steer LinkInvent toward the window (RL)
    reward: Any = None                # RewardParams: pose-/protein-aware reward for that RL run
    protein_xyz: Any = None           # (N, 3) protein heavy-atom coordinates for the pocket term


def _run_reinvent(command: list[str], log: Callable[[str], None]) -> None:
    """Run REINVENT4, streaming its output to ``log``; raise with the tail on failure."""
    # Force the child to flush line-by-line so the GUI shows live progress instead
    # of nothing until the process ends (REINVENT block-buffers stdout otherwise).
    import os as _os

    child_env = dict(_os.environ)
    child_env["PYTHONUNBUFFERED"] = "1"
    try:
        proc = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            bufsize=1, env=child_env,
        )
    except FileNotFoundError as exc:
        from chemflow.generative.reinvent.locate import not_found_message

        raise RuntimeError(not_found_message(command[0])) from exc
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-20:]
        log(line)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"REINVENT4 exited with code {rc}:\n" + "\n".join(tail))


def probe_prior_lengths(head1: HeadSpec, head2: HeadSpec, opts: DesignOptions, *,
                        n: int = 64, log: Callable[[str], None] = print) -> list[int]:
    """Sample a small batch from the prior and return the linker lengths it produces.

    Reinforcement learning can only shift a distribution it can already reach. Measuring what
    the untrained prior does for *these* warheads takes about a minute; discovering the same
    thing after 100 RL steps takes an hour. Returns [] if the probe fails for any reason —
    a probe must never be the thing that stops a run.
    """
    from dataclasses import replace

    from chemflow.generative.reinvent.linker.scores import linker_metrics

    try:
        probe_opts = replace(opts, num_smiles=n, out_dir=str(Path(opts.out_dir) / "probe"),
                             steer=None, reward=None)
        candidates = sample_linkers(head1, head2, probe_opts, log=lambda _line: None)
    except Exception as exc:
        log(f"(length probe skipped: {exc})")
        return []
    lengths = []
    for cand in candidates:
        try:
            value = linker_metrics(cand.linker_smiles).get("linker_length")
        except Exception:
            value = None
        if value is not None:
            lengths.append(int(value))
    return sorted(lengths)


def check_window_reachable(lengths: list[int], lo: int | None, hi: int | None,
                           log: Callable[[str], None] = print) -> None:
    """Compare the requested length window with what the prior actually produces.

    Raises only when the probe sees *nothing* near the window. A window the prior reaches
    rarely is inefficient, not impossible, so that case is a loud warning with the expected
    yield rather than a refusal.
    """
    if not lengths or (lo is None and hi is None):
        return
    median = lengths[len(lengths) // 2]
    in_window = sum(1 for x in lengths
                    if (lo is None or x >= lo) and (hi is None or x <= hi))
    degenerate = sum(1 for x in lengths if x == 0)
    log(f"Length probe — the prior produces {lengths[0]}-{lengths[-1]} bonds "
        f"(median {median}) for this warhead pair; you asked for "
        f"{lo if lo is not None else 0}-{hi if hi is not None else 'any'}.")
    if degenerate > len(lengths) // 2:
        log(f"  WARNING: {degenerate} of {len(lengths)} have length 0 — both attachment points "
            "land on the same atom, i.e. the model is not really building a linker for these "
            "warheads. They are probably too far outside what it was trained on.")
    if in_window:
        rate = in_window / len(lengths)
        log(f"  {in_window} of {len(lengths)} ({rate:.0%}) already fall in the window.")
        if rate < 0.05:
            need = int(1 / rate) * 50
            log(f"  That is rare. Even after steering, expect to sample on the order of {need} "
                "molecules to collect ~50 usable ones — raise 'Linkers to sample' accordingly.")
        return
    if lo is None or lengths[-1] >= lo:
        return                                   # overlaps the window from above
    reach = lengths[-1]
    raise RuntimeError(
        f"The linker length window starts at {lo} bonds but nothing in a {len(lengths)}-molecule "
        f"probe came close — the longest was {reach} bonds (median {median}). Reinforcement "
        "learning shifts a distribution, it cannot invent a regime the model never visits: "
        "every molecule would score zero and the run would learn nothing.\n\n"
        "What works instead, in order:\n"
        "  1. Library search — real linkers of any length, no model needed.\n"
        f"  2. A gentler target: set the window near {reach} bonds first, then raise it in "
        "steps, reusing each steered checkpoint (curriculum).\n"
        "  3. Transfer learning on long linkers, then steer.\n"
        "  4. Choose attachment atoms that face each other, if a shorter span is possible.")


# Columns written by REINVENT4 for each endpoint; the "(raw)" twin holds the untransformed value.
def diagnose_reward(csv_path: str | Path, log: Callable[[str], None] = print) -> dict[str, float]:
    """Report the mean of every reward term over a finished RL run and name the dead ones.

    A term that is ~0 for every molecule contributes no gradient. With several such terms the
    whole run is a no-op, which is invisible from the final score alone — this says which term
    to fix. Returns ``{term: mean}``.
    """
    import csv as _csv

    path = Path(csv_path).expanduser()
    try:
        rows = list(_csv.DictReader(path.open(encoding="utf-8")))
    except OSError as exc:
        log(f"(no reward diagnostic: {exc})")
        return {}
    if not rows:
        return {}
    skip = {"Agent", "Prior", "Target", "Score", "SMILES", "SMILES_state", "Warheads",
            "Linker", "step"}
    terms = [c for c in rows[0] if c not in skip and not c.endswith("(raw)")]
    means: dict[str, float] = {}
    for term in terms + ["Score"]:
        values = []
        for row in rows:
            try:
                values.append(float(row[term]))
            except (TypeError, ValueError):
                continue
        if values:
            means[term] = sum(values) / len(values)
    log(f"Reward diagnostic over {len(rows)} scored molecules:")
    for term, mean in means.items():
        flag = "   <-- DEAD, contributes no gradient" if mean < 0.01 and term != "Score" else ""
        log(f"  mean {term}: {mean:.4f}{flag}")
    dead = [t for t, m in means.items() if m < 0.01 and t != "Score"]
    if dead and means.get("Score", 1.0) < 0.01:
        log("  Every live term is near zero, so the agent had nothing to climb: this run did not "
            "train. Fix the dead terms (loosen their window, or switch them off) before "
            "spending more steps.")
    elif dead:
        log(f"  Dead terms: {', '.join(dead)}. They are dragging the mean down without steering "
            "anything — loosen or disable them.")
    return means


def in_window(candidates, opts: DesignOptions):
    """The candidates that satisfy both the length and the ring window."""
    from chemflow.generative.reinvent.linker.modes import filter_by_length, filter_by_rings

    kept, _ = filter_by_length(candidates, opts.min_length, opts.max_length)
    kept, _ = filter_by_rings(kept, opts.min_rings, opts.max_rings)
    return kept


def sample_rounds(head1: HeadSpec, head2: HeadSpec, opts: DesignOptions, *,
                  log: Callable[[str], None] = print) -> tuple[list, list]:
    """Sample repeatedly with a fresh seed until enough candidates fall inside the window.

    When the window sits in the tail of what the model produces, a single batch is a lottery:
    the same settings yield three usable linkers or none depending only on the seed, and the
    run "fails" for no reason other than bad luck. Each round draws with a different seed and
    the survivors accumulate, so the result depends on the budget rather than the draw.

    Seeds stay reproducible: with a fixed ``opts.seed`` round *r* uses ``seed + r``, so the
    whole sequence repeats exactly. Returns ``(in_window, everything_seen)``.
    """
    from dataclasses import replace

    collected: list = []
    everything: list = []
    seen: set[str] = set()
    want = max(1, int(opts.want_in_window))
    rounds = max(1, int(opts.max_rounds))
    quiet = lambda _line: None

    for round_no in range(1, rounds + 1):
        seed = None if opts.seed is None else int(opts.seed) + round_no - 1
        # Only the first round streams REINVENT's own output; later rounds would bury the log.
        round_log = log if round_no == 1 else quiet
        try:
            batch = sample_linkers(head1, head2, replace(opts, seed=seed), log=round_log)
        except Exception as exc:
            log(f"  round {round_no}: sampling failed ({exc}); stopping here.")
            break
        score_candidates(batch)
        fresh = [c for c in batch if c.protac_smiles not in seen]
        seen.update(c.protac_smiles for c in fresh)
        everything.extend(fresh)
        hits = in_window(fresh, opts)
        collected.extend(hits)
        log(f"  round {round_no}/{rounds} (seed {seed}): {len(fresh)} new unique, "
            f"{len(hits)} in the window — {len(collected)}/{want} collected.")
        if len(collected) >= want:
            log(f"Reached {len(collected)} in-window linkers after {round_no} round(s).")
            break
    else:
        if collected:
            log(f"Budget of {rounds} rounds used: {len(collected)} in-window linkers "
                f"(wanted {want}). Raise 'Linkers to sample' or the round budget for more.")

    if not collected:
        log(f"No linker fell inside the window in {rounds} rounds of "
            f"{opts.num_smiles} samples each ({len(everything)} unique molecules seen). "
            "The window is not in the tail of this model's output — it is outside it.")
    for i, cand in enumerate(collected or everything, start=1):
        cand.index = i
    return collected, everything


def sdf_existing_smiles(path: str | Path) -> set[str]:
    """SMILES already in a cumulative SDF, read textually so RDKit is not needed.

    Scanning the file rather than keeping a sidecar index means the SDF stays the single
    source of truth: delete a molecule from it by hand and the next run writes it again.
    """
    path = Path(path).expanduser()
    if not path.is_file():
        return set()
    found: set[str] = set()
    want = False
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.rstrip("\n")
                if want:
                    if line.strip():
                        found.add(line.strip())
                    want = False
                elif line.startswith("> <protac_smiles>"):
                    want = True
    except OSError:
        return set()
    return found


def embed_molblock(smiles: str, seed: int = 7, max_iters: int = 400) -> str | None:
    """A single 3D conformer of ``smiles`` as a molblock, or ``None``.

    Used for molecules the pocket fit did not pose (everything past ``--fit-top``, and
    anything that failed). A flat depiction is nearly useless downstream — you cannot dock it,
    measure it or look at it in 3D — so the SDF gets real coordinates wherever it can.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.useRandomCoords = True           # large floppy conjugates often need this
        if AllChem.EmbedMolecule(mol, params) != 0:
            return None
        try:                                    # a cheap clean-up; not worth failing over
            AllChem.MMFFOptimizeMolecule(mol, maxIters=max_iters)
        except Exception:
            pass
        return Chem.MolToMolBlock(mol)
    except Exception:
        return None


def _flat_molblock(smiles: str) -> str | None:
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        AllChem.Compute2DCoords(mol)
        return Chem.MolToMolBlock(mol)
    except Exception:
        return None


def _embed_worker(item: tuple[str, int]) -> str | None:
    smiles, seed = item
    return embed_molblock(smiles, seed)


def embed_many(smiles_list: list[str], *, seed: int = 7, n_workers: int | None = None,
               progress: Callable[[int, int], None] | None = None) -> list[str | None]:
    """Embed a list of molecules in parallel, falling back to serial if no pool can start."""
    from chemflow.generative.reinvent.linker.fit3d import resolve_workers

    if not smiles_list:
        return []
    workers = resolve_workers(n_workers, len(smiles_list))
    items = [(s, seed) for s in smiles_list]
    if workers > 1:
        try:
            import concurrent.futures as cf

            out: list[str | None] = []
            with cf.ProcessPoolExecutor(max_workers=workers) as pool:
                for i, block in enumerate(pool.map(_embed_worker, items, chunksize=1), start=1):
                    out.append(block)
                    if progress:
                        progress(i, len(items))
            return out
        except Exception:
            pass                                 # fall through to serial
    out = []
    for i, item in enumerate(items, start=1):
        out.append(_embed_worker(item))
        if progress:
            progress(i, len(items))
    return out


def append_sampled_sdf(candidates: Sequence[LinkerCandidate], path: str | Path, *,
                       source: str = "", geometry: str = "pose", seed: int = 7,
                       n_workers: int | None = None,
                       log: Callable[[str], None] = print) -> int:
    """Append the sampled molecules to one cumulative SDF; return how many were new.

    Every run of a campaign adds to the same file, so the SDF is the running record of
    everything generated for this target. Molecules already present (by assembled SMILES) are
    skipped, so re-running or resuming never duplicates.

    ``geometry`` decides what a molecule WITHOUT a fitted pose gets:

    * ``"pose"`` (default) — a flat depiction, clearly flagged. A free 3D conformer would sit
      in an arbitrary frame with no relation to the protein: it *looks* like a pose while
      being meaningless, which is worse than an obviously-2D record.
    * ``"embed"`` — a free 3D conformer anyway, labelled ``embedded-3d (not a pose)``. Useful
      when you want 3D structures for their own sake, not placed in the pocket.
    * ``"2d"`` / ``"skip"`` — flat, or left out entirely.

    Molecules that WERE fitted always keep their fitted coordinates, which are in the
    protein's frame.
    """
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = sdf_existing_smiles(path)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    fresh = [c for c in candidates if c.protac_smiles not in seen]
    skipped = len(candidates) - len(fresh)

    # Molecules the pocket fit already posed keep those coordinates: they are the ones that
    # mean something, since they sit in the protein.
    need_geometry = [c for c in fresh if not c.fit_molblock]
    blocks_for: dict[int, str | None] = {}
    if need_geometry and geometry == "embed":
        log(f"Generating 3D coordinates for {len(need_geometry)} molecules without a fitted "
            "pose...")
        embedded = embed_many([c.protac_smiles for c in need_geometry], seed=seed,
                              n_workers=n_workers,
                              progress=make_progress("3D embed", log))
        for cand, block in zip(need_geometry, embedded):
            blocks_for[id(cand)] = block
    elif need_geometry and geometry == "2d":
        for cand in need_geometry:
            blocks_for[id(cand)] = _flat_molblock(cand.protac_smiles)
    elif need_geometry and geometry == "pose":
        # No pose means no 3D: a conformer in an arbitrary frame is not a pose.
        for cand in need_geometry:
            blocks_for[id(cand)] = _flat_molblock(cand.protac_smiles)

    out_blocks: list[str] = []
    counts = {"fitted": 0, "embedded": 0, "2d": 0, "failed": 0}
    for cand in fresh:
        if cand.fit_molblock:
            # Fitted coordinates are in the protein's frame — the only real poses here.
            block = cand.fit_molblock
            kind = ("pocket-fit" if cand.scores.get("fit_status") == "clash-free"
                    else f"in-frame ({cand.scores.get('fit_status') or 'fitted'})")
            counts["fitted"] += 1
        else:
            block = blocks_for.get(id(cand))
            if geometry == "skip":
                continue
            kind = "embedded-3d (not a pose)" if geometry == "embed" else "2d-no-pose"
            if block is None and geometry == "embed":
                block = _flat_molblock(cand.protac_smiles)
                kind = "2d-no-pose"
            counts["embedded" if kind.startswith("embedded") else "2d"] += 1
        if block is None:
            counts["failed"] += 1
            continue
        seen.add(cand.protac_smiles)
        fields = {
            "id": cand.id,
            "protac_smiles": cand.protac_smiles,
            "linker_smiles": cand.linker_smiles,
            "warheads": cand.warheads,
            "nll": "" if cand.nll is None else f"{cand.nll:.4f}",
            "geometry": kind,
            "posed_3d": "yes" if cand.fit_molblock else "no",
            "generated": stamp,
        }
        if source:
            fields["source"] = source
        for key, value in cand.scores.items():
            if value is not None and not isinstance(value, (list, dict)):
                fields[key] = str(value)
        text = block.rstrip("\n")
        # Always set the molblock title to the id, so every record is identifiable by name
        # in any viewer rather than showing RDKit's blank or placeholder line.
        lines = text.split("\n")
        if lines:
            lines[0] = cand.id
        text = "\n".join(lines)
        props = "".join(f"> <{k}>\n{v}\n\n" for k, v in fields.items())
        out_blocks.append(f"{text}\n{props}$$$$\n")

    if out_blocks:
        with path.open("a", encoding="utf-8") as handle:
            handle.write("".join(out_blocks))
    detail = (f"{counts['fitted']} posed in the pocket, {counts['embedded']} embedded in 3D, "
              f"{counts['2d']} flat")
    if counts["failed"]:
        detail += f", {counts['failed']} unwritable"
    log(f"Cumulative SDF: +{len(out_blocks)} new ({detail})"
        + (f", {skipped} already present" if skipped else "")
        + f" -> {len(seen)} molecules in {path}")
    return len(out_blocks)


def make_progress(label: str, log: Callable[[str], None] = print, *,
                  interval: float = 10.0) -> Callable[[int, int], None]:
    """A ``(done, total)`` callback that logs ``[label] 12/50 (24%)`` as work proceeds.

    Throttled by wall-clock, not by count: a batch job's ``.out`` wants a heartbeat every so
    often, not 500 lines. The first and last updates always print, so the log shows the run
    starting and finishing even when it is quicker than one interval.
    """
    import time

    state = {"last": 0.0, "started": False}

    def report(done: int, total: int) -> None:
        now = time.monotonic()
        last = done >= total
        if not (state["started"] and not last and now - state["last"] < interval):
            state["started"] = True
            state["last"] = now
            pct = (100.0 * done / total) if total else 100.0
            log(f"[{label}] {done}/{total} ({pct:.0f}%)" + (" done" if last else ""))

    return report


def substitutable_atoms(mol) -> list[int]:
    """Heavy atoms carrying at least one hydrogen, i.e. places a linker could attach."""
    from rdkit import Chem

    work = mol if any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()) else Chem.AddHs(mol)
    return [a.GetIdx() for a in work.GetAtoms()
            if a.GetAtomicNum() > 1
            and any(n.GetAtomicNum() == 1 for n in a.GetNeighbors())]


def _matching_atoms(mol, protac, name: str) -> set[int]:
    """Which attachment atoms of ``mol`` are consistent with this assembled molecule.

    A warhead built at the right atom carries its ``*`` where the linker is, so it
    matches the molecule as a substructure. Built at any other atom the ``*`` would
    have to land on a hydrogen position, which is not an atom of the molecule, and
    the match fails. So the molecule itself identifies its own attachment point.
    """
    from chemflow.generative.reinvent.linker import fit3d
    from chemflow.generative.reinvent.linker.heads import make_head

    found: set[int] = set()
    for idx in substitutable_atoms(mol):
        try:
            head = make_head(mol, idx, name=name)
        except (ValueError, RuntimeError):
            continue
        if fit3d._head_matches(protac, head):
            found.add(idx)
    return found


def infer_attachment_atoms(mol1, mol2, entries, *, probe: int = 5,
                           log: Callable[[str], None] = print) -> tuple[int, int]:
    """Recover both attachment atoms from molecules that already contain the linker.

    Asking for ``--atom1/--atom2`` here would be asking for something the input
    already states: every molecule has both warheads bonded to a linker, so the
    bonds that join them *are* the answer.

    Several molecules are checked and the answers intersected, so one odd entry
    cannot decide it. Symmetry can leave more than one equally valid atom; the
    lowest index is taken and the ambiguity is reported rather than hidden.
    """
    from rdkit import Chem

    agreed1: set[int] | None = None
    agreed2: set[int] | None = None
    used = 0
    for smiles, _name in entries:
        if used >= probe:
            break
        protac = Chem.MolFromSmiles(smiles)
        if protac is None:
            continue
        found1 = _matching_atoms(mol1, protac, "head1")
        found2 = _matching_atoms(mol2, protac, "head2")
        if not found1 or not found2:
            continue                      # this molecule lacks a warhead; skip it
        used += 1
        agreed1 = found1 if agreed1 is None else (agreed1 & found1) or agreed1
        agreed2 = found2 if agreed2 is None else (agreed2 & found2) or agreed2

    if not agreed1 or not agreed2:
        raise ValueError(
            "could not work out where the linker attaches: none of the first "
            f"{probe} molecules contain both warheads as given. Check that "
            "--head1-file/--head2-file are the warheads these molecules were built "
            "from, or pass --atom1/--atom2 explicitly."
        )
    atom1, atom2 = min(agreed1), min(agreed2)
    log(f"attachment atoms read from the molecules themselves: "
        f"--atom1 {atom1} --atom2 {atom2} (agreed across {used} molecule(s))")
    for label, agreed, chosen in (("head1", agreed1, atom1), ("head2", agreed2, atom2)):
        if len(agreed) > 1:
            log(f"  {label}: {sorted(agreed)} all match (symmetry); using {chosen}")
    return atom1, atom2


def extract_linker_smiles(protac_smiles: str, head1: HeadSpec, head2: HeadSpec) -> str | None:
    """The linker of an existing molecule, as a SMILES with two ``*`` attachment points.

    The reverse of assembling: locate both warheads inside the molecule, delete them, and
    leave a dummy atom where each was attached. That makes a molecule from anywhere — a file
    of designs, a vendor list, a previous run — scorable with exactly the same linker metrics
    as a generated one.
    """
    try:
        from rdkit import Chem

        from chemflow.generative.reinvent.linker import fit3d

        protac = Chem.MolFromSmiles(protac_smiles)
        if protac is None:
            return None
        chosen = fit3d._choose_matches(protac, head1, head2)
        if chosen is None:
            return None
        rw = Chem.RWMol(protac)
        drop: set[int] = set()
        for head, match in zip((head1, head2), chosen):
            dummy = next(a.GetIdx() for a in head.mol.GetAtoms() if a.GetAtomicNum() == 0)
            attach = head.mol.GetAtomWithIdx(dummy).GetNeighbors()[0].GetIdx()
            # The warhead atom the linker is bonded to becomes the '*'; the rest of the
            # warhead goes away.
            stub = int(match[attach])
            atom = rw.GetAtomWithIdx(stub)
            atom.SetAtomicNum(0)
            atom.SetIsAromatic(False)
            atom.SetFormalCharge(0)
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(0)
            for bond in atom.GetBonds():
                bond.SetBondType(Chem.BondType.SINGLE)
                bond.SetIsAromatic(False)
            drop |= (fit3d._real_atoms(head, match) - {stub})
        for idx in sorted(drop, reverse=True):
            rw.RemoveAtom(idx)
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        smiles = Chem.MolToSmiles(mol, isomericSmiles=False)
        return smiles if smiles.count("*") == 2 else None
    except Exception:
        return None


def _read_sdf_molecules(path: Path, limit: int | None) -> list[tuple[str, str]]:
    """Distinct molecules in an SDF, as ``[(smiles, name), ...]``.

    A conformer file holds many records per molecule. Each distinct molecule must
    appear once, or the same linker is scored several times and the counts in
    every summary are wrong.
    """
    from rdkit import Chem

    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for i, mol in enumerate(Chem.SDMolSupplier(str(path), removeHs=False), 1):
        if mol is None:
            continue
        smiles = Chem.MolToSmiles(Chem.RemoveHs(Chem.Mol(mol)))
        if smiles in seen:
            continue
        seen.add(smiles)
        name = (mol.GetProp("_Name").strip() if mol.HasProp("_Name") else "") or f"mol{i:05d}"
        out.append((smiles, name))
        if limit and len(out) >= limit:
            break
    return out


def read_smiles_file(path: str | Path, limit: int | None = None) -> list[tuple[str, str]]:
    """``[(smiles, name), ...]`` from a .smi / .csv / .txt / .sdf of complete molecules."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"molecule file not found: {path}")
    if path.suffix.lower() in (".sdf", ".sd", ".mol"):
        return _read_sdf_molecules(path, limit)
    out: list[tuple[str, str]] = []
    delim = "," if path.suffix.lower() == ".csv" else None
    for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        parts = [p for p in (text.split(delim) if delim else text.split()) if p]
        if not parts:
            continue
        smiles = parts[0].strip()
        if smiles.lower() in ("smiles", "smi"):
            continue                                   # a header row
        out.append((smiles, parts[1].strip() if len(parts) > 1 else f"mol{i:05d}"))
        if limit and len(out) >= limit:
            break
    return out


def candidates_from_smiles(entries: Sequence[tuple[str, str]], head1: HeadSpec, head2: HeadSpec,
                           *, log: Callable[[str], None] = print) -> list[LinkerCandidate]:
    """Turn a list of complete molecules into candidates, recovering each linker."""
    candidates: list[LinkerCandidate] = []
    unmatched = 0
    for smiles, name in entries:
        linker = extract_linker_smiles(smiles, head1, head2)
        if linker is None:
            unmatched += 1
            continue
        cand = LinkerCandidate(index=len(candidates) + 1, protac_smiles=smiles,
                               linker_smiles=linker,
                               warheads=f"{head1.smiles}|{head2.smiles}")
        cand.scores["source_name"] = name
        candidates.append(cand)
    if unmatched:
        log(f"{unmatched} of {len(entries)} molecules do not contain both warheads and were "
            "skipped — check that these are the same two warheads the molecules were built from.")
    return candidates


def design_from_molecules(head1: HeadSpec, head2: HeadSpec, molecules: str | Path, *,
                          models=None, fit: FitContext | None = None, fit_top: int = 50,
                          min_length: int | None = None, max_length: int | None = None,
                          min_rings: int | None = None, max_rings: int | None = None,
                          sdf_path: str | None = None, fit_workers: int | None = None,
                          limit: int | None = None,
                          log: Callable[[str], None] = print,
                          progress: Callable[[int, int], None] | None = None,
                          ) -> list[LinkerCandidate]:
    """Score and 3D-fit molecules you already have, instead of generating new ones."""
    entries = read_smiles_file(molecules, limit)
    log(f"{len(entries)} molecules in {Path(molecules).name}")
    candidates = candidates_from_smiles(entries, head1, head2, log=log)
    if not candidates:
        return candidates
    log(f"scoring {len(candidates)} molecules...")
    score_candidates(candidates, models=models)
    if any(v is not None for v in (min_length, max_length, min_rings, max_rings)):
        from chemflow.generative.reinvent.linker.modes import apply_linker_filters

        candidates = apply_linker_filters(candidates, min_length=min_length,
                                          max_length=max_length, min_rings=min_rings,
                                          max_rings=max_rings, log=log)
    if fit is not None and fit_top > 0:
        subset = candidates[:fit_top]
        from chemflow.generative.reinvent.linker.fit3d import resolve_workers

        workers = resolve_workers(fit_workers, len(subset))
        log(f"3D pocket fit for the top {len(subset)} molecules"
            + (f" on {workers} processes..." if workers > 1 else " (serial)..."))
        fit_candidates(subset, fit, progress=progress or make_progress("3D fit", log),
                       n_workers=fit_workers)
        mark_not_fitted(candidates[fit_top:], f"outside the best {fit_top} fitted")
        summarize_fit(subset, log)
    if sdf_path != "":
        target = sdf_path or (Path(molecules).parent / "sampled_linkers.sdf")
        try:
            append_sampled_sdf(candidates, target, source=Path(molecules).name,
                               n_workers=fit_workers, log=log)
        except Exception as exc:
            log(f"warning: could not append to the cumulative SDF ({exc})")
    return candidates


def steer_linkers(head1: HeadSpec, head2: HeadSpec, opts: DesignOptions, *,
                  log: Callable[[str], None] = print) -> str:
    """Fine-tune LinkInvent toward ``opts``' length / ring window; return the checkpoint path.

    REINVENT4 cannot restrain linker length at sampling time, so the generator itself is
    trained with reinforcement learning against ``FragmentEffectiveLength`` (and
    ``FragmentNumRings``). Sampling the returned checkpoint then yields linkers concentrated
    in the window instead of a broad set that is trimmed afterwards.
    """
    from chemflow.generative.reinvent.linker.steer import (
        RL_OVERRIDES, SteerParams, conflicting_terms, describe, learning_strategy, reward_stage,
        steering_stage)

    params = opts.steer if opts.steer is not None else SteerParams()
    if opts.min_length is not None or opts.max_length is not None:
        # Cheap reality check before the expensive loop.
        log("Checking what the prior produces for these warheads before training…")
        check_window_reachable(
            probe_prior_lengths(head1, head2, opts, log=log), opts.min_length, opts.max_length,
            log=log)
    workdir = Path(opts.workdir).expanduser().resolve()
    base = Path(opts.out_dir)
    base = base if base.is_absolute() else workdir / base
    rl_dir = base / "steer"
    warheads = write_warheads(head1, head2, rl_dir / "warheads.smi")
    scorers: list[dict] = []
    if opts.reward is not None:
        # Pose-aware reward: the scorer subprocess needs both poses (and the protein atoms).
        import sys

        from chemflow.generative.reinvent.linker import geom_reward

        heads_file, protein_file = geom_reward.heads_to_file(head1, head2, opts.protein_xyz, rl_dir)
        if opts.reward.pose is None:
            opts.reward.pose = geom_reward.PoseRewardParams()
        stage, scorers = reward_stage(
            opts.min_length, opts.max_length, min_rings=opts.min_rings, max_rings=opts.max_rings,
            params=params, reward=opts.reward, heads_file=str(heads_file),
            protein_file=str(protein_file) if protein_file else None, python=sys.executable)
        if opts.reward.pocket and not protein_file:
            log("No protein loaded: the pocket-clearance term is skipped (geometry only).")
        for note in conflicting_terms(opts.min_length, opts.reward):
            log(f"Dropped a reward term that fights this target: {note}.")
    else:
        stage = steering_stage(opts.min_length, opts.max_length,
                               min_rings=opts.min_rings, max_rings=opts.max_rings, params=params)
    chkpt = rl_dir / stage["chkpt_file"]
    for stale in (chkpt, *rl_dir.glob("staged_learning*.csv")):
        try:
            stale.unlink()
        except OSError:
            pass
    conf: dict[str, Any] = _deep_merge(DEFAULTS, {
        "model": "linkinvent",
        "run_type": "staged_learning",
        "reinvent_command": opts.reinvent_command,
        "prior_file": str(Path(opts.prior_file).expanduser()),
        "smiles_file": str(warheads),
        "batch_size": int(params.batch_size),
        "device": opts.device,
        "seed": opts.seed,
        "workdir": str(workdir),
        "out_dir": str(rl_dir),
        "stages": [stage],
    })
    conf["stages"] = [stage]                   # lists replace, never merge
    conf["chemflow_scorers"] = scorers
    conf["learning_strategy"] = learning_strategy(params)
    conf.update(RL_OVERRIDES)                  # e.g. no scaffold diversity filter while steering
    validate_config(conf)
    toml_path, out = stage_inputs(conf)
    command = build_command(conf, toml_path, out)
    log(describe(opts.min_length, opts.max_length, params))
    log(f"Reward aggregation: {params.aggregation} (partial credit, so the agent still has a "
        "gradient when the pose terms start near zero).")
    if opts.reward is not None:
        terms = [c["endpoint_name"] if "endpoint_name" in c else c["name"]
                 for c in stage["scoring"]["components"]] + [s["name"] for s in scorers]
        log("Reward terms: " + ", ".join(terms))
    log(f"RL settings file (open it to check every parameter): {toml_path}")
    log("Steering can take several minutes on a CPU (a GPU is much faster); the average "
        "score printed per step should rise toward the stop score.")
    log("running: " + " ".join(command))
    _run_reinvent(command, log)
    summary = Path(out) / "staged_learning_1.csv"
    if summary.is_file():
        diagnose_reward(summary, log)          # says which reward terms were dead
    if not chkpt.is_file() or chkpt.stat().st_size == 0:
        raise RuntimeError(
            f"RL finished but wrote no checkpoint ({chkpt}); see {Path(out) / 'reinvent.log'}")
    log(f"Steered model saved: {chkpt.name}")
    return str(chkpt)


def write_warheads(head1: HeadSpec, head2: HeadSpec, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(warhead_line(head1, head2) + "\n", encoding="utf-8")
    return path


def sample_linkers(
    head1: HeadSpec,
    head2: HeadSpec,
    opts: DesignOptions,
    *,
    log: Callable[[str], None] = print,
) -> list[LinkerCandidate]:
    """Run LinkInvent sampling for the warhead pair; return candidates by NLL."""
    workdir = Path(opts.workdir).expanduser().resolve()
    out_dir = Path(opts.out_dir)
    out_dir = out_dir if out_dir.is_absolute() else workdir / out_dir
    warheads = write_warheads(head1, head2, out_dir / "inputs" / "warheads.smi")

    conf: dict[str, Any] = _deep_merge(DEFAULTS, {
        "model": "linkinvent",
        "run_type": "sampling",
        "reinvent_command": opts.reinvent_command,
        "prior_file": str(Path(opts.prior_file).expanduser()),
        "smiles_file": str(warheads),
        "num_smiles": int(opts.num_smiles),
        "device": opts.device,
        "seed": opts.seed,
        "sample_strategy": opts.sample_strategy,
        "workdir": str(workdir),
        "out_dir": str(out_dir),
    })
    validate_config(conf)
    toml_path, out = stage_inputs(conf)
    # Remove the previous run's result: REINVENT4 can exit 0 after logging an error, and a
    # leftover sampling.csv would then be read as if it were this run's output.
    stale = Path(out) / "sampling.csv"
    if stale.exists():
        try:
            stale.unlink()
        except OSError as exc:
            log(f"warning: could not remove the previous {stale.name}: {exc}")
    command = build_command(conf, toml_path, out)
    log(f"sampling seed: {opts.seed if opts.seed is not None else 'random (none passed)'}")
    log(f"warheads: {warhead_line(head1, head2)}")
    log("running: " + " ".join(command))
    log("Loading the LinkInvent model — this can take a minute on the first run…")
    _run_reinvent(command, log)

    results = find_results(conf, out)
    if not results:
        raise RuntimeError(
            f"REINVENT4 produced no result file; see {out / 'reinvent.log'}"
        )
    stats: dict[str, int] = {}
    candidates = read_candidates(results[0], stats=stats)
    log(f"{len(candidates)} unique valid linkers")
    if stats.get("rows") is not None:
        log(f"  REINVENT4 returned {stats['rows']} of the {opts.num_smiles} requested "
            f"(its own duplicate filter removes the rest); of those {stats['invalid']} were "
            f"invalid and {stats['duplicates']} duplicates.")
        if len(candidates) < 0.8 * opts.num_smiles:
            log("  The model keeps proposing the same linkers for this warhead pair. Raise "
                "'Linkers to sample', or use a transformer prior / library search for more "
                "diversity.")
    return candidates


def design_linkers(
    head1: HeadSpec,
    head2: HeadSpec,
    opts: DesignOptions,
    *,
    models: Sequence[dict[str, Any]] | None = None,
    fit: FitContext | None = None,
    fit_top: int = 50,
    log: Callable[[str], None] = print,
    progress: Callable[[int, int], None] | None = None,
) -> list[LinkerCandidate]:
    """Sample, score and (optionally) 3D-check linkers for the two heads.

    ``fit_top`` limits the 3D fit to the best-ranked candidates by NLL, since it
    is the slow step. Candidates beyond that keep ``fit_*`` scores of ``None``.
    """
    steerable = (opts.steer is not None and (opts.reward is not None or any(
        v is not None for v in (opts.min_length, opts.max_length, opts.min_rings, opts.max_rings))))
    from dataclasses import replace

    # Numbered stages so a batch .out reads as a sequence rather than a wall of text.
    total_stages = (1 if steerable else 0) + 2 + (1 if (fit is not None and fit_top > 0) else 0)
    stage = {"n": 0}

    def banner(text: str) -> None:
        stage["n"] += 1
        log(f"\n[{stage['n']}/{total_stages}] {text}")

    sampling_opts = opts
    if steerable:
        banner("steering: training the model toward the window")
        checkpoint = steer_linkers(head1, head2, opts, log=log)
        sampling_opts = replace(opts, prior_file=checkpoint)

    has_window = any(v is not None for v in
                     (opts.min_length, opts.max_length, opts.min_rings, opts.max_rings))
    if has_window and opts.want_in_window > 0:
        # Resample with a fresh seed until enough land in the window: whether a rare window is
        # hit at all is otherwise down to the draw, not the settings.
        banner(f"sampling in rounds until {opts.want_in_window} linkers fall inside the window "
               f"(up to {opts.max_rounds} rounds of {opts.num_smiles})")
        collected, everything = sample_rounds(head1, head2, sampling_opts, log=log)
        candidates = collected or everything
        banner(f"scoring {len(candidates)} molecules")
        score_candidates(candidates, models=models)   # model scores; metrics already computed
        if not collected:
            from chemflow.generative.reinvent.linker.modes import apply_linker_filters

            candidates = apply_linker_filters(
                candidates, min_length=opts.min_length, max_length=opts.max_length,
                min_rings=opts.min_rings, max_rings=opts.max_rings, log=log)
    else:
        banner(f"sampling {opts.num_smiles} molecules"
               + (" from the steered model" if steerable else ""))
        candidates = sample_linkers(head1, head2, sampling_opts, log=log)
        banner(f"scoring {len(candidates)} molecules")
        score_candidates(candidates, models=models)
        if has_window:
            from chemflow.generative.reinvent.linker.modes import apply_linker_filters

            candidates = apply_linker_filters(
                candidates, min_length=opts.min_length, max_length=opts.max_length,
                min_rings=opts.min_rings, max_rings=opts.max_rings, log=log)
    if fit is not None and fit_top > 0:
        subset = candidates[:fit_top]
        from chemflow.generative.reinvent.linker.fit3d import resolve_workers

        workers = resolve_workers(opts.fit_workers, len(subset))
        banner(f"3D pocket fit for the top {len(subset)} linkers"
               + (f" on {workers} processes" if workers > 1 else " (serial)"))
        # With no caller-supplied callback, still emit a heartbeat: this is the slow stage and
        # a batch log that goes quiet for an hour is indistinguishable from a hung job.
        fit_candidates(subset, fit, progress=progress or make_progress("3D fit", log),
                       n_workers=opts.fit_workers)
        mark_not_fitted(candidates[fit_top:], f"outside the best {fit_top} fitted")
        summarize_fit(subset, log)
    # Last, so posed molecules go in with their 3D coordinates rather than a flat depiction.
    if opts.sdf_path != "":
        target = opts.sdf_path or (Path(opts.out_dir) / "sampled_linkers.sdf")
        try:
            append_sampled_sdf(candidates, target,
                               source=Path(opts.prior_file).name, log=log)
        except Exception as exc:                 # never lose a finished run over bookkeeping
            log(f"warning: could not append to the cumulative SDF ({exc})")
    return candidates


def length_vs_fit(subset: Sequence[LinkerCandidate]) -> list[tuple[int, int, int]]:
    """``[(linker length in bonds, closed, tried), ...]`` sorted by length.

    The hard reach bound only catches linkers that are *provably* too short --
    fully extended, which no real chain is. The honest answer to "is my linker
    long enough" comes from the run itself: at what length do closures start
    succeeding. A clean break between failing short linkers and succeeding long
    ones is a length problem; failures scattered across all lengths are not.
    """
    from chemflow.generative.reinvent.linker import fit3d

    buckets: dict[int, list[int]] = {}
    for cand in subset:
        length = cand.scores.get("linker_length")
        status = cand.scores.get("fit_status")
        if length is None or status in (None, fit3d.STATUS_SKIPPED, fit3d.STATUS_ERROR):
            continue
        closed = status in (fit3d.STATUS_CLEAR, fit3d.STATUS_CLASH)
        buckets.setdefault(int(length), []).append(1 if closed else 0)
    return [(length, sum(hits), len(hits)) for length, hits in sorted(buckets.items())]


def report_length_vs_fit(subset: Sequence[LinkerCandidate],
                         log: Callable[[str], None] = print) -> None:
    """Log where closures start working, when that is what separates the results."""
    rows = length_vs_fit(subset)
    if len(rows) < 2:
        return                                  # one length tells you nothing
    log("  closure by linker length (bonds: closed/tried)")
    log("    " + "  ".join(f"{length}: {hit}/{total}" for length, hit, total in rows))
    closed = [length for length, hit, _total in rows if hit]
    failed = [length for length, hit, _total in rows if not hit]
    if closed and failed and min(closed) > max(failed):
        log(f"  every linker of {min(closed)} bonds or more closed and every shorter one "
            f"failed: this is a LENGTH problem, so widen the window rather than sampling "
            f"harder.")
    elif closed:
        log(f"  closures occur from {min(closed)} bonds upward but not consistently: "
            f"length is not the only thing deciding it.")


def report_pose_yield(subset: Sequence[LinkerCandidate],
                      log: Callable[[str], None] = print) -> None:
    """Log how many usable poses the sampling actually produced per attempt.

    "I sampled 200 — how many poses did I get?" is the question that decides
    whether to raise the budget, and it cannot be read off the settings: a
    molecule abandoned early tried fewer than ``--n-confs``, and most attempts
    fail on a marginal linker. So report kept and tried as measured.
    """
    pairs = [(c.scores.get("fit_n_conformers"), c.scores.get("fit_attempts"))
             for c in subset]
    pairs = [(int(k), int(t)) for k, t in pairs
             if isinstance(k, int) and isinstance(t, int) and t > 0]
    if not pairs:
        return
    kept = sum(k for k, _t in pairs)
    tried = sum(t for _k, t in pairs)
    rates = sorted(k / t for k, t in pairs)
    median = rates[len(rates) // 2]
    dry = sum(1 for k, _t in pairs if k == 0)
    log(f"  pose yield: {kept} kept from {tried} attempts across {len(pairs)} molecule(s) "
        f"({100 * kept / tried:.0f}% overall, median {100 * median:.0f}% per molecule)")
    if dry:
        log(f"    {dry} molecule(s) produced no pose at all — raising the budget will not "
            f"help those; they are the ones to check for reach or exit-vector problems.")


def summarize_fit(subset: Sequence[LinkerCandidate], log: Callable[[str], None]) -> None:
    """Log how the 3D fit went and, for every failure kind, the reason and what to try."""
    from collections import Counter

    from chemflow.generative.reinvent.linker import fit3d

    status = Counter(c.scores.get("fit_status") for c in subset)
    log(f"3D fit of {len(subset)}: "
        f"{status.get(fit3d.STATUS_CLEAR, 0)} clash-free, "
        f"{status.get(fit3d.STATUS_CLASH, 0)} placed but clashing, "
        f"{status.get(fit3d.STATUS_NEAR_MISS, 0)} near miss (in frame, warheads off), "
        f"{status.get(fit3d.STATUS_UNCONSTRAINED, 0)} unconstrained salvage, "
        f"{status.get(fit3d.STATUS_NO_POSE, 0)} nothing built, "
        f"{status.get(fit3d.STATUS_ERROR, 0)} not evaluated.")
    salvaged = sum(status.get(s, 0) for s in fit3d.STATUS_NOT_A_FIT)
    if salvaged:
        log(f"  {salvaged} molecule(s) have coordinates in the protein frame that are NOT "
            "fits. They are in protac_poses.sdf with their warhead RMSD: open them to see "
            "how they miss, do not treat them as poses.")
    report_length_vs_fit(subset, log)
    report_pose_yield(subset, log)
    for kind, advice in (
        (fit3d.STATUS_NEAR_MISS,
         "the conformers exist but cannot reach both poses at once — check the exit vectors "
         "with --list-atoms before changing the length window"),
        (fit3d.STATUS_UNCONSTRAINED,
         "the constrained embedder failed outright; the molecule is large or macrocyclic, so "
         "lower --fit-top and raise the conformer count"),
        (fit3d.STATUS_NO_POSE,
         "linker too short/rigid/long for the gap between the two warheads, or the "
         "linker is too flexible to find a conformer that keeps both poses — try "
         "choosing attachment atoms whose exit vectors point toward each other"),
        (fit3d.STATUS_ERROR,
         "see the reason; usually the warheads are not in one coordinate frame"),
    ):
        reasons = Counter(c.scores.get("fit_note") or "no reason recorded"
                          for c in subset if c.scores.get("fit_status") == kind)
        for reason, n in reasons.most_common(3):
            log(f"  {kind} ({n}x): {reason}")
        if reasons:
            log(f"  hint: {advice}.")
    failed_kinds = (fit3d.STATUS_NO_POSE, fit3d.STATUS_NEAR_MISS, fit3d.STATUS_UNCONSTRAINED)
    gaps = [c for c in subset if c.scores.get("fit_status") in failed_kinds]
    if gaps and len(gaps) == len(subset):
        # Match the reach pre-check's exact prefix. Matching a loose "too short" would also
        # catch generic messages that merely list it as one possibility, and then confidently
        # blame the linkers for what was really an embedding failure.
        too_short = [c for c in gaps
                     if (c.scores.get("fit_note") or "").startswith("linker too short:")]
        # Case-insensitive: notes written by earlier runs said "ANY", and a CSV
        # from last week should still be classified correctly.
        embed_failed = [c for c in gaps
                        if c.scores.get("fit_status") == fit3d.STATUS_UNCONSTRAINED
                        or fit3d.EMBED_FAILURE_NOTE.lower()
                        in (c.scores.get("fit_note") or "").lower()]
        if len(too_short) > len(gaps) // 2:
            log("  EVERY linker failed for the same reason: they are all too short to span your "
                "attachment atoms. That is a property of the linkers, not of your poses or "
                "atom picks — the generator is simply not producing anything long enough.")
            log("  Sample far more from the PRIOR and filter (steering cannot invent length), "
                "or use library search with long linkers (e.g. PEG), or transfer-learn on long "
                "linkers first.")
        elif len(embed_failed) > len(gaps) // 2:
            log("  EVERY linker failed at the EMBEDDING step — RDKit could not build a 3D "
                "structure at all with both warheads pinned. This says nothing about whether "
                "the linkers fit: the lengths in the table may be perfectly reasonable.")
            log("  It is the molecule size that defeats the embedder. Lower --fit-top and "
                "raise the conformer count, or fit a handful of hand-picked linkers rather "
                "than a batch.")
        else:
            log("  Every fitted linker failed, but for mixed reasons: check the two chosen "
                "attachment atoms and their exit vectors before blaming the linkers.")


# ---------------------------------------------------------------------------
# Tables / export
# ---------------------------------------------------------------------------

def table_columns(candidates: Sequence[LinkerCandidate], *, with_fit: bool) -> list[tuple[str, str, str]]:
    """(key, label, format) for every column that has data, incl. model scores."""
    columns = list(LINKER_COLUMNS) + list(PROPERTY_COLUMNS)
    model_keys = sorted({k for c in candidates for k in c.scores if k.startswith("model:")})
    columns += [(k, k.split(":", 1)[1], "{:.3f}") for k in model_keys]
    if with_fit:
        columns += list(FIT_COLUMNS)
    return columns


def table_rows(candidates: Sequence[LinkerCandidate], columns: Sequence[tuple[str, str, str]]) -> list[list[str]]:
    rows = []
    for c in candidates:
        rows.append([c.id, c.linker_smiles, format_value(c.nll, "{:.2f}")] +
                    [format_value(c.scores.get(key), fmt) for key, _label, fmt in columns])
    return rows


def export_design(candidates: Sequence[LinkerCandidate], out_dir: str | Path, *, with_fit: bool,
                  proteins: Sequence[str | Path] = (), heads: Sequence[str | Path] = (),
                  ) -> dict[str, Path]:
    """Write ``linkers.csv`` (all scores), ``protacs.smi`` and, if present, 3D poses.

    ``proteins`` and ``heads`` are only used to write the PyMOL view script, so
    the poses can be opened in their pockets without rebuilding the session.
    """
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    columns = table_columns(candidates, with_fit=with_fit)

    csv_path = out / "linkers.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "linker_smiles", "protac_smiles", "nll"] + [label for _k, label, _f in columns])
        for c in candidates:
            writer.writerow([c.id, c.linker_smiles, c.protac_smiles, "" if c.nll is None else c.nll] +
                            ["" if c.scores.get(k) is None else c.scores.get(k) for k, _l, _f in columns])

    smi_path = out / "protacs.smi"
    smi_path.write_text("".join(f"{c.protac_smiles} {c.id}\n" for c in candidates), encoding="utf-8")
    result = {"csv": csv_path, "smi": smi_path}

    posed = [c for c in candidates if c.fit_molblock]
    if posed:
        sdf_path = out / "protac_poses.sdf"
        with sdf_path.open("w", encoding="utf-8") as handle:
            for c in posed:
                block = c.fit_molblock.rstrip("\n")
                lines = block.split("\n")
                if lines:
                    lines[0] = c.id                 # name the record for any viewer
                block = "\n".join(lines)
                # These coordinates are in the PROTEIN's frame. Some are near-misses rather
                # than accepted fits, so carry the quality with them: open this alongside the
                # receptor and filter on fit_status / fit_pose_rmsd.
                fields = {
                    "id": c.id,
                    "linker_smiles": c.linker_smiles,
                    "protac_smiles": c.protac_smiles,
                    "fit_status": c.scores.get("fit_status"),
                    "fit_pose_rmsd": c.scores.get("fit_pose_rmsd"),
                    "fit_clashes": c.scores.get("fit_clashes"),
                    "fit_strain": c.scores.get("fit_strain"),
                    "frame": "protein (warheads superimposed on their input poses)",
                }
                props = "".join(f">  <{k}>\n{v}\n\n"
                                for k, v in fields.items() if v is not None)
                handle.write(f"{block}\n{props}$$$$\n")
        result["sdf"] = sdf_path
        # A one-command way back to the picture: receptors still, linker moving.
        from chemflow.viz.pose_movie import write_view_script

        result["view"] = write_view_script(
            out / "view_poses.pml", sdf=sdf_path,
            proteins=[p for p in proteins if p], heads=[h for h in heads if h],
        )
    return result
