"""Prepare structural templates for Boltz-2.

Boltz parses a template's mmCIF with ``parse_polymer`` and indexes the entity
sequence (``_entity_poly_seq``) by residue number. A PDB without SEQRES (or a
naive ``gemmi convert``) leaves that sequence empty or misaligned and Boltz dies
with ``IndexError: list index out of range`` -- then *skips* the input and still
exits 0. This module therefore:

* ``extract_sequence``      - protein chain sequences straight from a PDB/CIF
* ``pdb_to_template_cif``   - write a Boltz-safe mmCIF (protein only, residues
                              renumbered 1..N, explicit entity sequence)
* ``prepare_template``      - convert-if-needed, cached inside the job folder
* ``apply_template_sequences`` / ``check_sequence_match`` - make the input
  sequence follow the template (``sequence_from_template: true``) or warn when
  the two are different constructs (the usual reason a template is ignored).

Needs ``gemmi`` (installed with Boltz).
"""

from __future__ import annotations

import sys
from pathlib import Path

PDB_SUFFIXES = (".pdb", ".ent")
CIF_SUFFIXES = (".cif", ".mmcif")


def _gemmi():
    try:
        import gemmi
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "template preparation needs `gemmi` (pip install gemmi; it ships with Boltz)"
        ) from exc
    return gemmi


def _read_clean(path):
    gemmi = _gemmi()
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_ligands_and_waters()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    if not len(st):
        raise ValueError(f"no model found in {path}")
    return st


def _polymers(st, chains=None):
    """[(chain_name, ResidueSpan)] for protein chains of model 0 (optionally filtered)."""
    keep = set(_as_list(chains))
    out = []
    for ch in st[0]:
        if keep and ch.name not in keep:
            continue
        poly = ch.get_polymer()
        if len(poly):
            out.append((ch.name, poly))
    return out


def _as_list(value) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.replace(";", ",").split(",") if v.strip()]
    return [str(v).strip() for v in value if str(v).strip()]


def extract_sequence(path, chains=None) -> dict[str, str]:
    """``{chain: one-letter sequence}`` for the protein chains in a PDB/mmCIF.

    Only resolved residues are included (unresolved/missing ones are absent from
    the coordinates), exactly what the converted template will contain.
    """
    gemmi = _gemmi()
    st = _read_clean(path)
    seqs = {name: gemmi.one_letter_code([r.name for r in poly]) for name, poly in _polymers(st, chains)}
    if not seqs:
        raise ValueError(f"no protein chain found in {path}"
                         + (f" matching {_as_list(chains)}" if chains else ""))
    return seqs


def pdb_to_template_cif(pdb, out_cif, chains=None) -> dict[str, int]:
    """Write a Boltz-safe template CIF; returns ``{chain: n_residues}``.

    gemmi is used only to READ and clean the structure; the mmCIF text is written here
    so it carries exactly what Boltz's parser needs: an explicit ``_entity_poly_seq`` and
    ``label_seq_id`` running 1..N per chain (no gaps, no insertion codes).
    """
    st = _read_clean(pdb)
    polymers = _polymers(st, chains)
    if not polymers:
        raise ValueError(f"no protein chain found in {pdb}"
                         + (f" matching {_as_list(chains)}" if chains else ""))

    def tok(value) -> str:     # CIF token: quote if it has spaces/quotes
        s = str(value)
        return f"'{s}'" if (not s or any(c in s for c in " '\"#")) else s

    entity_rows, poly_rows, seq_rows, asym_rows, atom_rows = [], [], [], [], []
    sizes: dict[str, int] = {}
    atom_id = 0
    for ent_id, (name, poly) in enumerate(polymers, start=1):
        entity_rows.append(f"{ent_id} polymer")
        poly_rows.append(f"{ent_id} 'polypeptide(L)' {tok(name)}")
        asym_rows.append(f"{tok(name)} {ent_id}")
        for num, res in enumerate(poly, start=1):
            seq_rows.append(f"{ent_id} {num} {res.name} n")
            for atom in res:
                atom_id += 1
                element = atom.element.name or "X"
                atom_rows.append(
                    f"ATOM {atom_id} {element} {tok(atom.name)} . {res.name} {tok(name)} "
                    f"{ent_id} {num} ? {atom.pos.x:.3f} {atom.pos.y:.3f} {atom.pos.z:.3f} "
                    f"{atom.occ:.2f} {atom.b_iso:.2f} {num} {res.name} {tok(name)} "
                    f"{tok(atom.name)} 1")
        sizes[name] = len(poly)

    def loop(tags, rows) -> list[str]:
        return ["loop_", *tags, *rows, "#"]

    lines = [f"data_{Path(out_cif).stem}", "#"]
    lines += loop(["_entity.id", "_entity.type"], entity_rows)
    lines += loop(["_entity_poly.entity_id", "_entity_poly.type", "_entity_poly.pdbx_strand_id"],
                  poly_rows)
    lines += loop(["_entity_poly_seq.entity_id", "_entity_poly_seq.num",
                   "_entity_poly_seq.mon_id", "_entity_poly_seq.hetero"], seq_rows)
    lines += loop(["_struct_asym.id", "_struct_asym.entity_id"], asym_rows)
    lines += loop(
        ["_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol",
         "_atom_site.label_atom_id", "_atom_site.label_alt_id", "_atom_site.label_comp_id",
         "_atom_site.label_asym_id", "_atom_site.label_entity_id", "_atom_site.label_seq_id",
         "_atom_site.pdbx_PDB_ins_code", "_atom_site.Cartn_x", "_atom_site.Cartn_y",
         "_atom_site.Cartn_z", "_atom_site.occupancy", "_atom_site.B_iso_or_equiv",
         "_atom_site.auth_seq_id", "_atom_site.auth_comp_id", "_atom_site.auth_asym_id",
         "_atom_site.auth_atom_id", "_atom_site.pdbx_PDB_model_num"],
        atom_rows)
    out = Path(out_cif)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sizes


def prepare_template(path, workdir, chains=None) -> Path:
    """Return a Boltz-ready CIF for ``path`` (converted into ``<workdir>/templates``).

    A ``.cif`` is used as-is unless ``chains`` is given; a ``.pdb``/``.ent`` is
    converted. Re-conversion is skipped when the cached CIF is newer.
    """
    src = Path(path).expanduser().resolve()
    suffix = src.suffix.lower()
    if suffix in CIF_SUFFIXES and not _as_list(chains):
        return src
    if suffix not in PDB_SUFFIXES + CIF_SUFFIXES:
        raise ValueError(f"template '{src.name}' must be .cif, .mmcif or .pdb")
    out = Path(workdir) / "templates" / f"{src.stem}.cif"
    tag = out.with_suffix(".chains")
    want = ",".join(_as_list(chains))
    if (out.is_file() and out.stat().st_mtime >= src.stat().st_mtime
            and tag.is_file() and tag.read_text() == want):
        return out
    sizes = pdb_to_template_cif(src, out, chains)
    tag.write_text(want)
    print(f"Template {src.name} -> {out} ("
          + ", ".join(f"chain {c}: {n} res" for c, n in sizes.items()) + ")")
    return out


# --- tie the template to the input sequence --------------------------------


def _pairs(template, protein_ids: list[str], tmpl_seqs: dict[str, str]):
    """[(config_chain, template_chain)] following chain_id/template_id, else in order."""
    from alchemfold.dock_config import _as_id_list

    cfg = _as_id_list(getattr(template, "chain_id", None)) or protein_ids
    tid = _as_id_list(getattr(template, "template_id", None)) or list(tmpl_seqs)
    return [(c, t) for c, t in zip(cfg, tid) if t in tmpl_seqs]


def _template_seqs(template):
    path = str(getattr(template, "cif", "") or "").strip()
    if not path or not Path(path).is_file():
        return None
    return extract_sequence(path, getattr(template, "keep_chains", None))


def apply_template_sequences(conf) -> None:
    """For templates with ``sequence_from_template: true``, set the protein
    sequence(s) from the template structure."""
    proteins = {str(p.id).strip(): p for p in (getattr(conf, "proteins", []) or [])}
    for template in getattr(conf, "templates", []) or []:
        if not bool(getattr(template, "sequence_from_template", False)):
            continue
        seqs = _template_seqs(template)
        if not seqs:
            continue
        for cfg_id, t_id in _pairs(template, list(proteins), seqs):
            if cfg_id in proteins:
                proteins[cfg_id].sequence = seqs[t_id]
                print(f"Protein '{cfg_id}': sequence taken from template chain {t_id} "
                      f"({len(seqs[t_id])} residues)")


def check_sequence_match(conf) -> list[str]:
    """Warn when an input protein is a different construct from its template."""
    proteins = {str(p.id).strip(): str(getattr(p, "sequence", "") or "") for p in
                (getattr(conf, "proteins", []) or [])}
    warnings = []
    for template in getattr(conf, "templates", []) or []:
        try:
            seqs = _template_seqs(template)
        except Exception as exc:  # unreadable template: validation reports it
            warnings.append(f"could not read template for sequence check: {exc}")
            continue
        if not seqs:
            continue
        for cfg_id, t_id in _pairs(template, list(proteins), seqs):
            a, b = proteins.get(cfg_id, ""), seqs[t_id]
            if not a or a == b or a == "PUT_YOUR_PROTEIN_SEQUENCE_HERE":
                continue
            if b in a:
                extra = len(a) - len(b)
                warnings.append(
                    f"protein '{cfg_id}' ({len(a)} res) contains template chain {t_id} "
                    f"({len(b)} res) plus {extra} extra residue(s) the template cannot "
                    "constrain; Boltz may place them in its own preferred state. Use "
                    "`sequence_from_template: true` if the template IS the construct.")
            else:
                warnings.append(
                    f"protein '{cfg_id}' ({len(a)} res) does not match template chain "
                    f"{t_id} ({len(b)} res); the template may be ignored or mis-aligned.")
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    return warnings
