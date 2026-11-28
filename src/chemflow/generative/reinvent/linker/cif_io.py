"""Read mmCIF (``.cif`` / ``.mmcif``) for the linker designer by converting it to PDB text.

RDKit cannot read mmCIF and the rest of the linker backend (atom picking, the 3D pocket-fit
protein coordinates, protein detection) is PDB-based, so a CIF is converted once on load and
then follows the PDB path unchanged. Boltz-2 / Chai-1 / AlphaFold output and PDB-deposited
structures are the usual sources.

``gemmi`` is used when installed (most complete reader); otherwise a small stdlib parser of
the ``_atom_site`` loop handles the common files. Only the first model and the first
alternate location are kept. Chain IDs longer than one character are truncated, which is
fine for picking atoms and clash checks but means this is not a general CIF->PDB converter.
"""

from __future__ import annotations

import re
from pathlib import Path

CIF_SUFFIXES = (".cif", ".mmcif")

_TOKEN = re.compile(r"""'[^']*'(?=\s|$)|"[^"]*"(?=\s|$)|\S+""")


def is_cif(path: str | Path) -> bool:
    return Path(path).suffix.lower() in CIF_SUFFIXES


def _tokens(line: str) -> list[str]:
    out = []
    for tok in _TOKEN.findall(line):
        if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in "'\"":
            tok = tok[1:-1]
        out.append(tok)
    return out


def _fmt_atom(serial, record, name, resname, chain, resseq, icode, x, y, z, occ, bfac, element) -> str:
    # PDB column rules: 1-2 char elements start in col 13, 4-char names fill cols 13-16.
    atom_name = name if len(name) >= 4 or len(element) == 2 else f" {name}"
    return (f"{record:<6}{serial % 100000:>5} {atom_name:<4} {resname[:3]:>3} {chain[:1] or 'A'}"
            f"{resseq:>4}{(icode[:1] or ' ')}   {x:>8.3f}{y:>8.3f}{z:>8.3f}{occ:>6.2f}{bfac:>6.2f}"
            f"          {element[:2]:>2}")


def _atom_site_rows(text: str):
    """Yield ``dict`` rows of the first ``_atom_site`` loop."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() == "loop_":
            j = i + 1
            headers = []
            while j < len(lines) and lines[j].strip().startswith("_"):
                headers.append(lines[j].strip())
                j += 1
            if headers and headers[0].startswith("_atom_site."):
                keys = [h.split(".", 1)[1] for h in headers]
                pending: list[str] = []
                while j < len(lines):
                    raw = lines[j].strip()
                    j += 1
                    if not raw or raw.startswith("#"):
                        if pending:
                            break
                        continue
                    if raw == "loop_" or raw.startswith("_") or raw.startswith("data_"):
                        break
                    pending += _tokens(raw)
                    while len(pending) >= len(keys):
                        yield dict(zip(keys, pending[:len(keys)]))
                        pending = pending[len(keys):]
                return
            i = j
        else:
            i += 1


def _pick(row: dict, *keys: str, default: str = "") -> str:
    for key in keys:
        value = row.get(key)
        if value not in (None, ".", "?"):
            return value
    return default


def _cif_to_pdb_text_stdlib(text: str) -> str:
    out: list[str] = []
    model = None
    serial = 0
    for row in _atom_site_rows(text):
        this_model = _pick(row, "pdbx_PDB_model_num", default="1")
        if model is None:
            model = this_model
        elif this_model != model:
            break                                         # first model only
        if _pick(row, "label_alt_id", default="A") not in ("A", "1"):
            continue                                      # first altloc only
        try:
            x, y, z = (float(row["Cartn_x"]), float(row["Cartn_y"]), float(row["Cartn_z"]))
        except (KeyError, ValueError):
            continue
        serial += 1
        element = _pick(row, "type_symbol", default="").strip().upper()
        name = _pick(row, "auth_atom_id", "label_atom_id", default="X")
        out.append(_fmt_atom(
            serial, "HETATM" if _pick(row, "group_PDB") == "HETATM" else "ATOM",
            name, _pick(row, "auth_comp_id", "label_comp_id", default="UNK"),
            _pick(row, "auth_asym_id", "label_asym_id", default="A"),
            _pick(row, "auth_seq_id", "label_seq_id", default="1"),
            _pick(row, "pdbx_PDB_ins_code"), x, y, z,
            float(_pick(row, "occupancy", default="1") or 1),
            float(_pick(row, "B_iso_or_equiv", default="0") or 0),
            element or re.sub(r"[^A-Za-z]", "", name)[:1].upper()))
    if not out:
        raise ValueError("no _atom_site records found — is this an mmCIF coordinate file?")
    out.append("END")
    return "\n".join(out) + "\n"


def cif_to_pdb_text(path: str | Path) -> str:
    """PDB-format text for an mmCIF file."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"structure file not found: {path}")
    try:
        import gemmi
    except ImportError:
        gemmi = None
    if gemmi is not None:
        try:
            st = gemmi.read_structure(str(path))
            st.remove_alternative_conformations()
            if len(st) > 1:
                del st[1:]
            return st.make_pdb_string()
        except Exception:
            pass                                          # fall through to the stdlib reader
    return _cif_to_pdb_text_stdlib(path.read_text(encoding="utf-8", errors="replace"))


def cif_to_pdb_file(path: str | Path, out_dir: str | Path) -> Path:
    """Write ``<stem>.pdb`` into ``out_dir`` and return its path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (Path(path).stem + ".pdb")
    out.write_text(cif_to_pdb_text(path), encoding="utf-8")
    return out
