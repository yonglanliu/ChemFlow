#!/usr/bin/env bash
#
# Reference GNINA oracle wrapper for `chemflow active-learn`.
#
# YOU DO NOT NEED THIS FILE for a normal run. Setting `oracle: gnina` in the
# active-learning config makes ChemFlow drive GNINA directly:
#
#     chemflow alchemfold dock-batch --engine gnina --ligands {batch} \
#         --receptor {receptor} --out {out} --workdir {workdir} {options}
#
# which already does RDKit 3D ligand prep, one batched docking call, and writes the
# scores CSV. This script exists for the cases where that is not quite what you want:
# a site-specific preparation step (a particular protonation protocol, a receptor
# PDBQT built by hand), a different pose-selection rule, submitting each batch to a
# queue, or running GNINA through a container.
#
# Copy it, edit it, and point the config at it:
#
#     oracle: gnina
#     oracle_command: "scripts/gnina_dock.sh {batch} {receptor} {out}"
#
# CONTRACT (the same for every active-learning oracle wrapper)
#   $1 batch     input  : SMILES<TAB>id, one compound per line
#   $2 receptor  input  : the receptor structure (PDB/PDBQT)
#   $3 out       output : CSV with a header, columns `id,score`
#
# SCORE DIRECTION: this script reports CNNaffinity, where HIGHER is better. Set
#   lower_is_better: false
# in the active-learning config, or acquisition will chase the worst compounds.
# To report the Vina-style energy instead (lower is better), change SCORE_PROP to
# minimizedAffinity below and set lower_is_better: true.

set -euo pipefail

BATCH="${1:?usage: gnina_dock.sh <batch.smi> <receptor.pdb> <out.csv>}"
RECEPTOR="${2:?missing receptor}"
OUT="${3:?missing output csv}"

# --- site settings ----------------------------------------------------------
# The box. GNINA cannot dock without one; a crystal ligand marking the site is the
# easiest and most reliable choice.
AUTOBOX_LIGAND="${GNINA_AUTOBOX_LIGAND:?set GNINA_AUTOBOX_LIGAND to a reference ligand file}"
AUTOBOX_ADD="${GNINA_AUTOBOX_ADD:-4}"
EXHAUSTIVENESS="${GNINA_EXHAUSTIVENESS:-8}"
NUM_MODES="${GNINA_NUM_MODES:-3}"
CNN_SCORING="${GNINA_CNN_SCORING:-rescore}"   # none | rescore | refinement | all
SCORE_PROP="${GNINA_SCORE_PROP:-CNNaffinity}" # CNNaffinity | CNNscore | minimizedAffinity
SEED="${GNINA_SEED:-42}"

# The gnina wrapper written by `chemflow gnina-env install` (it supplies cuDNN 9).
GNINA="${GNINA_BINARY:-$(command -v gnina || true)}"
if [ -z "${GNINA}" ]; then
    echo "gnina not found. Run 'chemflow gnina-env install', or set GNINA_BINARY." >&2
    exit 1
fi

WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/gnina_oracle.XXXXXX")"
trap 'rm -rf "${WORKDIR}"' EXIT

# --- 1. ligand prep: SMILES -> one multi-molecule 3D SDF ---------------------
# GNINA docks whatever conformer it is given, so 2D input docks badly. Swap this
# block for your own protonation/tautomer protocol if you have one.
python - "$BATCH" "${WORKDIR}/ligands.sdf" <<'PY'
import sys
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")
batch, out = sys.argv[1], sys.argv[2]
written = skipped = 0
with Chem.SDWriter(out) as w:
    for line in open(batch, encoding="utf-8"):
        parts = line.split("\t") if "\t" in line else line.split()
        if len(parts) < 2:
            continue
        smiles, name = parts[0].strip(), parts[1].strip()
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            skipped += 1
            continue
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 0
        if AllChem.EmbedMolecule(mol, params) != 0:
            params.useRandomCoords = True
            if AllChem.EmbedMolecule(mol, params) != 0:
                skipped += 1
                continue
        try:
            AllChem.MMFFOptimizeMolecule(mol, maxIters=400)
        except Exception:
            pass
        mol.SetProp("_Name", name)   # GNINA keeps this title on every output pose
        w.write(mol)
        written += 1
print(f"prepared {written} ligand(s), skipped {skipped}", file=sys.stderr)
PY

# --- 2. dock the whole batch in ONE gnina call -------------------------------
"${GNINA}" \
    -r "${RECEPTOR}" \
    -l "${WORKDIR}/ligands.sdf" \
    -o "${WORKDIR}/docked.sdf" \
    --autobox_ligand "${AUTOBOX_LIGAND}" \
    --autobox_add "${AUTOBOX_ADD}" \
    --exhaustiveness "${EXHAUSTIVENESS}" \
    --num_modes "${NUM_MODES}" \
    --cnn_scoring "${CNN_SCORING}" \
    --pose_sort_order CNNaffinity \
    --seed "${SEED}"

# --- 3. best pose per compound -> id,score -----------------------------------
python - "${WORKDIR}/docked.sdf" "$OUT" "$SCORE_PROP" <<'PY'
import csv
import sys
from rdkit import Chem

sdf, out, prop = sys.argv[1], sys.argv[2], sys.argv[3]
best: dict[str, float] = {}
# GNINA writes poses already sorted best-first per ligand, but compare explicitly so
# this stays correct if pose_sort_order or num_modes is changed above.
higher_is_better = prop in ("CNNaffinity", "CNNscore")
for mol in Chem.SDMolSupplier(sdf, removeHs=False, sanitize=False):
    if mol is None or not mol.HasProp(prop):
        continue
    name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
    if not name:
        continue
    try:
        value = float(mol.GetProp(prop))
    except ValueError:
        continue
    if name not in best or (value > best[name] if higher_is_better else value < best[name]):
        best[name] = value
with open(out, "w", newline="", encoding="utf-8") as fh:
    writer = csv.writer(fh)
    writer.writerow(["id", "score"])
    writer.writerows(sorted(best.items()))
print(f"scored {len(best)} compound(s) by {prop} -> {out}", file=sys.stderr)
PY
