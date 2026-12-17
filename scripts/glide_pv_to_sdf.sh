module load schrodinger

# ---- edit these ----
# input = Glide docking result WITHOUT the .maegz extension (the file is ${input}.maegz)
input=example/mTOR_vs/mTOR_VS_SP_OUT_pv
# output = scores CSV; defaults to ${input}.csv. The .sdf and .pdb follow ${input} too.
output=${input}.csv
# --------------------

# optional command-line override:  glide_pv_to_sdf.sh <input> [output.csv]
[ -n "$1" ] && input=${1%.maegz} && output=${input}.csv
[ -n "$2" ] && output=$2

PV=${input}.maegz
OUT=$output
SDF=${input}.sdf
PDB=${input}.pdb

TMP=$(mktemp -d)

# 1. receptor (first entry) -> pdb source; ligands only (rest), tolerant of a truncated file
"$SCHRODINGER/run" python3 - "$PV" "$TMP/ligands.maegz" "$TMP/receptor.maegz" <<'EOF'
import sys
from schrodinger import structure

pv, out, rec_out = sys.argv[1:4]
reader = structure.StructureReader(pv)
n = 0
with structure.StructureWriter(out) as w:
    while True:
        try:
            st = next(reader)
        except StopIteration:
            break
        except Exception as exc:
            print(f'  file ends early after {n} entries: {exc}')
            break
        n += 1
        if n == 1:
            st.write(rec_out)              # receptor
        else:
            w.append(st)
print(f'  {n - 1} ligands read')
EOF

# receptor of the first entry -> PDB
"$SCHRODINGER/utilities/structconvert" "$TMP/receptor.maegz" "$PDB"

# 2. SMILES + SDF of the poses
"$SCHRODINGER/utilities/structconvert" "$TMP/ligands.maegz" "$TMP/ligands.smi"
"$SCHRODINGER/utilities/structconvert" "$TMP/ligands.maegz" "$SDF"

# 3. id, smiles, docking score, glide score
"$SCHRODINGER/run" python3 - "$PV" "$TMP/ligands.smi" "$OUT" <<'EOF'
import csv, sys
from schrodinger import structure

pv, smi_file, out = sys.argv[1:4]


def parse_smi_line(line):
    """'SMILES[ |cx-extension|]<TAB or space>title' -> (title, smiles)."""
    line = line.rstrip("\n")
    if not line.strip():
        return None
    if "\t" in line:                       # structconvert separates with a tab
        left, _, right = line.rpartition("\t")
        smi_field, title = left.strip(), right.strip()
    else:
        parts = line.split()
        if len(parts) < 2:
            return None
        title, smi_field = parts[-1], " ".join(parts[:-1])
    smiles = smi_field.split(" |")[0].strip()      # drop the |&1:2,4,r| block
    return (title, smiles) if title and smiles else None


smiles = {}
for line in open(smi_file):
    rec = parse_smi_line(line)
    if rec:
        smiles[rec[0]] = rec[1]
print(f"  {len(smiles)} SMILES parsed")

reader = structure.StructureReader(pv)
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["ligand_id", "smiles", "docking_score", "glide_score"])
    i = n = missing = 0
    while True:
        try:
            st = next(reader)
        except StopIteration:
            break
        except Exception:
            break
        i += 1
        if i == 1:
            continue                       # receptor
        smi = smiles.get(st.title, "")
        missing += not smi
        p = st.property
        w.writerow([st.title, smi,
                    p.get("r_i_docking_score", ""),
                    p.get("r_i_glide_gscore", "")])
        n += 1
print(n, "ligands ->", out, f"({missing} without SMILES)" if missing else "")
EOF

rm -rf "$TMP"
echo "wrote $OUT, $SDF and $PDB"