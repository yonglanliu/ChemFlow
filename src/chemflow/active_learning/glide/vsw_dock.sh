#!/bin/bash
# vsw_dock.sh BATCH_SMI RECEPTOR_GRID OUT_CSV [CPUS] [CPUS_LIGPREP] \
#             [CONSTRAINTS] [NREQUIRED]
#
# Oracle wrapper for the active-learning loop. Each round it:
#   1. renders vsw_template.inp, substituting @LIGANDS@ = this round's batch.smi
#      (SMILES<TAB>id) and @GRID@ = the Glide grid .zip,
#   2. runs Schrodinger VSW (LigPrep -> SampleRings -> QikProp -> Glide SP),
#      BLOCKING until it finishes (-WAIT),
#   3. parses the SP poses to CSV 'id,score' (best GlideScore per compound),
#      keyed on s_vsw_compound_code (= the id/title from the .smi).
#
# Point the al.yaml oracle at it:
#   oracle: vsw
#   oracle_command: "bash /path/to/vsw_dock.sh {batch} {receptor} {out} 32 8"
#   modules: [schrodinger]         # or set $SCHRODINGER yourself
#
# CPUS / CPUS_LIGPREP
# -------------------
# CPUS is how many processes Glide may run at once: it becomes
# -host_glide localhost:CPUS. CPUS_LIGPREP does the same for -host_ligprep and
# defaults to CPUS. Both must fit inside what the sbatch running the loop asked
# for -- #SBATCH --cpus-per-task=CPUS -- or Schrodinger will cheerfully start more
# subjobs than you hold cores for, and every one of them runs slowly.
# LigPrep is quick and IO-bound next to docking, so a smaller number there (8 of
# 32) leaves the cores for Glide without starving it.
# Omit both and the script reads $SLURM_CPUS_PER_TASK instead.
#
# CONSTRAINTS / NREQUIRED
# -----------------------
# CONSTRAINTS is a comma-separated list of constraint names DEFINED IN THE GRID,
# e.g. "C:ARG:557:HH21(hbond),C:TYR:511:OH(hbond)". They are written into the
# docking stage as a CONSTRAINT_GROUP; NREQUIRED is ALL (default) or how many of
# them a pose must satisfy. Pass nothing and the .inp gets no constraint block.
# Run with VSW_LIST_CONS=1 to print the names the grid actually defines and exit —
# a name that is not in the grid is rejected by Glide at run time, which is a slow
# way to find a typo.
#
# RUNNING INSIDE A SLURM ALLOCATION (the default, and what to prefer)
# ------------------------------------------------------------------
# When $SLURM_JOB_ID is set, every Glide/LigPrep subjob runs as a process on the
# node you already hold (-HOST localhost:N, N = $SLURM_CPUS_PER_TASK), and scratch
# goes to /lscratch/$SLURM_JOB_ID. Nothing is submitted to the queue, so:
#   * `squeue`/`sjobs` show ONE job, not hundreds of pending subjobs;
#   * there is no second job-control layer to lose track of a subjob
#     (the 'Unknown job status' / MMJOBBE_BAD_READ failures come from that layer);
#   * the loop's next round cannot start early, because -WAIT blocks here.
# Request the cores and scratch you need in the sbatch script that runs the loop:
#   #SBATCH --cpus-per-task=32  --mem=120g  --gres=lscratch:400
#
# Env overrides:
#   VSW_TEMPLATE   path to vsw_template.inp (default: next to this script)
#   VSW_HOST       host:cpu for ALL stages. Defaults to localhost:<allocated cpus>.
#                  Set it to a hosts-file entry name only if you deliberately want
#                  the subjobs submitted to a queue, e.g. VSW_HOST=myqueue:32 —
#                  whatever entries your $SCHRODINGER/schrodinger.hosts defines.
#   VSW_HOST_GLIDE / VSW_HOST_LIGPREP / VSW_HOST_MMOD   per-stage overrides
#   VSW_NJOBS      force a subjob count (default: let -adjust size them)
#   VSW_KEEP       1 = -no_cleanup, keep the intermediate poses (disk-hungry, but
#                  needed if you want the HTVS/SP poses for GNINA or MM-GBSA)
#   VSW_SP_KEEP    percent of the batch kept by SP (default 100.0 — the loop needs a
#                  score for EVERY selected compound, including the bad ones)

set -euo pipefail

BATCH="$1"; GRID="$2"; OUT="$3"
CPUS="${4:-}"; CPUS_LIGPREP="${5:-${CPUS}}"
CONSTRAINTS="${6:-${VSW_CONS:-}}"; NREQUIRED="${7:-${VSW_CONS_REQUIRED:-ALL}}"
: "${SCHRODINGER:?set SCHRODINGER or 'module load schrodinger' first}"
TEMPLATE="${VSW_TEMPLATE:-$(cd "$(dirname "$0")" && pwd)/vsw_template.inp}"

# --- where the subjobs run -------------------------------------------------
# Inside a SLURM allocation, keep everything on this node: no inner sbatch, no
# pending subjobs, no queue-side job control to go wrong.
ALLOC="${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-}}"
if [ -n "${SLURM_JOB_ID:-}" ]; then
    NCPU="${CPUS:-${ALLOC:-8}}"
    DEFAULT_HOST="localhost:${NCPU}"
    if [ -d "/lscratch/${SLURM_JOB_ID}" ] && [ -z "${SCHRODINGER_TMPDIR:-}" ]; then
        export SCHRODINGER_TMPDIR="/lscratch/${SLURM_JOB_ID}"
    fi
    # Asking Glide for more processes than the allocation holds does not fail --
    # it just oversubscribes the node and everything crawls. Say so loudly.
    if [ -n "$ALLOC" ] && [ -n "${CPUS:-}" ] && [ "$CPUS" -gt "$ALLOC" ]; then
        echo "WARNING: asked for ${CPUS} Glide processes but this job holds only" >&2
        echo "         ${ALLOC} cpu(s) (--cpus-per-task). They will oversubscribe." >&2
    fi
else
    NCPU="${CPUS:-4}"
    DEFAULT_HOST="localhost:${NCPU}"
    echo "NOTE: not inside a SLURM job — using ${DEFAULT_HOST}. Run the loop in an" >&2
    echo "      allocation (or set VSW_HOST) before docking a real batch." >&2
fi
HOST="${VSW_HOST:-}"
DEFAULT_LIGPREP="$DEFAULT_HOST"
[ -n "${CPUS_LIGPREP:-}" ] && DEFAULT_LIGPREP="localhost:${CPUS_LIGPREP}"
HOST_GLIDE="${VSW_HOST_GLIDE:-${HOST:-$DEFAULT_HOST}}"
HOST_LIGPREP="${VSW_HOST_LIGPREP:-${HOST:-$DEFAULT_LIGPREP}}"
HOST_MMOD="${VSW_HOST_MMOD:-${HOST:-$DEFAULT_LIGPREP}}"
MAX_RETRIES="${VSW_MAX_RETRIES:-3}"

WORKDIR="$(cd "$(dirname "$BATCH")" && pwd)"
BATCH_ABS="$WORKDIR/$(basename "$BATCH")"
GRID_ABS="$(readlink -f "$GRID" 2>/dev/null || echo "$GRID")"
OUT_ABS="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
JOB="vsw"

cd "$WORKDIR"
SP_KEEP="${VSW_SP_KEEP:-100.0}"

# --- constraints, read from the grid itself --------------------------------
# The grid .zip carries a .cons file listing every constraint it was built with;
# only those names are legal in USE_CONS.
CONS_BLOCK=""
if [ -n "${VSW_LIST_CONS:-}" ] || [ -n "$CONSTRAINTS" ]; then
    AVAILABLE="$(python3 -c "
import sys
from chemflow.active_learning.glide.grid import read_grid_constraints
print(','.join(read_grid_constraints(sys.argv[1])))" "$GRID_ABS" 2>/dev/null || true)"
    # "no constraints" and "I cannot open your grid" are different answers.
    PROBLEM="$(python3 -c "
import sys
from chemflow.active_learning.glide.grid import grid_problem
print(grid_problem(sys.argv[1]))" "$GRID_ABS" 2>/dev/null || true)"
fi
if [ -n "${VSW_LIST_CONS:-}" ]; then
    if [ -n "$PROBLEM" ]; then
        echo "cannot read $(basename "$GRID_ABS"): $PROBLEM" >&2
        exit 1
    fi
    echo "constraints defined in $(basename "$GRID_ABS"): ${AVAILABLE:-<none>}"
    exit 0
fi
if [ -n "$CONSTRAINTS" ]; then
    for name in ${CONSTRAINTS//,/ }; do
        case ",${AVAILABLE}," in
            *",${name},"*) ;;
            *) echo "WARNING: '${name}' is not defined in this grid." >&2
               echo "         grid offers: ${AVAILABLE:-<none>}" >&2 ;;
        esac
    done
    CONS_BLOCK="$(python3 -c "
import sys
from chemflow.active_learning.glide.grid import render_constraint_block
print(render_constraint_block(sys.argv[1].split(','), sys.argv[2]), end='')" \
        "$CONSTRAINTS" "$NREQUIRED")"
    echo "VSW: constraints ${CONSTRAINTS} (NREQUIRED_CONS ${NREQUIRED})"
fi

# Substituted with awk, not sed: the block is multi-line.
awk -v block="$CONS_BLOCK" '{ if ($0 == "@CONSTRAINTS@") printf "%s", block; else print }' \
    "$TEMPLATE" > "${JOB}.inp.tmpl"
sed -e "s|@LIGANDS@|${BATCH_ABS}|g" -e "s|@GRID@|${GRID_ABS}|g" \
    -e "s|@SP_KEEP@|${SP_KEEP}|g" "${JOB}.inp.tmpl" > "${JOB}.inp"
rm -f "${JOB}.inp.tmpl"
if grep -q "@[A-Z_]*@" "${JOB}.inp"; then
    echo "ERROR: unsubstituted placeholder left in ${JOB}.inp:" >&2
    grep -n "@[A-Z_]*@" "${JOB}.inp" >&2
    exit 1
fi

# -adjust sizes the Glide subjobs so each runs 1-10 h; without -NJOBS the count
# defaults to the processor count, which is what we want. Only force it if asked.
EXTRA=()
[ -n "${VSW_NJOBS:-}" ] && EXTRA+=(-NJOBS "${VSW_NJOBS}")
[ "${VSW_KEEP:-0}" = "1" ] && EXTRA+=(-no_cleanup)

echo "VSW: ligprep=${HOST_LIGPREP} glide=${HOST_GLIDE} \
(allocation: ${ALLOC:-unknown} cpu) tmp=${SCHRODINGER_TMPDIR:-<default>}"
echo "     SP only, keeping ${SP_KEEP}% of the batch"

# -WAIT so this returns only when docking is complete (required by the AL loop).
"${SCHRODINGER}/vsw" "${JOB}.inp" -OVERWRITE \
    -host_ligprep "${HOST_LIGPREP}" -host_glide "${HOST_GLIDE}" \
    -host_mmod "${HOST_MMOD}" \
    -adjust -max_retries "${MAX_RETRIES}" "${EXTRA[@]}" -WAIT

# Locate the SP pose output (pose-viewer .maegz).
POSES="$(ls ${JOB}*SP_OUT_1*pv.maegz 2>/dev/null | head -1 || true)"
[ -z "$POSES" ] && POSES="$(ls ${JOB}*SP_OUT_1*.maegz* 2>/dev/null | head -1 || true)"
[ -z "$POSES" ] && { echo "ERROR: no SP_OUT_1 output found in $WORKDIR" >&2; exit 1; }

# Best GlideScore per compound -> id,score
"${SCHRODINGER}/run" python3 - "$POSES" "$OUT_ABS" <<'PY'
import sys
from schrodinger.structure import StructureReader

poses, out = sys.argv[1], sys.argv[2]
best = {}
reader = StructureReader(poses)
n = 0
while True:                       # tolerate a truncated .maegz (killed job, full disk)
    try:
        st = next(reader)
    except StopIteration:
        break
    except Exception as exc:
        print("WARNING: pose file ends early after %d entries: %s" % (n, exc))
        break
    n += 1
    p = st.property
    cid = p.get("s_vsw_compound_code") or st.title
    sc = p.get("r_i_docking_score")
    if cid is None or sc is None:
        continue
    cid = str(cid).strip()
    if "\t" in cid:               # '|&1:2,4,r|<TAB>Z123' from a CXSMILES-built title
        cid = cid.rpartition("\t")[2].strip()
    if cid not in best or sc < best[cid]:   # more negative = better
        best[cid] = sc
with open(out, "w") as fh:
    fh.write("id,score\n")
    for cid, sc in best.items():
        fh.write("%s,%s\n" % (cid, sc))
print("parsed %d compounds from %d entries -> %s" % (len(best), n, out))
PY
