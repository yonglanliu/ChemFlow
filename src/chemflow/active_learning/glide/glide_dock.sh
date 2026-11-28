#!/bin/bash
# glide_dock.sh BATCH_SMI RECEPTOR_GRID OUT_CSV [CPUS] [CPUS_LIGPREP] \
#               [CONSTRAINTS] [NREQUIRED]
#
# Oracle wrapper for the active-learning loop — the same contract as vsw_dock.sh
# (same arguments, same id,score output), but LigPrep and Glide are run directly
# instead of through the Virtual Screening Workflow driver. Each round it:
#   1. prepares the batch SMILES with LigPrep (-WAIT),
#   2. renders glide_template.in, substituting @GRID@, @LIGANDS@ and the
#      @CONSTRAINTS@ block read from the grid,
#   3. runs Glide SP, BLOCKING until it finishes (-WAIT),
#   4. parses <job>_pv.maegz to CSV 'id,score' (best GlideScore per compound).
#
# Point the al.yaml oracle at it:
#   docking_engine: glide
#   oracle_command: "bash /path/to/glide_dock.sh {batch} {receptor} {out} 32 8"
#   modules: [schrodinger]         # or set $SCHRODINGER yourself
#
# vsw or glide?
# -------------
# VSW is one driver that chains LigPrep -> (SampleRings/QikProp) -> HTVS -> SP and
# hands the stages to each other; it is the right tool when you want that funnel.
# This script is the plain path: prep once, dock once, no intermediate filtering
# stage that could silently drop compounds the loop expects a label for. It is
# easier to debug (two jobs, two log files) and avoids the VSW job-control layer
# that produces the 'Unknown job status' failures.
#
# CPUS / CPUS_LIGPREP
# -------------------
# CPUS is how many Glide subjobs may run at once (-HOST localhost:CPUS -NJOBS);
# CPUS_LIGPREP does the same for LigPrep and defaults to CPUS. Both must fit inside
# the sbatch that runs the loop -- #SBATCH --cpus-per-task=CPUS -- or Schrodinger
# oversubscribes the node and everything crawls. Omit both and $SLURM_CPUS_PER_TASK
# is used.
#
# CONSTRAINTS / NREQUIRED
# -----------------------
# CONSTRAINTS is a comma-separated list of constraint names DEFINED IN THE GRID,
# e.g. "C:ARG:557:HH21(hbond),C:TYR:511:OH(hbond)". They become a CONSTRAINT_GROUP
# in the .in file; NREQUIRED is ALL (default) or how many of them a pose must
# satisfy. Pass nothing and no constraint block is written.
# Run with GLIDE_LIST_CONS=1 to print what the grid actually defines and exit — a
# name the grid does not define is rejected by Glide at run time, which is a slow
# way to find a typo. A constraint makes the score CONDITIONAL: compounds that
# cannot satisfy it get no pose and therefore no label, so the loop simply never
# learns about them. Use one only when it is a real requirement of the series.
#
# Env overrides:
#   GLIDE_TEMPLATE      path to glide_template.in (default: next to this script)
#   GLIDE_HOST          host:cpu for both stages (default localhost:<allocated>)
#   GLIDE_HOST_GLIDE / GLIDE_HOST_LIGPREP      per-stage overrides
#   GLIDE_LIGPREP_OPTS  LigPrep flags (default: -epik -ph 7.4 -pht 2.0 -s 4 -bff 16)
#   GLIDE_SKIP_LIGPREP  1 = the batch is ALREADY a prepared .maegz/.sdf; dock it
#   GLIDE_KEEP          1 = keep the LigPrep output and logs after the round

set -euo pipefail

BATCH="$1"; GRID="$2"; OUT="$3"
CPUS="${4:-}"; CPUS_LIGPREP="${5:-${CPUS}}"
CONSTRAINTS="${6:-${GLIDE_CONS:-}}"; NREQUIRED="${7:-${GLIDE_CONS_REQUIRED:-ALL}}"
: "${SCHRODINGER:?set SCHRODINGER or 'module load schrodinger' first}"
TEMPLATE="${GLIDE_TEMPLATE:-$(cd "$(dirname "$0")" && pwd)/glide_template.in}"

# --- where the subjobs run -------------------------------------------------
ALLOC="${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-}}"
if [ -n "${SLURM_JOB_ID:-}" ]; then
    NCPU="${CPUS:-${ALLOC:-8}}"
    DEFAULT_HOST="localhost:${NCPU}"
    if [ -d "/lscratch/${SLURM_JOB_ID}" ] && [ -z "${SCHRODINGER_TMPDIR:-}" ]; then
        export SCHRODINGER_TMPDIR="/lscratch/${SLURM_JOB_ID}"
    fi
    if [ -n "$ALLOC" ] && [ -n "${CPUS:-}" ] && [ "$CPUS" -gt "$ALLOC" ]; then
        echo "WARNING: asked for ${CPUS} Glide processes but this job holds only" >&2
        echo "         ${ALLOC} cpu(s) (--cpus-per-task). They will oversubscribe." >&2
    fi
else
    NCPU="${CPUS:-4}"
    DEFAULT_HOST="localhost:${NCPU}"
    echo "NOTE: not inside a SLURM job — using ${DEFAULT_HOST}. Run the loop in an" >&2
    echo "      allocation (or set GLIDE_HOST) before docking a real batch." >&2
fi
DEFAULT_LIGPREP="$DEFAULT_HOST"
[ -n "${CPUS_LIGPREP:-}" ] && DEFAULT_LIGPREP="localhost:${CPUS_LIGPREP}"
HOST_GLIDE="${GLIDE_HOST_GLIDE:-${GLIDE_HOST:-$DEFAULT_HOST}}"
HOST_LIGPREP="${GLIDE_HOST_LIGPREP:-${GLIDE_HOST:-$DEFAULT_LIGPREP}}"
NJOBS_GLIDE="${HOST_GLIDE##*:}"
NJOBS_LIGPREP="${HOST_LIGPREP##*:}"
case "$NJOBS_GLIDE" in ''|*[!0-9]*) NJOBS_GLIDE="$NCPU" ;; esac
case "$NJOBS_LIGPREP" in ''|*[!0-9]*) NJOBS_LIGPREP="$NCPU" ;; esac

WORKDIR="$(cd "$(dirname "$BATCH")" && pwd)"
BATCH_ABS="$WORKDIR/$(basename "$BATCH")"
GRID_ABS="$(readlink -f "$GRID" 2>/dev/null || echo "$GRID")"
OUT_ABS="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
JOB="glide"

cd "$WORKDIR"

# --- constraints, read from the grid itself --------------------------------
# The grid .zip carries a .cons file listing every constraint it was built with;
# only those names are legal in USE_CONS.
CONS_BLOCK=""
if [ -n "${GLIDE_LIST_CONS:-}" ] || [ -n "$CONSTRAINTS" ]; then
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
if [ -n "${GLIDE_LIST_CONS:-}" ]; then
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
print(render_constraint_block(sys.argv[1].split(','), sys.argv[2], style='glide'),
      end='')" \
        "$CONSTRAINTS" "$NREQUIRED")"
    echo "Glide: constraints ${CONSTRAINTS} (NREQUIRED_CONS ${NREQUIRED})"
fi

# --- 1. ligand preparation --------------------------------------------------
LIGANDS="${JOB}_ligprep.maegz"
if [ "${GLIDE_SKIP_LIGPREP:-0}" = "1" ]; then
    LIGANDS="$BATCH_ABS"
    echo "Glide: skipping LigPrep, docking ${LIGANDS} as given"
else
    echo "Glide: ligprep on ${HOST_LIGPREP} -> ${LIGANDS}"
    rm -f "$LIGANDS"
    # shellcheck disable=SC2086
    "${SCHRODINGER}/ligprep" -ismi "$BATCH_ABS" -omae "$LIGANDS" \
        ${GLIDE_LIGPREP_OPTS:--epik -ph 7.4 -pht 2.0 -s 4 -bff 16} \
        -HOST "${HOST_LIGPREP}" -NJOBS "${NJOBS_LIGPREP}" -WAIT
    [ -s "$LIGANDS" ] || { echo "ERROR: LigPrep produced no output" >&2; exit 1; }
fi

# --- 2. render the docking input -------------------------------------------
# Substituted with awk, not sed: the constraint block is multi-line.
awk -v block="$CONS_BLOCK" '{ if ($0 == "@CONSTRAINTS@") printf "%s", block; else print }' \
    "$TEMPLATE" > "${JOB}.in.tmpl"
sed -e "s|@LIGANDS@|${WORKDIR}/$(basename "$LIGANDS")|g" -e "s|@GRID@|${GRID_ABS}|g" \
    "${JOB}.in.tmpl" > "${JOB}.in"
rm -f "${JOB}.in.tmpl"
if grep -q "@[A-Z_]*@" "${JOB}.in"; then
    echo "ERROR: unsubstituted placeholder left in ${JOB}.in:" >&2
    grep -n "@[A-Z_]*@" "${JOB}.in" >&2
    exit 1
fi

# --- 3. dock ----------------------------------------------------------------
echo "Glide: SP docking on ${HOST_GLIDE} (allocation: ${ALLOC:-unknown} cpu) \
tmp=${SCHRODINGER_TMPDIR:-<default>}"
# -WAIT so this returns only when docking is complete (required by the AL loop).
"${SCHRODINGER}/glide" "${JOB}.in" -OVERWRITE \
    -HOST "${HOST_GLIDE}" -NJOBS "${NJOBS_GLIDE}" -WAIT

POSES="$(ls ${JOB}*_pv.maegz 2>/dev/null | head -1 || true)"
[ -z "$POSES" ] && POSES="$(ls ${JOB}*pv.mae* 2>/dev/null | head -1 || true)"
[ -z "$POSES" ] && { echo "ERROR: no pose-viewer output found in $WORKDIR" >&2; exit 1; }

# --- 4. best GlideScore per compound -> id,score ----------------------------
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
    sc = p.get("r_i_docking_score")
    if sc is None:                # entry 1 of a pose-viewer file is the receptor
        continue
    cid = p.get("s_m_title") or st.title
    if cid is None:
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

if [ "${GLIDE_KEEP:-0}" != "1" ] && [ "${GLIDE_SKIP_LIGPREP:-0}" != "1" ]; then
    rm -f "$LIGANDS"              # the prepared ligands are regenerable and large
fi
