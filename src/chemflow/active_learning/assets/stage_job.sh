#!/bin/bash
# stage_job.sh STAGE COMMAND [ARGS...]
#
# Run ONE stage of the active-learning loop as its own SLURM job and block until
# it finishes (sbatch --wait), so each stage asks for what IT needs instead of
# every stage inheriting one allocation sized for the greediest.
#
# Why
# ---
# `chemflow active-learn run` is a driver that blocks on each stage in turn:
#   seed -> dock -> rescore -> acquire -> train -> fetch -> predict -> select
# Run the whole thing in one allocation and you hold 32 cores and a GPU for ten
# days, while docking uses the cores, training uses the GPU for minutes, and the
# bookkeeping stages use neither. Submitted per stage, the driver itself needs
# two cores, every stage shows up in `sjobs` with its own walltime, and a stage
# that dies can be rerun without repeating the round.
#
# The cost is a queue wait per stage per round. Cheap stages (seed, acquire,
# fetch, select) are therefore left in the driver by default — see `stage_jobs:`
# in al.yaml, which decides per stage.
#
# Outside SLURM, or with STAGE_LOCAL=1, the command runs here, so the same
# config works on a workstation.
#
# Resources come from the environment, normally written into the command by the
# loop so the dry run shows exactly what will be asked for:
#   STAGE_PARTITION   default: norm when no GPU is asked for, else gpu
#   STAGE_GRES        e.g. gpu:1, gpu:a100:1, lscratch:400 (comma-separated)
#   STAGE_CPUS        default 8
#   STAGE_MEM         default 64g
#   STAGE_TIME        default 12:00:00
#   STAGE_ENV         conda env to activate (default: the one you are in)
#   STAGE_MODULES     module load … before the command
#   STAGE_EXTRA       extra sbatch flags (--account=…)
#   STAGE_LOGDIR      where scripts + logs go (default: ./stage_jobs)
#   STAGE_POLL        seconds between queue checks while waiting (default 20)
#   STAGE_LOCAL=1     do not submit; run here

set -euo pipefail

# --- waiting for a job without `sbatch --wait` --------------------------------
# Some sites (Biowulf among them) disable --wait in their sbatch wrapper, so the
# only portable way to block is to submit and poll. Polling also survives a
# dropped connection to the controller, which --wait does not.
#   $1 = the submit script, rest = extra sbatch args. Echoes nothing; returns the
#   JOB's exit code.
submit_and_wait() {
    local script="$1"; shift
    local jobid
    jobid="$(sbatch --parsable "$@" "$script" 2>&1)" || {
        echo "sbatch failed: $jobid" >&2
        return 1
    }
    jobid="${jobid%%;*}"          # --parsable prints jobid[;cluster]
    case "$jobid" in
        ''|*[!0-9]*) echo "could not read a job id from sbatch: $jobid" >&2; return 1 ;;
    esac
    echo "  submitted job $jobid; waiting" >&2
    local interval="${STAGE_POLL:-20}"
    while squeue -h -j "$jobid" -o "%T" 2>/dev/null | grep -qE \
            'PENDING|RUNNING|CONFIGURING|COMPLETING|SUSPENDED|RESIZING|REQUEUED'; do
        sleep "$interval"
    done
    # sacct lags a few seconds behind the queue; give it a moment before believing it
    local state="" tries=0
    while [ "$tries" -lt 10 ]; do
        state="$(sacct -n -P -X -j "$jobid" -o State 2>/dev/null | head -1)"
        [ -n "$state" ] && break
        sleep 3
        tries=$((tries + 1))
    done
    case "$state" in
        COMPLETED) return 0 ;;
        "")        echo "  WARNING: job $jobid left the queue but sacct says nothing;" \
                        "treating it as finished" >&2; return 0 ;;
        *)         echo "  job $jobid ended as $state" >&2; return 1 ;;
    esac
}

STAGE="${1:?usage: stage_job.sh STAGE COMMAND [ARGS...]}"; shift
[ "$#" -gt 0 ] || { echo "stage_job.sh: no command given" >&2; exit 2; }

if [ "${STAGE_LOCAL:-0}" = "1" ] || ! command -v sbatch >/dev/null 2>&1; then
    echo "stage[$STAGE]: running in place"
    "$@"
    exit $?
fi

GRES="${STAGE_GRES:-}"
case "$GRES" in
    *gpu*) PARTITION="${STAGE_PARTITION:-gpu}" ;;
    *)     PARTITION="${STAGE_PARTITION:-norm}" ;;
esac

LOGDIR="${STAGE_LOGDIR:-$PWD/stage_jobs}"
mkdir -p "$LOGDIR"
STAMP="$(date +%Y%m%d_%H%M%S)_$$"
SCRIPT="$LOGDIR/${STAGE}_${STAMP}.sh"
LOG="$LOGDIR/${STAGE}_${STAMP}.out"

# Quoted once, here, so a path with spaces or a {placeholder} the loop already
# filled in survives the trip to the compute node unchanged.
QUOTED="$(printf '%q ' "$@")"

{
    echo "#!/bin/bash"
    echo "#SBATCH --job-name=al_${STAGE}"
    echo "#SBATCH --partition=${PARTITION}"
    echo "#SBATCH --nodes=1"
    echo "#SBATCH --ntasks=1"
    echo "#SBATCH --cpus-per-task=${STAGE_CPUS:-8}"
    [ -n "$GRES" ] && echo "#SBATCH --gres=${GRES}"
    echo "#SBATCH --mem=${STAGE_MEM:-64g}"
    echo "#SBATCH --time=${STAGE_TIME:-12:00:00}"
    echo "#SBATCH --output=${LOG}"
    echo "set -euo pipefail"
    if [ -n "${STAGE_MODULES:-}" ]; then
        echo "module purge 2>/dev/null || true"
        for m in ${STAGE_MODULES}; do echo "module load $m"; done
    fi
    if [ -n "${STAGE_ENV:-}" ]; then
        echo 'source "$(conda info --base)/etc/profile.d/conda.sh"'
        echo "conda activate ${STAGE_ENV}"
    fi
    case "$GRES" in
        *lscratch*) echo 'export SCHRODINGER_TMPDIR="/lscratch/${SLURM_JOB_ID}"'
                    echo 'mkdir -p "$SCHRODINGER_TMPDIR"' ;;
    esac
    # Lightning/DDP leftovers from the driver's environment confuse the trainer.
    echo "unset WORLD_SIZE RANK LOCAL_RANK MASTER_ADDR MASTER_PORT"
    echo "export OMP_NUM_THREADS=\"\${SLURM_CPUS_PER_TASK:-${STAGE_CPUS:-8}}\""
    echo "cd $(printf '%q' "$PWD")"
    echo "echo \"stage[$STAGE] on \$(hostname), cpus \${SLURM_CPUS_PER_TASK:-?}, gres ${GRES:-none}\""
    echo "$QUOTED"
} > "$SCRIPT"
chmod +x "$SCRIPT"

echo "stage[$STAGE]: submitting ${SCRIPT##*/} (${PARTITION}, ${STAGE_CPUS:-8} cpu${GRES:+, $GRES}, ${STAGE_TIME:-12:00:00})"
set +e
# shellcheck disable=SC2086
submit_and_wait "$SCRIPT" ${STAGE_EXTRA:-}
status=$?
set -e

if [ -f "$LOG" ]; then
    echo "----- ${LOG##*/} -----"
    cat "$LOG"
    echo "----------------------"
fi
if [ "$status" -ne 0 ]; then
    echo "stage[$STAGE]: FAILED (exit $status); script kept at $SCRIPT" >&2
fi
exit $status
