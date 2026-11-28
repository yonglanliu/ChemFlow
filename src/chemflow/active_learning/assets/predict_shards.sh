#!/bin/bash
# predict_shards.sh MODEL_DIR LIBRARY_GLOB OUT_CSV [METRIC] [CHUNK] [SORT] [TOP] \
#                   [SAMPLE] [SAMPLE_SEED]
#
# Score a whole library with the round's Chemprop model(s) and write the one CSV
# the active-learning loop reads:  id,pred,sigma,smiles[,<other targets>]
#
#   split -> predict (+ uncertainty in the same pass) -> merge -> sort
#
# Point al.yaml at it:
#   predict_command: "bash /path/to/predict_shards.sh {model} {library} {out} {metric}"
#
# WHY SHARDED
# -----------
# A million compounds is ~10-30 min of GPU in one process — tolerable, but a single
# long job loses everything to one node hiccup and waits behind the scheduler for a
# big slot. Split into tasks of ~10-30 min (CHUNK below) and each one backfills
# almost immediately, a failure costs one shard, and the same script scales to the
# 10^8 case without a rewrite. Finer than that is wasted: every task pays ~30-60 s
# for imports, CUDA init and loading the model.
#
# ENSEMBLES
# ---------
# Every model_*/best.pt under MODEL_DIR is passed to ONE chemprop call
# (--model-paths a b c), so the data is featurized once and the members' spread
# becomes the uncertainty column --- which is exactly the sigma that UCB and
# Thompson need. Three models this way cost far less than three separate jobs.
#
# ARGUMENTS
#   MODEL_DIR      round model dir; <MODEL_DIR>/model_*/best.pt are the checkpoints
#   LIBRARY_GLOB   shard glob, e.g. 'screen_db/enamine_real/*.cxsmiles.bz2'
#   OUT_CSV        merged output: id,pred,sigma,smiles
#   METRIC         which target becomes 'pred' for a multitask model (default: the
#                  first prediction column chemprop writes)
#   CHUNK          compounds per task (default 250000; 0 = one task per library shard)
#   SORT           asc (lower score = better, the default: docking energies) | desc
#                  (higher = better: CNNaffinity, confidence) | none
#   SAMPLE         score part of the library instead of all of it. Two forms:
#                    "i/k"  PARTITION — part i of k, split by a hash of the compound
#                           id. Parts are DISJOINT and cover the library, so
#                           successive rounds never re-score the same compounds.
#                           Write it as "{round}/10" and each round takes the next
#                           tenth. This is the one you want.
#                    N      a random sample of N compounds (with SAMPLE_SEED). Two
#                           such draws OVERLAP by chance -- 1M out of 10M repeats
#                           ~10% of its compounds -- so prefer "i/k".
#                  0 = the whole library (the default).
#   SAMPLE_SEED    RNG seed for the N form; also salts the hash for "i/k", so a
#                  different seed gives a different (still disjoint) partitioning.
#   TOP            keep only the best TOP rows after sorting (0 = keep all). At 10^8
#                  the merged file is tens of GB and acquisition only ever looks at
#                  the good end --- but keep TOP well above batch_size, because
#                  compounds already docked are dropped from it afterwards.
#
# ENV OVERRIDES
#   PREDICT_LOCAL=1        run the tasks here, sequentially, instead of sbatch
#   PREDICT_JOBS=N         local parallelism (default 1; only with PREDICT_LOCAL)
#   PREDICT_PARTITION=gpu  SLURM partition           PREDICT_GPU=1 (--gres=gpu:N)
#   PREDICT_TIME=2:00:00   per-task walltime         PREDICT_CPUS=8
#   PREDICT_MEM=32g        per-task memory           PREDICT_ENV=chemflow (conda env)
#   PREDICT_BATCH=1000     chemprop --batch-size     PREDICT_WORKERS=8
#   PREDICT_KEEP=1         keep the per-shard inputs/outputs (default: deleted)
#   PREDICT_SMILES_COL=0   column index of SMILES in the shards   PREDICT_ID_COL=1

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

MODEL_DIR="${1:?MODEL_DIR}"; LIBRARY="${2:?LIBRARY_GLOB}"; OUT="${3:?OUT_CSV}"
METRIC="${4:-}"; CHUNK="${5:-${PREDICT_CHUNK:-250000}}"
SORT="${6:-${PREDICT_SORT:-asc}}"; TOP="${7:-${PREDICT_TOP:-0}}"
SAMPLE="${8:-${PREDICT_SAMPLE:-0}}"; SAMPLE_SEED="${9:-${PREDICT_SAMPLE_SEED:-0}}"

WORK="$(dirname "$OUT")/predict_shards"
mkdir -p "$WORK"
SMILES_COL="${PREDICT_SMILES_COL:-0}"
ID_COL="${PREDICT_ID_COL:-1}"

# --- checkpoints -----------------------------------------------------------
shopt -s nullglob
CKPTS=("$MODEL_DIR"/model_*/best.pt)
shopt -u nullglob
if [ ${#CKPTS[@]} -eq 0 ]; then
    echo "predict_shards: no model_*/best.pt under $MODEL_DIR" >&2
    exit 1
fi
echo "predict_shards: ${#CKPTS[@]} model(s) from $MODEL_DIR"

# --- 1. library -> shard CSVs (smiles,id), CHUNK rows each ------------------
# Written by python so .bz2/.gz, CXSMILES '|...|' blocks and header lines are
# handled exactly as the rest of the loop handles them.
python3 - "$WORK" "$LIBRARY" "$CHUNK" "$SMILES_COL" "$ID_COL" "$SAMPLE" "$SAMPLE_SEED" <<'PYEOF'
import bz2, csv, glob, gzip, hashlib, random, sys
from pathlib import Path

work, pattern, chunk, smi_col, id_col, sample_raw, sample_seed = sys.argv[1:8]
work, chunk, smi_col, id_col = Path(work), int(chunk), int(smi_col), int(id_col)
sample_seed = int(sample_seed)
sample = 0 if "/" in str(sample_raw) else int(sample_raw)

def opener(path):
    if path.endswith(".bz2"):
        return bz2.open(path, "rt", encoding="utf-8", errors="replace")
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")

shards = sorted(glob.glob(pattern))
if not shards:
    sys.exit(f"predict_shards: no library shards matched {pattern!r}")

index, rows, writer, handle = 0, 0, None, None

def new_part():
    global index, rows, writer, handle
    if handle is not None:
        handle.close()
    path = work / f"part_{index:04d}.csv"
    handle = path.open("w", newline="", encoding="utf-8")
    writer = csv.writer(handle)
    writer.writerow(["smiles", "id"])
    index += 1
    rows = 0

def records():
    """Every (smiles, id) in the library, in file order."""
    for shard in shards:
        with opener(shard) as fh:
            for line in fh:
                fields = line.split("\t") if "\t" in line else line.split()
                if max(smi_col, id_col) >= len(fields):
                    continue
                smi = fields[smi_col].strip().split()[0]   # drop a CXSMILES block
                cid = fields[id_col].strip()
                if not smi or not cid or smi.lower() == "smiles":
                    continue
                yield shard, smi, cid


total = 0
part_i = part_k = 0
if "/" in str(sample_raw):
    part_i, part_k = (int(x) for x in str(sample_raw).split("/", 1))
    if part_k < 1:
        sys.exit("predict_shards: SAMPLE 'i/k' needs k >= 1")
    part_i %= part_k            # round 7 of 5 parts wraps to part 2
if part_k:
    # Hash partition: every compound lands in exactly one part, so the parts are
    # disjoint by construction and together cover the library. Nothing is stored
    # between rounds -- the same id always hashes to the same part.
    new_part()
    seen = 0
    for _shard, smi, cid in records():
        seen += 1
        digest = hashlib.sha1(f"{sample_seed}:{cid}".encode()).digest()
        if int.from_bytes(digest[:8], "big") % part_k != part_i:
            continue
        writer.writerow([smi, cid])
        rows += 1
        total += 1
        if chunk and rows >= chunk:
            new_part()
    print(f"predict_shards: partition {part_i}/{part_k} -> {total:,} of {seen:,} "
          f"compounds (disjoint from the other parts)", flush=True)
elif sample:
    # Reservoir sample: one pass, no index of the library, and seeded so a
    # DIFFERENT round draws a DIFFERENT subset. Scoring the same subset every
    # round would hide the rest of the library from the loop forever.
    rng = random.Random(sample_seed)
    keep, seen = [], 0
    for _shard, smi, cid in records():
        seen += 1
        if len(keep) < sample:
            keep.append((smi, cid))
        else:
            j = rng.randrange(seen)
            if j < sample:
                keep[j] = (smi, cid)
    print(f"predict_shards: sampled {len(keep):,} of {seen:,} compounds "
          f"(seed {sample_seed}) — NOTE: random samples from different rounds "
          "overlap; use SAMPLE='{round}/k' for disjoint parts", flush=True)
    new_part()
    for smi, cid in keep:
        writer.writerow([smi, cid])
        rows += 1
        total += 1
        if chunk and rows >= chunk:
            new_part()
else:
    new_part()
    last_shard = None
    for shard, smi, cid in records():
        if not chunk and last_shard is not None and shard != last_shard:
            new_part()          # chunk=0 -> one task per library shard
        last_shard = shard
        writer.writerow([smi, cid])
        rows += 1
        total += 1
        if chunk and rows >= chunk:
            new_part()
if handle is not None:
    handle.close()
print(f"predict_shards: {total:,} compounds -> {index} task(s)", flush=True)
PYEOF

PARTS=("$WORK"/part_*[0-9].csv)
NPARTS=${#PARTS[@]}
# A trailing empty part is normal (the splitter opens one before it knows there is
# no more data); drop it so the array does not run a no-op task.
LAST="${PARTS[$((NPARTS-1))]}"
if [ "$(wc -l < "$LAST")" -le 1 ]; then
    rm -f "$LAST"
    PARTS=("$WORK"/part_*[0-9].csv)
    NPARTS=${#PARTS[@]}
fi
[ "$NPARTS" -gt 0 ] || { echo "predict_shards: library produced no compounds" >&2; exit 1; }

# --- 2. one chemprop predict per shard --------------------------------------
RUNNER="$WORK/run_one.sh"
cat > "$RUNNER" <<EOF
#!/bin/bash
set -euo pipefail
PART="\$1"
OUTP="\${PART%.csv}.pred.csv"
[ -s "\$OUTP" ] && { echo "reuse \$OUTP"; exit 0; }   # resume: skip finished shards
UNC=()
if [ ${#CKPTS[@]} -gt 1 ]; then UNC=(--uncertainty-method ensemble); fi
chemprop predict --test-path "\$PART" \\
    --smiles-columns smiles \\
    --model-paths ${CKPTS[@]} \\
    --preds-path "\$OUTP" \\
    --batch-size "${PREDICT_BATCH:-1000}" \\
    --num-workers "${PREDICT_WORKERS:-8}" \\
    "\${UNC[@]}"
EOF
chmod +x "$RUNNER"

if [ -n "${PREDICT_LOCAL:-}" ] || ! command -v sbatch >/dev/null 2>&1; then
    echo "predict_shards: running $NPARTS task(s) locally (PREDICT_JOBS=${PREDICT_JOBS:-1})"
    printf '%s\n' "${PARTS[@]}" | xargs -P "${PREDICT_JOBS:-1}" -I{} "$RUNNER" {}
else
    ARRAY="$WORK/predict.sbatch"
    cat > "$ARRAY" <<EOF
#!/bin/bash
#SBATCH --job-name=al_predict
#SBATCH --partition=${PREDICT_PARTITION:-gpu}
#SBATCH --gres=gpu:${PREDICT_GPU:-1}
#SBATCH --cpus-per-task=${PREDICT_CPUS:-8}
#SBATCH --mem=${PREDICT_MEM:-32g}
#SBATCH --time=${PREDICT_TIME:-2:00:00}
#SBATCH --array=0-$((NPARTS-1))
#SBATCH --output=$WORK/logs/%x_%A_%a.out
set -euo pipefail
mkdir -p "$WORK/logs"
source ~/bin/myconda 2>/dev/null || true
conda activate "${PREDICT_ENV:-chemflow}" 2>/dev/null || true
PART=\$(printf '$WORK/part_%04d.csv' \$SLURM_ARRAY_TASK_ID)
"$RUNNER" "\$PART"
EOF
    mkdir -p "$WORK/logs"
    echo "predict_shards: submitting an array of $NPARTS task(s) and waiting"
    submit_and_wait "$ARRAY"
fi

# --- 3. merge the per-shard predictions -> id,pred,sigma,smiles -------------
# Joined by ROW ORDER: chemprop writes one prediction row per input row, in order,
# and that is the only thing every chemprop version agrees on (which input columns
# get echoed into the preds file has changed between releases).
python3 - "$WORK" "$OUT.unsorted" "$METRIC" <<'PYEOF'
import csv, sys
from pathlib import Path

work, out, metric = Path(sys.argv[1]), Path(sys.argv[2]), (sys.argv[3] or "").strip()

def pick(names, metric):
    """(prediction column, uncertainty column, other prediction columns).

    A multitask model writes one column per target. The chosen one becomes 'pred'
    (what acquisition ranks by); the rest are carried through under their own names
    so predict_filter can funnel on them --- best 10% by predicted docking score,
    then the best 20% of those by predicted CNNscore.
    """
    skip = {"smiles", "id"}
    cols = [c for c in names if c.lower() not in skip]
    unc = next((c for c in cols if c.lower().endswith(
        ("_unc", "_uncertainty", "_std", "_sd", "_mc_std", "_var"))), None)
    preds = [c for c in cols if c != unc]
    chosen = None
    if metric:
        chosen = (next((c for c in preds if c.lower() == metric.lower()), None)
                  or next((c for c in preds if c.lower().startswith(metric.lower())), None))
        if chosen and unc is None:
            unc = next((c for c in cols if c.lower().startswith(metric.lower())
                        and c != chosen), None)
    if chosen is None:
        chosen = preds[0] if preds else None
    return chosen, unc, [c for c in preds if c != chosen]

parts = sorted(p for p in work.glob("part_*.csv")
               if not p.name.endswith(".pred.csv"))
written = skipped = 0
# The header has to be settled before the first row is written, so look at one
# prediction file up front; every shard comes from the same model(s).
extras = []
for part in parts:
    pred_path = part.with_suffix(".pred.csv")
    if pred_path.is_file():
        with pred_path.open(encoding="utf-8") as fh:
            _, _, extras = pick(csv.DictReader(fh).fieldnames or [], metric)
        break
with out.open("w", newline="", encoding="utf-8") as fh:
    writer = csv.writer(fh)
    writer.writerow(["id", "pred", "sigma", "smiles"] + extras)
    for part in parts:
        pred_path = part.with_suffix(".pred.csv")
        if not pred_path.is_file():
            print(f"  MISSING {pred_path.name} — that shard did not finish", flush=True)
            continue
        with part.open(encoding="utf-8") as pf, pred_path.open(encoding="utf-8") as qf:
            src = csv.DictReader(pf)
            got = csv.DictReader(qf)
            pcol, ucol, _ = pick(got.fieldnames or [], metric)
            if pcol is None:
                print(f"  no prediction column in {pred_path.name}", flush=True)
                continue
            for row, pred in zip(src, got):
                value = pred.get(pcol, "")
                if value in ("", None):
                    skipped += 1
                    continue
                writer.writerow([row["id"], value,
                                 pred.get(ucol, "") if ucol else "", row["smiles"]]
                                + [pred.get(c, "") for c in extras])
                written += 1
print(f"predict_shards: wrote {written:,} predictions -> {out}"
      + (f" ({skipped:,} empty)" if skipped else ""), flush=True)
if not written:
    sys.exit("predict_shards: no predictions were produced")
PYEOF

# --- 4. sort, best first ----------------------------------------------------
# GNU sort spills to disk, so this works at 10^8 rows where an in-memory sort
# would not. The header is kept on top.
case "$SORT" in
    none|"")
        mv "$OUT.unsorted" "$OUT"
        ;;
    asc|desc)
        # The reverse flag has to ride ON THE KEY: when a key carries its own
        # ordering options (here 'g'), GNU sort ignores the global -r for it.
        KEY="-k2,2g"
        [ "$SORT" = "desc" ] && KEY="-k2,2gr"
        head -1 "$OUT.unsorted" > "$OUT"
        # Sort to a file rather than piping into head: head closes the pipe early,
        # sort dies of SIGPIPE, and `set -o pipefail` would fail the whole script.
        tail -n +2 "$OUT.unsorted" \
            | LC_ALL=C sort -t, "$KEY" -T "$WORK" -S "${PREDICT_SORT_MEM:-25%}" \
              -o "$WORK/sorted.csv"
        if [ "$TOP" -gt 0 ] 2>/dev/null; then
            head -n "$TOP" "$WORK/sorted.csv" >> "$OUT"
            echo "predict_shards: sorted $SORT, kept the best $TOP"
        else
            cat "$WORK/sorted.csv" >> "$OUT"
            echo "predict_shards: sorted $SORT"
        fi
        rm -f "$WORK/sorted.csv" "$OUT.unsorted"
        ;;
    *)
        echo "predict_shards: SORT must be asc | desc | none (got '$SORT')" >&2
        exit 1
        ;;
esac

if [ -z "${PREDICT_KEEP:-}" ]; then
    rm -f "$WORK"/part_*[0-9].csv "$WORK"/part_*.pred.csv
fi
