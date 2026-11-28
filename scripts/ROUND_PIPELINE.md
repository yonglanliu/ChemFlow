# Active-learning round: the manual chain

One round, PDE4B-style, as separate steps you run yourself. Each writes files the next
step reads, so you can inspect or redo any stage without rerunning the rest.

Set these once per round:

```bash
ROUND=round2
GRID=/data/$USER/projects/PDE4/grid/grid_PDE4B.zip
DATA=/data/$USER/projects/PDE4/ai_docking           # where the dataset lives
mkdir -p $DATA/$ROUND
```

## 1-2. Ligand prep + SP docking (Schrödinger VSW)

The VSW template does LigPrep → SampleRings → PostLigPrep → Glide SP, and keeps
**100%** of the batch so every selected compound comes back with a score.

```bash
chemflow active-learn scaffold --which vsw --dir $DATA        # once
VSW_KEEP=1 bash $DATA/vsw_dock.sh $DATA/$ROUND/batch.smi $GRID $DATA/$ROUND/glide_scores.csv
```

Run it inside an allocation; the wrapper then uses `localhost:$SLURM_CPUS_PER_TASK`
and submits nothing. `VSW_KEEP=1` keeps the poses, which step 3 needs.

## 3. Split the pose-viewer file, rescore with GNINA

```bash
$SCHRODINGER/run python3 scripts/pv_split.py \
    $DATA/$ROUND/vsw*SP_OUT_1*pv.maegz --outdir $DATA/$ROUND/gnina_in

chemflow alchemfold dock-batch --engine gnina \
    --ligands $DATA/$ROUND/gnina_in/ligands.sdf \
    --receptor $DATA/$ROUND/gnina_in/receptor.pdb \
    --out $DATA/$ROUND/gnina_scores.csv \
    --workdir $DATA/$ROUND/gnina_run --gnina-mode score
```

`pv_split.py` carries the Glide scores onto the ligand SD fields, so the GNINA CSV
comes back with `r_i_docking_score` beside `cnn_score` and `cnn_affinity`. It also
warns if the poses or receptor have no hydrogens — GNINA tolerates that, MM-GBSA
does not.

## 4. Merge, clean, append to the dataset

```bash
python scripts/merge_round_data.py \
    --scores $DATA/$ROUND/glide_scores.csv $DATA/$ROUND/gnina_scores.csv \
    --dataset $DATA/training_data.csv --round ${ROUND#round}
```

Drops rows with no SMILES and rows with no target at all, resolves duplicate ids by
best score, and appends. A row missing *some* targets is kept — Chemprop masks absent
targets per task. Add `--dedup-structure` to also collapse identical canonical SMILES.

## 5. Scaffold split (train + validation)

```bash
python scripts/scaffold_split.py $DATA/training_data.csv \
    --outdir $DATA/$ROUND/splits --targets docking_score cnn_score
```

Whole scaffolds stay in one split, so validation reflects new chemotypes. Check the
printed "scaffolds shared between splits: 0".

No test set by default: the next round's batch is already an unbiased test — the
model scored it before any of those compounds were docked — so holding compounds
back only costs docking. Add `--sizes 0.8 0.1 0.1` if you want a FROZEN test set for
round-to-round comparability, and then reuse that same one every round.

## 6-7. Training job, one task per seed

```bash
python scripts/make_training_job.py \
    --splits $DATA/$ROUND/splits --workdir $DATA/runs/$ROUND \
    --targets docking_score cnn_score --seeds 5 --round $ROUND
sbatch $DATA/runs/$ROUND/train.sbatch
```

Same data, five initialisations. Average their predictions, and use the spread
between seeds as the acquisition uncertainty in step 9.

## 8. Predict over the library

```bash
chemflow predict --model $DATA/runs/$ROUND/seed_1000/model_0/best.pt \
    --library "screen_db/enamine_real/*.cxsmiles.bz2" \
    --out $DATA/$ROUND/preds/shard_00.csv --uncertainty
```

One array task per shard. Have the prediction carry the SMILES through, or step 9
needs a library scan to recover them.

## 9. Select the next batch, excluding everything already docked

```bash
python scripts/select_next_batch.py "$DATA/$ROUND/preds/*.csv" \
    --exclude $DATA/training_data.csv \
    --n 1000000 --score-col docking_score_pred --lower-is-better \
    --uncertainty-col docking_score_unc --kappa 0.5 \
    --per-cluster 5 --out $DATA/round3/batch
```

`--exclude` takes the accumulated dataset, so nothing is docked twice. If the output
has ids but no SMILES:

```bash
chemflow active-learn fetch $DATA/round3/batch.csv \
    --library enamine_real -o $DATA/round3/batch.smi
```

Then round 3 starts at step 1 with that `batch.smi`.

## What to check each round

* **Enrichment, not R².** On the test set, what fraction of the true top 1% lands in
  the model's predicted top 1%. Below ~5x the model is barely paying for its inference.
* **Train vs validation gap.** A widening gap with flat validation means capacity, not
  data: raise dropout, shrink the hidden dims.
* **Label coverage.** `merge_round_data.py` prints the labelled percentage per target.
  A target falling behind means that oracle is failing quietly.
* **Evaluate on the batch, not on a held-out slice.** Compare round N-1's
  predictions with round N's measured scores: those compounds were chosen blind, so
  it is a real held-out test and it costs nothing. If you do keep a test split,
  freeze it at round 0 and reuse it — a test set that moves makes the numbers
  incomparable.
