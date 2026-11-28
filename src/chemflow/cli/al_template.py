"""The commented ``al.yaml`` that ``chemflow active-learn generate`` writes.

Kept out of the CLI module because it is mostly prose: the generated file is the
main documentation for a campaign, and the comments beside each key are what
stop somebody guessing. Schema 2 (stage-structured) — see
``active_learning/config_v2.py`` for the translator and
``example/active_learning/al.yaml`` for a filled-in reference.

Only the chosen engine's block is written, so the file you read is the file that
runs.
"""

from __future__ import annotations

import textwrap

#: engine -> its block inside ``stages.stage_loop.docking`` (indented on use)
_ENGINE_BLOCKS: dict[str, str] = {
    "vsw": """\
engine: vsw                   # Schrodinger Virtual Screening Workflow
receptor: "grid/grid_target.zip"      # Glide grid .zip
modules: [schrodinger]
# LigPrep -> SampleRings -> PostLigPrep -> Glide SP, keeping 100% of the batch so
# every compound sent comes back with a label. Write the wrapper with:
#   chemflow active-learn scaffold --which vsw
vsw:
  ligprep_jobs: 8             # -host_ligprep localhost:8  (prep is IO-bound)
  docking_jobs: 32            # -host_glide   localhost:32 (the wall clock)
                              # Subjobs run on the node the loop holds, so ask
                              # sbatch for at least the Glide number.
  constraint: false           # true = dock under the grid's own constraints
  constraints: auto           # auto = every constraint the grid's .cons defines;
                              # or name them: ["C:ARG:557:HH21(hbond)"]
  require: ALL                # ALL, or how many a pose must satisfy
  # A constraint makes the score CONDITIONAL: compounds that cannot satisfy it
  # get no pose and therefore no label, so the loop never learns about them.
  # List what a grid offers:
  #   VSW_LIST_CONS=1 bash vsw_dock.sh x.smi grid.zip out.csv
# target: docking_score (lower = better); poses: *SP_OUT_1*pv.maegz
""",
    "glide": """\
engine: glide                 # LigPrep then Glide SP, no VSW driver
receptor: "grid/grid_target.zip"      # Glide grid .zip
modules: [schrodinger]
# Two jobs and two logs instead of a staged funnel, and nothing in between can
# drop a compound the loop wants a label for. Wrapper:
#   chemflow active-learn scaffold --which glide
glide:
  ligprep_jobs: 8
  docking_jobs: 32
  constraint: false
  constraints: auto           # GLIDE_LIST_CONS=1 bash glide_dock.sh … to list
  require: ALL
# target: docking_score (lower = better); poses: *_pv.maegz
""",
    "vina": """\
engine: vina                  # Meeko/OpenBabel prep + AutoDock Vina
receptor: "receptor.pdbqt"    # rigid receptor .pdbqt
modules: [autodock-vina, openbabel]
command: ""                   # "" -> vina_dock.sh {batch} {receptor} {out}
options: ""                   # your wrapper's own flags (box, exhaustiveness, …)
# target: vina_score (lower = better)
# poses: none exposed to ChemFlow -> GNINA rescoring is not available here
""",
    "gnina": """\
engine: gnina                 # CNN-scored docking (own env: chemflow gnina-env install)
receptor: "receptor.pdb"      # receptor .pdb WITH hydrogens
modules: []                   # none — gnina runs in its own conda env
# REQUIRED: gnina needs a BOX on top of the receptor.
options: "--gnina-autobox-ligand crystal_ligand.sdf --gnina-exhaustiveness 8"
#   --gnina-autobox-ligand F                    box from a reference ligand
#   --gnina-center X,Y,Z --gnina-size X,Y,Z     explicit box instead
#   --gnina-cnn-scoring rescore|refinement|none refinement ~10x slower
# targets: cnn_affinity (HIGHER = better, primary), cnn_score, gnina_affinity
""",
    "diffdock": """\
engine: diffdock              # DiffDock-L (own env: chemflow diffdock-env install)
receptor: "receptor.pdb"      # no box needed
modules: []
options: "--samples 10 --steps 20"
# target: diffdock_confidence (HIGHER = better) — a POSE confidence, NOT an
# affinity. Keep the GNINA rescore on so the surrogate also gets a real target.
""",
    "boltz2": """\
engine: boltz2                # Boltz-2 ML co-folding + affinity (AlchemFold)
receptor: "target.fasta"      # protein SEQUENCE / FASTA, not a structure
modules: []
options: ""
# targets: affinity_pred_value (LOWER = better, dG-like) and
#          affinity_probability_binary (higher = better)
# poses: not exposed as a rescore input -> rescore disabled
""",
}

#: engines whose poses the GNINA rescore step can read
_RESCORABLE = ("vsw", "glide", "diffdock")

_RESCORE_ON = """\
rescore:
  enabled: true               # a second, cheap opinion on the SAME poses
  engine: gnina
  ratio: 100%                 # share of the docked batch to rescore, best first
  receptor: "{rescore_receptor}"{note}
  metrics: [CNNscore, CNNaffinity]      # CNN_VS = their product, derived
  options: ""                 # e.g. "--gnina-cnn crossdock_default2018"
  modules: []
  poses: rescore_poses_round{{number}}.sdf
  csv: rescore_round{{number}}.csv
# -> the surrogate trains MULTITASK on {targets}
"""

_RESCORE_OFF = """\
rescore:
  enabled: false              # {why}
# -> no extra targets; the surrogate trains on {targets}
"""


def build_template(engine: str = "vsw", rescore: str = "gnina") -> str:
    """Render al.yaml for ONE docking engine (+ the optional GNINA rescore)."""
    engine = (engine or "vsw").strip().lower()
    if engine not in _ENGINE_BLOCKS:
        raise ValueError(f"engine must be one of {sorted(_ENGINE_BLOCKS)} (got {engine!r})")
    from chemflow.active_learning.workflows.oracles import _ENGINES

    spec = _ENGINES[engine]
    targets = list(spec["columns"])
    want = (rescore or "none").strip().lower() not in ("", "none", "no", "false", "0")

    why = "train on the docking score alone"
    if want and engine == "gnina":
        want, why = False, "the gnina oracle already reports cnn_affinity and cnn_score"
    elif want and engine not in _RESCORABLE:
        want, why = False, f"the {engine} oracle exposes no poses for GNINA to rescore"

    if want:
        # cnn_vs is derived from the other two (CNNscore x CNNaffinity) and is
        # trained like any other target, so it can be ranked on.
        targets = list(dict.fromkeys(
            targets + ["cnn_affinity", "cnn_score", "cnn_vs"]))
        is_pv = spec["pose_kind"] == "pv"
        rescore_block = _RESCORE_ON.format(
            targets=", ".join(targets),
            rescore_receptor=("" if is_pv else "receptor.pdb"),
            note=("   # empty: split out of the pose-viewer file"
                  if is_pv else "   # receptor .pdb WITH hydrogens"))
    else:
        rescore_block = _RESCORE_OFF.format(targets=", ".join(targets), why=why)

    # The default rank order: the docking energy cuts first (cheap, and the
    # thing the oracle actually measured), then CNNscore re-ranks the survivors
    # on a different view of the same pose. CNNaffinity is recorded either way.
    # The docking energy is the hard cut: cheap, and the thing the oracle really
    # measured. GNINA's CNN_VS (CNNscore x CNNaffinity, its own virtual-screening
    # composite) then RANKS the survivors — ranking rather than cutting, so a
    # compound the CNN is unsure about can still be explored by ucb.
    rank_by = [targets[0]]
    primary = "cnn_affinity" if "cnn_affinity" in targets else targets[0]
    # Only regressable quantities are worth TRAINING on: an energy and a pK-like
    # affinity. cnn_score is a pose-quality probability and cnn_vs is their
    # product — both are recorded, and both are used at the END, on measured
    # values: cnn_score gates out poses the CNN does not believe, cnn_vs orders
    # what is left.
    train_on = [t for t in targets if t in ("docking_score", "cnn_affinity",
                                            "vina_score", "diffdock_confidence",
                                            "affinity_pred_value")] or targets[:1]
    return _TEMPLATE.format(
        engine=engine,
        engine_block=textwrap.indent(_ENGINE_BLOCKS[engine], " " * 6),
        rescore_block=textwrap.indent(rescore_block, " " * 6),
        primary=primary,
        targets=", ".join(targets),
        rank_by="[" + ", ".join(rank_by) + "]",
        train_on="[" + ", ".join(train_on) + "]",
        gate=("\n      require: {CNNscore: \">= 0.5\"}   # drop poses the CNN "
              "does not believe\n      rank_by: CNN_VS"
              if "cnn_vs" in targets else
              "\n      rank_by: " + primary),
        n_targets=len(targets),
        mode="multitask" if len(targets) > 1 else "single-task",
    )


_TEMPLATE = """\
# ===================================================================
# ChemFlow active-learning virtual screening (Deep-Docking style).
#
# Each round a Chemprop surrogate scores a slice of the library; the docking
# oracle only runs on the compounds acquisition selects. The file is written as
# the STAGES the loop runs, in order:
#
#     seed_generation -> stage_loop (docking -> ml) xN -> final_screening
#
# Generated for engine: {engine} — only this engine's keys are here.
# Numbers may carry separators ("100,000"); ratios may be "10%", 0.1 or a count;
# filenames may carry {{number}}, replaced by the round index.
#
#   chemflow active-learn scaffold --which all   # wrapper scripts for your cluster
#   chemflow active-learn run al.yaml --dry-run  # print the plan, run nothing
#   chemflow active-learn submit al.yaml         # or: one SLURM job for the lot
# ===================================================================

workdir: .                      # paths below are relative to the config file
job_name: al_run                # everything lands in <workdir>/<job_name>/
                                #   labels.csv    cumulative training set
                                #   round_N/      batch, oracle output, predictions
                                #   top_hits.csv  final ranking
                                #   manifest.json what ran, with which settings

# --- Library -----------------------------------------------------------------
# A vendor preset fills the shard glob and the SMILES/id columns; 'custom' means
# you set them. .bz2/.gz are read transparently; SDF and CSV are converted once.
library: enamine_real           # enamine_real | zinc20 | custom
library_shards: "screen_db/enamine_real/*.cxsmiles.bz2"
smiles_column: 0                # column INDEX in the shard files (custom only)
id_column: 1
rounds: 5                       # active-learning iterations

stages:

  # ----------------------------------------------------------------- round 0
  seed_generation:
    random_seed: 0              # seeds every draw; keep it to reproduce a run
    fetch_seed_size: 2,000      # compounds drawn for round 0 (no model yet)
    strategy: diverse           # diverse (MaxMin) | scaffold (Butina) | random
                                # diverse at 10^5 is hours of RDKit: use random
                                # with a scan_cap for a big seed.
    pool: 0                     # oversample the diverse pick draws from (0 = ~20x)
    scan_cap: 0                 # max records read per shard (0 = auto)
    seed_include: ""            # your own compounds: .smi, or a CSV with a smiles
                                # column (reference series, in-house, literature)
    seed_include_need_dock: true    # false = that CSV already carries the score
                                # columns; they are reused, not re-docked
    seed_from_include_only: false   # true = round 0 IS that file, nothing sampled

  # ------------------------------------------------------------- every round
  stage_loop:

    docking:
{engine_block}
      # How many compounds this round sends to the oracle. Round 1+ takes them
      # from the predicted library by a two-step cut: top 2N by the first metric
      # below, then top N by the second. One number, instead of a funnel you
      # have to assemble.
      dock_top_n: 2,000
      rank_by: {rank_by}
      keep_positive_score: false    # a docking score >= 0 means the compound did
                                # not fit the site: the value is an artefact, so
                                # it is dropped. The compound stays marked as
                                # docked and is never offered again.

      # What each round leaves next to its scores, for you rather than the loop.
      extract_ligand_pose: true
      ligand_pose: poses_round{{number}}.sdf        # ligand_id, smiles, scores as SD
      extract_receptor_pdb: true
      receptor_pdb: receptor_round{{number}}.pdb
      docking_csv: docking_round{{number}}.csv      # the same numbers, flat

{rescore_block}
    ml:
      model: chemprop
      number_models: 1          # ensemble per round. >1 costs N x GPU and buys
                                # the uncertainty ucb/thompson need (sigma)
      config: ""                # "" = ChemFlow writes the TOML; or point at your
                                # own and it fills in dataset/targets/seed/output
      render_config: true       # false = pass your TOML through untouched
      restart: scratch          # scratch | warm (continue from last round's model)
      training_metrics: {train_on}
                                # what the surrogate LEARNS. [] would be every
                                # target the oracles produce
                                # ({n_targets} here, {mode}: {targets})
      primary_metric: {primary}
                                # what acquisition RANKS by (with ucb's sigma on
                                # top). The rank_by cuts above decide who is
                                # eligible; this decides who goes first, so a
                                # metric here narrows nothing on its own.
                                # The others are
                                # auxiliary tasks sharing the encoder. Chemprop
                                # masks a missing target, so a failed rescore
                                # still leaves the docking label usable.
      overrides: {{}}             # TOML keys as "Section.key: value", e.g.
                                #   TrainingConfig.num_epochs: 150
                                #   ChempropConfig.dropout: 0.35
      # The training set need not be every compound ever docked.
      sample_size_per_round: 0  # 0 = train on all of labels.csv
      sample_method: random     # random | diverse (Bemis-Murcko round-robin)
      maximum_samples_from_each_cluster: 0

      # How much of the library a round scores, and how that slice is drawn.
      predict_size_per_round: 0     # 0 = the whole library every round
      fetch_method_from_db: random  # random | parts (disjoint slices, no overlap)

      acquisition: ucb          # greedy | ucb | thompson | random
      kappa: 1.0                # ucb exploration weight: pred +/- kappa*sigma
      acquisition_max_per_cluster: 0   # cap per 'cluster' value in preds.csv

      # Scoring command. Must write {{out}} as id,pred[,sigma][,smiles][,cluster].
      # The default is the scaffolded sharded runner: it splits the library into
      # ~250k-compound tasks, runs one chemprop call per task with the whole
      # ensemble (--model-paths … --uncertainty-method ensemble), submits them as
      # a SLURM array, waits, merges and sorts. Finished shards are skipped on a
      # re-run, so a failed task costs one shard, not the round.
      predict_command: 'bash predict_shards.sh "{{model}}" "{{library}}" "{{out}}" {{metric}} 250000 {{direction}}'

  # ------------------------------------------- once, after the last round
  # The loop exists to earn a surrogate worth trusting; this is where you spend
  # that trust. Compounds docked during the loop are excluded — you never pay
  # for the same compound twice.
  final_screening:
    prediction:
      enabled: true
      predict_again: false      # false = reuse the last round's preds.csv
      n_tasks: 40               # SLURM array tasks for the whole-library pass
      n_subset: 0               # shards (0 = one per task)
      keep_top_n: 1,000,000     # the shortlist: the big spend of the campaign
    sp_docking:
      enabled: true             # false = write final/batch.smi and stop
      keep_top_ratio: 10%       # of what is docked here, by docking score
    rescore:
      enabled: true
      keep_top_ratio: 100%      # of the SP survivors, by the CNN metric

    # The last word, on MEASURED numbers rather than predictions. `require` is
    # a gate (a pose the CNN is unsure about is not a hit, however good its
    # affinity looks); `rank_by` only orders what survives, which is where a
    # composite like CNN_VS belongs.
    selection:{gate}

# --- Housekeeping -------------------------------------------------------------
# preds.csv has one row per library compound (tens of GB at 10^8) and is dead
# once the next batch is chosen; the oracle work dirs hold the POSES, which you
# need again for MM-GBSA, clustering or PyMOL.
cleanup: none                   # none | preds | work | all
cleanup_keep_rounds: 1          # how many recent rounds keep their preds.csv
top_n: 0                        # rows in top_hits.csv (0 = every docked compound)

# --- Where each stage runs ------------------------------------------------------
# The driver blocks on one stage at a time:
#   seed -> dock -> rescore -> acquire -> train -> fetch -> predict -> select
# Run them all in one allocation and it must be sized for the greediest (32 cores
# AND a GPU, held for the whole campaign). Submitted per stage, each asks for what
# it needs, every stage shows up in sjobs with its own walltime, and the driver
# itself needs two cores:
#
#   chemflow active-learn submit al.yaml --preset al-cpu-driver
#
# The cost is a queue wait per stage per round, so the cheap stages (seed,
# acquire, fetch, select — Python the driver owns) always run in the driver.
# `submit` as a bare word means the heavy three: dock, rescore, train.
stage_jobs: {{}}                  # {{}} = all inline. Or: submit
                                #   or: {{dock: submit, train: submit}}
# Per-stage resources, merged over the built-in defaults
# (dock: 32 cpu/120g/2 days + lscratch:400; train & rescore: 1 GPU/8 cpu/64g/12h).
# stage_resources:
#   dock: {{cpus: 56, mem: 240g, time: "3-00:00:00", gres: "lscratch:800"}}
#   train: {{gres: "gpu:a100:1", time: "08:00:00"}}
"""
