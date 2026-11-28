_DEFAULTS = {
    "workdir": ".",                     # run from the current directory …
    "job_name": "ActiveLearningDock",              # … everything is written into <workdir>/<job_name>/
    "library": "custom",                # enamine_real | zinc20 | custom (see _LIBRARY_PRESETS)
    "library_shards": "shards/*.smi",   # id<TAB>smiles per line (gz ok via your cmds)
    "rounds": 5,
    "seed_size": 10000,
    # How many compounds a round docks. 0 / "auto" = however many the predict_filter
    # funnel leaves — the ratios then decide the size, which is what you want when
    # the funnel is the selection ("the best 20%, then the best 10% of those").
    # A number caps it: acquisition keeps that many of the survivors, best first.
    "batch_size": 0,
    "strategy": "ucb",                  # greedy | ucb | thompson | random
    "kappa": 1.0,
    # Funnel over the PREDICTED metrics, applied before acquisition picks the batch
    # and before the final shortlist is cut. Each stage ranks the survivors by one
    # predicted metric and keeps a fraction or a count, cheapest discriminator first:
    #   predict_filter:
    #     - {metric: docking_score, keep: "10%"}
    #     - {metric: cnn_score, keep: "20%"}
    # (shorthand: ["docking_score:10%", "cnn_score:20%"]). Direction per metric comes
    # from the engine registry, so 'best' is the right end for each.
    "predict_filter": [],
    "max_per_cluster": 0,               # 0 = off. Otherwise: at most N compounds per
                                        # 'cluster' value in preds.csv, so one chemotype
                                        # cannot fill the batch. Needs the predict step
                                        # to emit a cluster column.
    "lower_is_better": True,            # docking score: more negative = better
    # top_hits.csv is the docked compounds, best first. 0 = all of them, which is
    # what you want once the final stage has docked a shortlist: a cap would just
    # hide the rest of the measurements you paid for. A number still truncates.
    "top_n": 0,
    "seed": 0,
    # Library file columns. Enamine REAL .cxsmiles = SMILES in col 0, ID in col 1
    # (whitespace/tab separated). A header line (first field 'smiles') is skipped.
    "smiles_column": 0,
    "id_column": 1,
    # --- Seed (round-0) selection ---
    "seed_method": "diverse",           # random | diverse (MaxMin) | scaffold (Butina)
    "seed_pool": 0,                     # oversample the diverse/scaffold pick draws from (0 = ~20x seed_size)
    "seed_include": "",                 # compounds to force into the seed: .smi, or .csv/.tsv with
                                        # a REQUIRED smiles column (id column used if present)
                                        # (reference series, in-house, literature hits - NOT labelled
                                        # as actives: they are oracle-scored like any other compound)
    "seed_include_docked": False,       # are those compounds ALREADY docked with this oracle?
    "seed_include_scores": "",          # if so, their scores: CSV 'id,smiles,<metric>' (or 'id,score').
                                        # They are NOT re-docked: they are dropped from the seed batch
                                        # and their scores are appended to labels.csv after round 0,
                                        # so the surrogate trains on them from the first model.
    "seed_from_include": False,         # round 0 IS the include file — sample nothing from the
                                        # library. With seed_include_docked that means round 0
                                        # docks nothing at all: it just loads your scores, trains
                                        # the first surrogate, and acquisition starts at round 1.
    # --- Oracle: ONE docking engine, plus optional GNINA rescoring ---
    # docking_engine picks the engine and, with it, what `receptor` must be and which
    # training target the scores become (see _ENGINES):
    #   vsw      Schrodinger VSW (LigPrep -> Glide SP)   receptor = Glide grid .zip
    #   glide    Glide only (ligands must be prepared)   receptor = Glide grid .zip
    #   vina     AutoDock Vina                           receptor = .pdbqt
    #   gnina    GNINA CNN docking                       receptor = .pdb (+ a box in
    #                                                    oracle_options)
    #   diffdock DiffDock-L                              receptor = .pdb
    #   boltz2   Boltz-2 co-folding                      receptor = sequence/FASTA
    "docking_engine": "",               # "" → fall back to the legacy `oracle`/`oracles` keys    # Rescore every docked pose with GNINA. ON by default: it is cheap next to docking
    # and adds cnn_affinity + cnn_score as extra training targets, which is what makes
    # the surrogate MULTITASK. Set to "none" for single-task training on the docking
    # score alone.
    "rescore": "gnina",                 # gnina | none
    "rescore_receptor": "",             # .pdb for the rescore step ("" → reuse `receptor`
                                        # when it is already a .pdb, else required)
    "rescore_options": "",              # extra flags for the rescore command
    "oracle": "glide",                  # LEGACY single-oracle key (still honoured)
    "receptor": "",                     # Glide grid .zip, Vina .pdbqt, or a receptor .pdb (gnina)
    "modules": [],                      # `module load` these before the oracle (HPC lmod)
    # Command templates. Placeholders in {braces} are filled each round:
    #   oracle:  {batch} .smi, {receptor}, {out} csv the wrapper must write (id,score),
    #            plus {workdir} (a per-oracle scratch folder) and {options}
    #   train:   {labels} cumulative id,score csv, {model} output model dir
    #   predict: {model}, {library} shard glob, {out} csv (id,pred[,sigma])
    "oracle_command": "",               # empty → use the built-in template for `oracle`
    # Extra flags spliced into a built-in template's {options}. REQUIRED for the gnina
    # oracle, which needs a box, e.g.
    #   oracle_options: "--gnina-autobox-ligand crystal.sdf --gnina-exhaustiveness 8"
    "oracle_options": "",
    # Oracle funnel: of the compounds an oracle scores, how many go on to the NEXT
    # oracle — "100%" (default, every oracle sees the whole batch), "25%", or a count
    # like 500. Selection is by that oracle's own score, best first. Per-oracle
    # `pass_to_next:` overrides this. The last oracle's value is unused.
    "oracle_pass_to_next": "100%",
    "train_command": "chemflow train chemprop {config}",
    "train_config": "",                 # chemprop config.toml TEMPLATE -> {config}. The loop
                                        # copies it per round and fills in dataset_path
                                        # (labels.csv), target_column, workdir, seed,
                                        # ensemble_size and the warm-start checkpoint.
                                        # "" = use the built-in template.
    "train_render": True,               # false = pass train_config through untouched (and the
                                        # three settings below stop applying)
    "train_models": 1,                  # models per round -> [TrainingConfig] ensemble_size.
                                        # >1 costs N x GPU time and buys an uncertainty
                                        # estimate from the spread between members.
    "train_targets": [],                # which targets to train on ([] = every one the oracles
                                        # produce). Use it to train the docking score only while
                                        # still RECORDING the CNN columns.
    "train_restart": "scratch",         # scratch | warm. warm = start from the previous round's
                                        # model_0/best.pt (chemprop --checkpoint): faster to
                                        # converge, but the model keeps the earlier rounds' bias
                                        # and the run is no longer reproducible round by round.
    "train_keep_head": True,            # warm start keeps the FFN head (--checkpoint). false =
                                        # encoder only, fresh head (--from-foundation) — for when
                                        # the target set changed.
    "train_overrides": {},              # extra TOML keys, "Section.key: value", applied on top
                                        # of the template each round, e.g.
                                        #   TrainingConfig.num_epochs: 150
                                        #   ChempropConfig.message_hidden_dim: 300
                                        # This is how the desktop sets epochs/dropout/… without
                                        # making you write a TOML.
    "predict_command": ('bash predict_shards.sh "{model}" "{library}" "{out}" '
                        '{metric} 250000 {direction}'),
                                        # Sharded library prediction: splits the library,
                                        # one chemprop call per shard (SLURM array when
                                        # available, --model-paths for the whole ensemble
                                        # in one pass), merges to id,pred,sigma,smiles.
                                        # Write it with: chemflow active-learn scaffold
                                        # --which predict. Placeholders: {model} {library}
                                        # {out} {metric} {direction} {round} {workdir}.
                                        # Positional 5/6/7 = chunk size, sort order,
                                        # keep-top-N (0 = all).
    # --- Housekeeping ---------------------------------------------------------
    # none  keep everything
    # preds delete library-wide preds.csv once a newer round has them (they are the
    #       biggest files by far: one row per library compound, and regenerating one
    #       is a predict run, no docking)
    # work  delete each round's oracle_*/ and gate/ work dirs — THE POSES. Opt-in:
    #       cheap to delete, expensive to recreate, and needed for MM-GBSA/clustering.
    # all   both
    "cleanup": "none",
    "cleanup_keep_rounds": 1,           # how many recent rounds keep their preds.csv
    # --- Final selection (after the last round) -------------------------------
    # Score the whole library with the final model, take the best final_top_n
    # compounds that were never docked, and dock + rescore THOSE. The run ends on
    # measured scores for a big shortlist rather than on predictions.
    "final_select": False,
    "final_top_n": 1_000_000,
    "final_dock": True,                 # false = write the shortlist, do not dock it
    "final_predict": False,             # true = re-score the library here instead of
                                        # reusing the last round's preds.csv
    "final_filter": [],                 # funnel for the FINAL shortlist only, same shape
                                        # as predict_filter. Empty = reuse predict_filter;
                                        # set it when the shortlist deserves a stricter
                                        # cut than the loop's exploration.
    # --- Torsion strain (Gu et al. 2021; needs MayaChemTools) ----------------
    # A pose that scores well only by twisting the ligand into a conformer it
    # would never occupy is a known docking false positive. "round" drops those
    # scores before they reach the training labels; "final" only gates the
    # shortlist; "off" records nothing. Thresholds are the published ones, in
    # Torsion Energy Units (NOT kcal/mol).
    "strain_filter": "off",             # off | final | round
    # mmff: force-field strain in kcal/mol, RDKit only — nothing to install.
    # teu: the published torsion filter, needs MayaChemTools (a tarball).
    "strain_backend": "mmff",           # mmff | teu | auto
    # kcal/mol, "scaled" (min(2 + 1.5 x rotatable bonds, 12)) or "pNN".
    # A FLAT number on docking output filters flexibility, not strain: on one
    # 8,440-pose set a flat 5 kept every rigid compound and 12% of those with
    # eight rotatable bonds. "scaled" keeps ~65% evenly across flexibility.
    "strain_max_local": "scaled",       # mmff: allowance above the nearest minimum
    "strain_max_global": 10.0,          # mmff: above the GLOBAL minimum (needs confs)
    "strain_confs": 0,                  # mmff: conformers for the global reference
    "strain_rule": "either",            # with confs: either | both
    "strain_jobs": 1,                   # processes for the strain calculation
    "strain_dielectric": "distance",    # mmff: distance | vacuum (see strain.py)
    "strain_epsilon": 4.0,
    "strain_total": 6.0,                # teu: total strain, TEU
    "strain_max_torsion": 1.8,          # teu: worst single torsion, TEU
    "strain_mode": "TotalOrMaxSingleEnergy",
    "mayachemtools": "",                # "" -> $MAYACHEMTOOLS_DIR / the usual places
    # --- Where each stage runs -----------------------------------------------
    # The driver blocks on one stage at a time:
    #   seed -> dock -> rescore -> acquire -> train -> fetch -> predict -> select
    # Run them all in the driver's own allocation and it has to be sized for the
    # greediest (32 cores AND a GPU, held for the whole campaign). `submit` sends
    # a stage to its own SLURM job and waits for it (assets/stage_job.sh,
    # sbatch --wait), so each asks for what it needs and the driver itself needs
    # two cores. The cost is a queue wait per stage per round, which is why the
    # cheap bookkeeping stages default to inline.
    #   dock | rescore | train    the expensive three
    #   predict                   already submits its own array (predict_shards.sh)
    #   seed | acquire | fetch | select   seconds to minutes of Python
    "stage_jobs": {},                   # {} = everything inline. e.g.
                                        #   stage_jobs: {dock: submit, train: submit}
                                        #   stage_jobs: submit        (the heavy three)
    # Per-stage SLURM resources for the stages that are submitted. Anything you
    # leave out falls back to the built-in default for that stage.
    "stage_resources": {},              # e.g. {dock: {cpus: 32, mem: 120g,
                                        #              time: "2-00:00:00",
                                        #              gres: "lscratch:400"}}
    # --- Stage outputs and filters named by schema 2 --------------------------
    # (see active_learning/config_v2.py and example/active_learning/al.yaml)
    "seed_scan_cap": 0,                 # max records read per shard for round 0 (0 = auto)
    # Compounds whose docking score is >= 0 did not fit the site: the number is a
    # Glide artefact, so training on it wastes capacity. They stay in the "already
    # docked" ledger and are never re-picked.
    "keep_positive_score": True,
    # What each round leaves behind, next to its scores. {number} = the round index.
    "extract_receptor_pdb": False,
    "receptor_pdb": "receptor_round{number}.pdb",
    "extract_ligand_pose": False,
    "ligand_pose": "poses_round{number}.sdf",
    "docking_csv": "docking_round{number}.csv",
    "rescore_poses": "rescore_poses_round{number}.sdf",
    "rescore_csv": "rescore_round{number}.csv",
    "rescore_modules": [],              # `module load` these before the rescore
    "oracle_keep_percent": 0,           # engine-side keep (VSW SP); 0 = the wrapper's own
    # The training set need not be every compound ever docked: cap how many rows
    # each round contributes, optionally spread across chemotypes.
    "train_sample_size": 0,             # 0 = train on everything docked so far
    "train_sample_method": "random",    # random | diverse
    "train_sample_max_per_cluster": 0,  # only for diverse (0 = off)
    # Per-round library slice (the ml stage's predict_size_per_round / fetch method)
    "predict_size_per_round": 0,        # 0 = score the whole library each round
    "fetch_method_from_db": "random",   # random | parts (disjoint slices)
    # Final screen: the prediction array and where the hits land
    "final_n_tasks": 0,                 # SLURM array tasks for the final prediction
    "final_n_subset": 0,                # shards to split into (0 = one per task)
    "final_output": "final_hits.csv",
    # The end of the run is two separate decisions on MEASURED numbers.
    # A gate: a pose the CNN is unsure about is not a hit, whatever its affinity
    # says ({metric: ">= 0.5"}, or a bare number meaning a minimum).
    "final_require": {},
    # …and an order for whatever survives it ("" = the primary metric). This is
    # where a composite like cnn_vs belongs: it ranks, it does not filter.
    "final_rank_by": "",
    # --- Optional DiffDock-L pose GATE (between batch selection and the oracle) ---
    # Compounds with a LOW DiffDock confidence are not sent to the expensive oracle (they are
    # "not evaluated", NOT confirmed non-binders). A random `gate_audit_fraction` of them is sent
    # anyway so the gate's recall can be measured; the DiffDock confidence is stored for all.
    "gate": "",                         # "" = off | diffdock
    "gate_receptor": "",                # receptor PDB DiffDock docks into
    "gate_command": ("chemflow alchemfold dock-batch --ligands {batch} --receptor {receptor} "
                     "--out {out} --workdir {workdir} --samples {samples} --steps {steps}"),
    "gate_modules": [],                 # `module load` these before the gate command
    "gate_samples": 10,                 # DiffDock poses per compound
    "gate_steps": 20,                   # DiffDock denoising (reverse-diffusion) steps
    "gate_pass_fraction": 0.3,          # keep the top fraction of each batch by confidence ...
    "gate_threshold": None,             # ... or an absolute confidence cutoff (overrides the fraction)
    "gate_audit_fraction": 0.03,        # random share of the REJECTED sent to the oracle anyway
    "gate_seed": True,                  # also gate the round-0 seed batch
}
