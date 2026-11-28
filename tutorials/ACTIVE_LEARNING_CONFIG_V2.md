# Active-learning config, schema 2 — design note

This is the design for the stage-structured `al.yaml`, written against the
reference file in `example/active_learning/al.yaml`. The schema, the translator
and the desktop are implemented; see "What is built" at the end for the parts
that are still renames over old machinery versus genuinely new behaviour.

## Why change the file at all

The current config is one flat namespace of about forty keys. It works, but it
hides the pipeline: `seed_size`, `batch_size`, `predict_filter`, `final_top_n`
and `oracle_command` all sit at the same level, and nothing in the file says
which of them belong to round 0, which to every round, and which run once at
the end. Your draft fixes exactly that, so the structure is the proposal:

    stages.seed_generation        round 0 only
    stages.stage_loop.docking     every round — the oracle and what it leaves
    stages.stage_loop.ml          every round — surrogate, acquisition, prediction
    stages.final_screening        once, after the last round

I would write it as a nested `stages:` mapping rather than literal dotted keys
(`stages.stage_loop.docking:`), because YAML tools and the desktop can walk a
mapping; the loader will accept dotted keys too and expand them, so a file
written the way you drafted it still parses.

## What the loop would read, stage by stage

**seed_generation** keeps `fetch_seed_size`, `strategy` and `random_seed` from
your draft and adds `scan_cap`, because a 100,000-compound *diverse* draw is
MaxMin over a pool of roughly two million — hours of RDKit, and the reason the
earlier 1M seed appeared to hang. `seed_include` gains the explicit contract
you wrote in the comment: CSV with `ligand_id` and `smiles`, plus the score
columns when `seed_include_need_dock: false`, and those compounds skip the
oracle and go straight into the labels.

**stage_loop.docking** is where `dock_top_n` lives, and with your clarification
it means: from the predicted library, take the best 2N by predicted
`docking_score`, then the best N of those by predicted `CNNaffinity`, and dock
those N. That is the funnel the loop already has, so `dock_top_n: 20,000` plus
`rank_by: [docking_score, CNNaffinity]` replaces today's `batch_size` and
`predict_filter` entirely — one number instead of a rule the user has to
assemble, which also removes the "auto batch with no funnel" error for good.

Engine-specific knobs move into a block named after the engine (`vsw:` here),
so `ligprep_jobs`, `docking_jobs` and `constraint` cannot be set for an engine
that has no such thing, and `generate` writes only the chosen block — the same
convention the docking and screening configs already follow. `constraints:
auto` means every constraint the grid's `.cons` defines; a list picks specific
ones; `require` is the `NREQUIRED_CONS` value.

The output keys are new and they are the part I like most, because they turn
round folders into something you can open: `extract_receptor_pdb` splits the
receptor out of the pose-viewer file once per round, `extract_ligand_pose`
writes a single SDF carrying `ligand_id`, `smiles`, `docking_score` and
`glide_score` as properties (Glide reports those as two different numbers —
`r_i_docking_score` includes the Epik state penalty, `r_i_glide_gscore` does
not), and `docking_csv` is the flat table the surrogate trains on. `{number}`
in any of those names becomes the round index.

`keep_positive_score: false` drops compounds with a score at or above zero
before training. Worth saying out loud: those compounds did not fit the site,
so the number is an artefact, and teaching the surrogate to predict it wastes
capacity. The ids stay in the "already docked" ledger so they are never
re-picked.

`rescore.ratio` is new too: rescore only the best share of the docked poses,
ranked by docking score. At 100% it is today's behaviour.

**stage_loop.ml** keeps your names. `training_metrics` are the multitask
targets, `primary_metric` names the one acquisition ranks on,
`predict_size_per_round` and `fetch_method_from_db` control how much of the
library each round scores, and `fetch_seed_per_round` keeps consecutive rounds
from drawing the same slice.

One thing I need you to confirm: `sample_size_per_round: 10,000` with
`sample_method: diverse` and `maximum_samples_from_each_cluster: 5`. I have
read it as *the training set grows by a diverse 10,000 compounds per round,
drawn from everything docked so far* — a cap on the training set rather than on
docking, which is consistent with your comment ("increase samples for
training") and with `dock_top_n: 20,000` being the docking budget. If you meant
instead that those 10,000 are the compounds to dock, then `dock_top_n` and
`sample_size_per_round` are two names for the same thing and one should go.

**final_screening** becomes three explicit sub-stages where today there is one
`final_select` flag: predict over the whole library as a SLURM array
(`n_tasks`, `n_subset`, `keep_top_n`), dock the survivors with SP and keep
`keep_top_ratio` of them, then rescore and keep `keep_top_ratio` of those. The
result is one `final_hits.csv` with every metric, best first.

## What has to be built

Nine things are genuinely new: lenient number parsing (`"100,000"`, `"10%"`),
`{number}` filename templating, the nested loader with dotted-key support,
`keep_positive_score`, receptor-PDB extraction, pose-SDF extraction with
properties, `rescore.ratio`, the training-set subsampling
(`sample_size_per_round` + cluster cap), and the three-part
`final_screening`. Everything else is a rename over machinery that exists.

The loader is the piece that keeps the diff small: it normalises schema 2 into
the flat keys the stages already consume, so `workflow.run_loop` and the stage
modules barely change. A file without a `stages:` key is treated as schema 1
and read exactly as today, which means your Biowulf run does not break while
you migrate — unless you would rather have a hard cutover with a clear error,
which is less code to carry.

## What is built

`active_learning/config_v2.py` is the translator, both directions, and
`load_config` calls it whenever a file has a `stages:` key (nested or dotted),
so schema 1 and schema 2 both run. The desktop writes schema 2 from the same
flat dict it always built, and a test asserts every one of its 57 keys survives
`to_v2` → `from_v2` unchanged — a key the translator has never heard of is kept
at the top level rather than silently dropped.

Of the nine new behaviours, lenient numbers, `{number}` templating, the loader,
`keep_positive_score`, pose/receptor extraction and the training-set subsample
are implemented and tested. `rescore.ratio` maps onto the oracle funnel that
already existed (`oracle_pass_to_next`). `final_screening` is wired as far as
the existing final stage goes — predict, shortlist, dock, rescore, with
`n_tasks`/`n_subset` recorded for the prediction array; its two `keep_top_ratio`
cuts become the final funnel.

`keep_percent` below 100 is refused rather than honoured: a surrogate trained
only on the compounds that survived an engine-side cut has learned a censored
view of the library.

One deliberate simplification in the training subsample: `diverse` buckets by
Bemis-Murcko scaffold and takes round-robin, which is O(N). MaxMin or Butina
over 10^5 labels would cost more than the training run it feeds.

## Open questions

Besides `sample_size_per_round` above: should the desktop grow to match this
structure (one panel per stage, which is roughly what the node strip already
is), and should `rank_by` allow more than two steps? The funnel underneath
supports any number, so `[docking_score, CNNaffinity, CNNscore]` would work if
that is ever useful.
