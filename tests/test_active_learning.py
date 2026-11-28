"""Tests for the active-learning acquisition logic (pure, no torch/Glide needed)."""

from chemflow.active_learning.workflows.acquisition import (
    Candidate,
    enrichment_factor,
    select_batch,
    top_hits,
)


def _cands():
    # pred: lower = better (Glide). c5 is best, c1 worst.
    return [
        Candidate("c1", pred=-6.0, sigma=0.1),
        Candidate("c2", pred=-7.0, sigma=0.2),
        Candidate("c3", pred=-8.0, sigma=2.0),   # good + very uncertain
        Candidate("c4", pred=-9.0, sigma=0.1),
        Candidate("c5", pred=-10.0, sigma=0.1),  # best mean
    ]


def test_greedy_picks_best_mean():
    picks = select_batch(_cands(), k=2, strategy="greedy", lower_is_better=True)
    assert picks == ["c5", "c4"]


def test_ucb_rewards_uncertainty():
    # With a large kappa, the uncertain c3 should beat the confident c4.
    picks = select_batch(_cands(), k=2, strategy="ucb", kappa=5.0, lower_is_better=True)
    assert "c3" in picks and "c5" in picks


def test_exclude_already_scored():
    picks = select_batch(_cands(), k=3, strategy="greedy", lower_is_better=True,
                         exclude={"c5", "c4"})
    assert "c5" not in picks and "c4" not in picks
    assert picks[0] == "c3"


def test_max_per_cluster_diversifies():
    cands = [
        Candidate("a1", -10.0, cluster=1),
        Candidate("a2", -9.9, cluster=1),
        Candidate("a3", -9.8, cluster=1),
        Candidate("b1", -8.0, cluster=2),
    ]
    picks = select_batch(cands, k=2, strategy="greedy", lower_is_better=True,
                         max_per_cluster=1)
    assert picks == ["a1", "b1"]  # only one from cluster 1


def test_higher_is_better_direction():
    cands = [Candidate("x", 5.0), Candidate("y", 9.0), Candidate("z", 1.0)]
    picks = select_batch(cands, k=1, strategy="greedy", lower_is_better=False)
    assert picks == ["y"]


def test_top_hits_lower_is_better():
    scored = {"a": -6.0, "b": -9.0, "c": -7.5}
    assert top_hits(scored, n=2) == [("b", -9.0), ("c", -7.5)]


def test_enrichment_factor():
    order = [f"c{i}" for i in range(100)]
    actives = {"c0", "c1", "c2", "c3", "c4"}  # all in the top 10%
    ef = enrichment_factor(order, actives, fraction=0.1)
    assert ef == 10.0  # perfect enrichment: 5 of 5 actives in top 10%


# --- Oracle contract: one docking engine + the optional GNINA rescore ---------
#
# The engine registry is the single source of truth for what a run trains on. These
# tests pin the three things that silently ruin a screen if they drift: which target
# columns appear, which way each one points, and which combinations are refused.

import csv

import pytest
import yaml

from chemflow.active_learning.workflow import load_config
from chemflow.active_learning.workflows.oracles import _ENGINES, _parse_oracles, metric_directions


def _conf(tmp_path, **over):
    data = {"workdir": ".", "job_name": "j", "library": "custom",
            "library_shards": "x/*.smi", "receptor": "r.pdb", "train_config": "c.toml"}
    data.update(over)
    path = tmp_path / "al.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_config(path)


def _targets(specs):
    return list(dict.fromkeys(m for o in specs for m in o["metrics"]))


def _directions(specs):
    out = {}
    for o in specs:
        lower_by = o.get("lower_by") or {}
        out.update({m: lower_by.get(m, o["lower_is_better"]) for m in o["metrics"]})
    return out


def test_rescore_makes_the_run_multitask(tmp_path):
    specs = _parse_oracles(_conf(tmp_path, docking_engine="vsw", rescore="gnina"))
    assert [o["name"] for o in specs] == ["vsw", "gnina_rescore"]
    # cnn_vs (CNNscore x CNNaffinity) is GNINA's virtual-screening composite; the
    # loop derives it, so it trains like any other target and can be ranked on.
    assert _targets(specs) == ["docking_score", "cnn_affinity", "cnn_score", "cnn_vs"]
    assert _directions(specs)["cnn_vs"] is False        # higher = better


def test_cnn_vs_is_derived_from_the_two_cnn_columns():
    """gnina writes CNN_VS onto the pose, so the loop prefers what it reported
    and only computes the product when the column is missing (a CSV, or your own
    assembled table)."""
    from chemflow.active_learning.workflows.utils import derive_metrics

    rows = {
        "A": {"cnn_score": 0.9, "cnn_affinity": 6.0},     # both -> derived
        "B": {"cnn_score": 0.2},                          # incomplete -> skipped
        "C": {"cnn_score": 0.5, "cnn_affinity": 7.0, "cnn_vs": 99.0},  # measured wins
        "D": {"docking_score": -9.0},
    }
    assert derive_metrics(rows) == 1
    assert rows["A"]["cnn_vs"] == pytest.approx(5.4)
    assert "cnn_vs" not in rows["B"] and "cnn_vs" not in rows["D"]
    assert rows["C"]["cnn_vs"] == 99.0
    assert derive_metrics(rows) == 0                      # idempotent


def test_the_final_output_gates_on_one_metric_and_ranks_by_another(tmp_path):
    """CNNscore says whether to believe the pose; CNN_VS orders what is left.

    A gate is not a ranking: a large product can come from a pose score of 0.1
    and a big affinity, which is exactly the compound you do not want at the
    top of the list.
    """
    from chemflow.active_learning.workflow import run_loop

    dock = tmp_path / "dock.sh"
    # four compounds through the gnina oracle: two confident poses, two the CNN
    # does not believe — and the unbelievable ones have the BIGGER affinity, so
    # ranking alone would put them on top.
    dock.write_text(
        'echo "id,cnn_score,cnn_affinity" > "$2"\n'
        'awk \'{s=(NR%2 ? 0.9 : 0.1); a=(NR<=2 ? 5.0 : 8.0); '
        'print $2","s","a}\' "$1" >> "$2"\n', encoding="utf-8")
    cfg = _al_job(
        tmp_path, rounds=1, seed_size=4, rescore="none",
        docking_engine="gnina", receptor="receptor.pdb",
        oracle_command=f"bash {dock} {{batch}} {{out}}",
        final_require={"CNNscore": ">= 0.5"}, final_rank_by="CNN_VS")
    assert run_loop(cfg) == 0

    rows = list(csv.DictReader((tmp_path / "run" / "top_hits.csv").open()))
    assert rows, "the gate kept nothing"
    # only confident poses survive …
    labels = {r["id"]: r for r in csv.DictReader(
        (tmp_path / "run" / "labels.csv").open())}
    for row in rows:
        assert float(labels[row["id"]]["cnn_score"]) >= 0.5
    # … and they are ordered by cnn_vs, best (highest) first
    values = [float(r["cnn_vs"]) for r in rows]
    assert values == sorted(values, reverse=True)


def test_no_rescore_is_single_task(tmp_path):
    specs = _parse_oracles(_conf(tmp_path, docking_engine="vsw", rescore="none"))
    assert _targets(specs) == ["docking_score"]


def test_rescoring_gnina_with_gnina_is_skipped(tmp_path):
    # It would re-derive the very columns the docking step already wrote.
    specs = _parse_oracles(_conf(tmp_path, docking_engine="gnina", rescore="gnina"))
    assert [o["name"] for o in specs] == ["gnina"]


def test_rescore_without_poses_is_refused(tmp_path):
    # Vina's poses never reach ChemFlow, so asking for a rescore must fail loudly
    # rather than quietly produce a target column that stays empty.
    with pytest.raises(ValueError, match="does not expose any"):
        _parse_oracles(_conf(tmp_path, docking_engine="vina", rescore="gnina"))


def test_auxiliary_columns_keep_their_own_direction(tmp_path):
    # An engine's `lower` flag describes its PRIMARY metric only.
    assert metric_directions("gnina")["cnn_affinity"] is False      # predicted pK
    assert metric_directions("gnina")["gnina_affinity"] is True     # kcal/mol
    assert metric_directions("boltz2")["affinity_pred_value"] is True
    assert metric_directions("boltz2")["affinity_probability_binary"] is False

    specs = _parse_oracles(_conf(tmp_path, docking_engine="boltz2", rescore="none"))
    assert _directions(specs) == {"affinity_pred_value": True,
                                  "affinity_probability_binary": False}


def test_generated_config_runs_for_every_engine(tmp_path):
    from chemflow.cli.active_learn import _build_template

    for engine in _ENGINES:
        text = _build_template(engine, "gnina")
        path = tmp_path / f"{engine}.yaml"
        path.write_text(text, encoding="utf-8")
        # The file is stage-structured, so read it the way the loop does rather
        # than looking for flat keys that now live under stages:.
        conf = load_config(path)
        assert conf["docking_engine"] == engine
        # Generation already drops a rescore the engine cannot support, so every
        # generated file must load without raising.
        specs = _parse_oracles(conf)
        assert conf["primary_metric"] in _targets(specs)


def test_desktop_page_promises_what_the_loop_delivers(tmp_path):
    page = pytest.importorskip("chemflow.desktop.active_learning_page")

    for engine in _ENGINES:
        for checkbox in (True, False):
            on = checkbox and page.rescore_possible(engine)
            specs = _parse_oracles(_conf(tmp_path, docking_engine=engine,
                                         rescore="gnina" if on else "none"))
            assert page.targets_for(engine, checkbox) == _targets(specs)
            shown = {m: page.target_directions(engine)[m]
                     for m in page.targets_for(engine, checkbox)}
            assert shown == _directions(specs)


# --- Round 0 from your own compounds ----------------------------------------
#
# "I already docked these" has to mean the loop neither samples the library nor
# runs the oracle: it loads the scores, trains, and acquisition starts at round 1.

def _own_compounds(tmp_path, n=40, with_cnn=True, scored=None):
    """Write own.smi (the include file) + scores.csv, return both paths."""
    import csv as _csv

    recs = [(f"OWN{i:03d}", "c1ccccc1" + "C" * (i % 4)) for i in range(n)]
    smi = tmp_path / "own.smi"
    smi.write_text("".join(f"{s}\t{c}\n" for c, s in recs), encoding="utf-8")
    cols = ["id", "smiles", "docking_score"] + (["cnn_affinity", "cnn_score"] if with_cnn else [])
    scores = tmp_path / "scores.csv"
    with scores.open("w", newline="", encoding="utf-8") as fh:
        w = _csv.writer(fh)
        w.writerow(cols)
        for i, (cid, s) in enumerate(recs[:scored if scored is not None else n]):
            w.writerow([cid, s, -8.0 - i / 100] + ([6.0, 0.7] if with_cnn else []))
    return smi, scores


def _al_job(tmp_path, **over):
    """A runnable 1-round config whose oracle FAILS if it is ever called."""
    shards = tmp_path / "shards"
    shards.mkdir(exist_ok=True)      # a test may have put its own library there
    (shards / "s0.smi").write_text(
        "".join(f"CCO\tLIB{i:05d}\n" for i in range(500)), encoding="utf-8")
    pred = tmp_path / "mkpred.py"
    pred.write_text("import csv,sys\n"
                    "w=csv.writer(open(sys.argv[1],'w'))\n"
                    "w.writerow(['id','pred','sigma','smiles'])\n"
                    "[w.writerow(['LIB%05d' % i, -7 - i/100.0, 0.3, 'CCO']) for i in range(50)]\n",
                    encoding="utf-8")
    cfg = {"workdir": str(tmp_path), "job_name": "run", "library": "custom",
           "library_shards": "shards/*.smi", "rounds": 1, "seed_size": 100,
           "batch_size": 5, "docking_engine": "vsw", "receptor": "g.zip",
           "rescore": "none", "train_config": "", "train_command": "true",
           "oracle_command": "false",          # any docking attempt fails the test
           "predict_command": f"python3 {pred} {{out}}"}
    cfg.update(over)
    path = tmp_path / "al.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_round0_from_include_docks_nothing(tmp_path):
    from chemflow.active_learning.workflow import run_loop

    smi, scores = _own_compounds(tmp_path, n=40)
    cfg = _al_job(tmp_path, seed_include=str(smi), seed_from_include=True,
                  seed_include_docked=True, seed_include_scores=str(scores))
    assert run_loop(cfg) == 0            # oracle_command is `false`: never called

    rows = list(csv.DictReader((tmp_path / "run" / "labels.csv").open()))
    assert len(rows) == 40 and all(r["id"].startswith("OWN") for r in rows)
    # no batch was written, because nothing needed docking
    assert not (tmp_path / "run" / "round_00" / "batch.smi").exists()


def test_round0_from_include_docks_only_the_unscored(tmp_path):
    from chemflow.active_learning.workflow import run_loop

    smi, scores = _own_compounds(tmp_path, n=40, scored=25)   # 15 still need docking
    dock = tmp_path / "dock.sh"
    dock.write_text('echo "id,score" > "$2"\nawk \'{print $2",-9.5"}\' "$1" >> "$2"\n',
                    encoding="utf-8")
    cfg = _al_job(tmp_path, seed_include=str(smi), seed_from_include=True,
                  seed_include_docked=True, seed_include_scores=str(scores),
                  oracle_command=f"bash {dock} {{batch}} {{out}}")
    assert run_loop(cfg) == 0

    batch = (tmp_path / "run" / "round_00" / "batch.smi").read_text().splitlines()
    assert len(batch) == 15
    rows = list(csv.DictReader((tmp_path / "run" / "labels.csv").open()))
    assert len(rows) == 40
    # the 25 pre-scored keep their own value; the 15 fresh ones get the oracle's
    assert sum(1 for r in rows if r["docking_score"] == "-9.5") == 15


def test_seed_from_include_needs_a_file(tmp_path):
    from chemflow.active_learning.workflow import run_loop

    cfg = _al_job(tmp_path, seed_from_include=True)
    with pytest.raises(ValueError, match="seed_include is empty"):
        run_loop(cfg)


# --- Training policy + housekeeping -----------------------------------------

def test_render_train_config_fills_the_loop_owned_keys(tmp_path):
    from chemflow.active_learning.workflows.ml_train import _render_train_config

    template = tmp_path / "tmpl.toml"
    template.write_text(
        "[BaseConfig]\ntask = \"regression\"\nworkdir = \"OLD\"\n\n"
        "[DatasetConfig]\ndataset_path = \"OLD.csv\"\nsmiles_column = \"smiles\"\n\n"
        "[ChempropConfig]\ndepth = 4\n\n"
        "[TrainingConfig]\nnum_epochs = 77\nseed = 1\n", encoding="utf-8")
    out = _render_train_config(
        template, tmp_path / "round" / "conf.toml", labels=tmp_path / "labels.csv",
        targets=["docking_score", "cnn_score"], workdir=tmp_path / "model",
        seed=7, models=3, transfer=tmp_path / "best.pt", keep_head=True)
    text = out.read_text()

    assert f'dataset_path = "{tmp_path / "labels.csv"}"' in text
    assert 'target_column = ["docking_score", "cnn_score"]' in text
    assert "ensemble_size = 3" in text and "seed = 7" in text
    assert f'transfer_checkpoint = "{tmp_path / "best.pt"}"' in text
    assert "transfer_keep_head = true" in text
    assert "num_epochs = 77" in text and "depth = 4" in text   # template preserved

    # each key must land in ITS OWN section, not wherever it was appended
    section, seen = None, {}
    for line in text.splitlines():
        if line.startswith("["):
            section = line.strip()
        elif "=" in line and not line.startswith("#"):
            seen[line.split("=")[0].strip()] = section
    assert seen["target_column"] == "[DatasetConfig]"
    assert seen["ensemble_size"] == "[TrainingConfig]"
    assert seen["transfer_checkpoint"] == "[ChempropConfig]"


def test_train_targets_must_exist(tmp_path):
    from chemflow.active_learning.workflow import run_loop

    cfg = _al_job(tmp_path, train_targets=["cnn_affinity"])   # rescore is off here
    with pytest.raises(ValueError, match="not produced by this configuration"):
        run_loop(cfg)


def test_warm_start_chains_to_the_previous_round(tmp_path):
    from chemflow.active_learning.workflows.ml_train import _warm_start_checkpoint

    assert _warm_start_checkpoint(tmp_path, 0) is None
    ckpt = tmp_path / "round_00" / "model" / "model_0" / "best.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_text("w", encoding="utf-8")
    assert _warm_start_checkpoint(tmp_path, 1) == ckpt
    assert _warm_start_checkpoint(tmp_path, 5) == ckpt     # falls back to the newest


def test_cleanup_frees_preds_but_keeps_what_resume_needs(tmp_path):
    from chemflow.active_learning.workflows.utils import _cleanup_round

    for rnd in range(3):
        rdir = tmp_path / f"round_{rnd:02d}"
        (rdir / "oracle_vsw" / "poses").mkdir(parents=True)
        (rdir / "oracle_vsw" / "poses" / "p.sdf").write_text("x" * 1000, encoding="utf-8")
        (rdir / "preds.csv").write_text("id,pred\n" + "a,1\n" * 1000, encoding="utf-8")
        (rdir / "batch.smi").write_text("CCO\tA\n", encoding="utf-8")
        (rdir / "oracle_scores.csv").write_text("id,score\nA,-9\n", encoding="utf-8")

    _cleanup_round(tmp_path, 2, "all", keep_rounds=1)

    assert not (tmp_path / "round_00" / "preds.csv").exists()
    assert not (tmp_path / "round_01" / "preds.csv").exists()
    assert (tmp_path / "round_02" / "preds.csv").exists()      # the current one stays
    assert not (tmp_path / "round_02" / "oracle_vsw").exists()
    # a cleaned round must announce itself, or a resumed job retrains it
    assert (tmp_path / "round_00" / "preds.cleaned").is_file()
    for rnd in range(3):                                        # never touched
        assert (tmp_path / f"round_{rnd:02d}" / "batch.smi").exists()
        assert (tmp_path / f"round_{rnd:02d}" / "oracle_scores.csv").exists()


def test_cleaned_round_is_not_retrained_on_resume(tmp_path):
    from chemflow.active_learning.workflow import run_loop

    marker = tmp_path / "trained.log"
    dock = tmp_path / "dock.sh"
    dock.write_text('echo "id,score" > "$2"\nawk \'{print $2",-9.5"}\' "$1" >> "$2"\n',
                    encoding="utf-8")
    train = tmp_path / "train.sh"
    train.write_text(f'echo x >> "{marker}"\n', encoding="utf-8")
    cfg = _al_job(tmp_path, rounds=2, seed_size=5, batch_size=5, seed_method="random",
                  cleanup="preds", train_render=False,
                  train_command=f"bash {train}",
                  oracle_command=f"bash {dock} {{batch}} {{out}}")
    # first pass: 2 rounds -> 2 trainings, round_00 preds cleaned
    run_loop(cfg)
    first = marker.read_text().count("x")
    assert first == 2
    assert (tmp_path / "run" / "round_00" / "preds.cleaned").is_file()
    # second pass: everything is done, nothing may be retrained
    run_loop(cfg)
    assert marker.read_text().count("x") == first


# --- One file that is both the compound list and the score table -------------

def test_score_columns_detects_what_a_file_already_has(tmp_path):
    from chemflow.active_learning.workflows.utils import score_columns

    metrics = ["docking_score", "cnn_affinity", "cnn_score"]
    both = tmp_path / "own.csv"
    both.write_text("id,smiles,docking_score,cnn_affinity\nA,CCO,-9,6.1\n", encoding="utf-8")
    assert score_columns(both, metrics) == ["docking_score", "cnn_affinity"]

    tsv = tmp_path / "own.tsv"
    tsv.write_text("id\tsmiles\tcnn_score\nA\tCCO\t0.8\n", encoding="utf-8")
    assert score_columns(tsv, metrics) == ["cnn_score"]

    generic = tmp_path / "plain.csv"           # the old 'id,score' shape
    generic.write_text("id,smiles,score\nA,CCO,-9\n", encoding="utf-8")
    assert score_columns(generic, metrics) == ["docking_score"]

    plain = tmp_path / "list.csv"
    plain.write_text("id,smiles\nA,CCO\n", encoding="utf-8")
    assert score_columns(plain, metrics) == []
    assert score_columns(tmp_path / "own.smi", metrics) == []       # not tabular
    assert score_columns(tmp_path / "missing.csv", metrics) == []   # never raises


def test_one_csv_serves_as_compounds_and_scores(tmp_path):
    from chemflow.active_learning.workflow import run_loop

    own = tmp_path / "own.csv"
    with own.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "smiles", "docking_score"])
        for i in range(12):
            w.writerow([f"OWN{i:03d}", "c1ccccc1", -8 - i / 10])
    # seed_include_scores deliberately NOT set
    cfg = _al_job(tmp_path, seed_include=str(own), seed_from_include=True,
                  seed_include_docked=True)
    assert run_loop(cfg) == 0                  # oracle_command is `false`

    rows = list(csv.DictReader((tmp_path / "run" / "labels.csv").open()))
    assert len(rows) == 12 and all(r["docking_score"] for r in rows)


def test_docked_without_any_scores_still_errors(tmp_path):
    from chemflow.active_learning.workflow import run_loop

    own = tmp_path / "own.smi"
    own.write_text("CCO\tA\n", encoding="utf-8")
    cfg = _al_job(tmp_path, seed_include=str(own), seed_include_docked=True)
    with pytest.raises(ValueError, match="no scores to read"):
        run_loop(cfg)


# --- Hyperparameters and batch selection, as the desktop sets them ----------

def test_train_overrides_reach_the_toml(tmp_path):
    from chemflow.active_learning.workflows.ml_train import _render_train_config

    out = _render_train_config(
        None, tmp_path / "c.toml", labels=tmp_path / "l.csv", targets=["docking_score"],
        workdir=tmp_path / "m", seed=0, models=1, transfer=None, keep_head=True,
        overrides={"TrainingConfig.num_epochs": 60,
                   "ChempropConfig.dropout": 0.15,
                   "ChempropConfig.message_hidden_dim": 256,
                   "ChempropConfig.molecule_featurizers": ["v1_rdkit_2d_normalized"],
                   "TrainingConfig.accelerator": "cpu"})
    text = out.read_text()
    assert "num_epochs = 60" in text and "dropout = 0.15" in text
    assert "message_hidden_dim = 256" in text
    assert 'molecule_featurizers = ["v1_rdkit_2d_normalized"]' in text
    assert 'accelerator = "cpu"' in text          # strings get quoted


def test_train_override_key_must_name_a_section(tmp_path):
    from chemflow.active_learning.workflows.ml_train import _render_train_config

    with pytest.raises(ValueError, match="Section.key"):
        _render_train_config(None, tmp_path / "c.toml", labels=tmp_path / "l.csv",
                             targets=["x"], workdir=tmp_path, seed=0, models=1,
                             transfer=None, keep_head=True,
                             overrides={"num_epochs": 10})


def test_preds_cluster_column_caps_the_batch(tmp_path):
    from chemflow.active_learning.workflows.acquisition import select_batch
    from chemflow.active_learning.workflows.ml_predict import _read_preds

    preds = tmp_path / "preds.csv"
    preds.write_text("id,pred,sigma,cluster\n"
                     + "".join(f"C{i},{-7 - i / 10},0.4,{i % 3}\n" for i in range(30)),
                     encoding="utf-8")
    cands, _, _ = _read_preds(preds)
    assert {c.cluster for c in cands} == {0, 1, 2}

    picks = select_batch(cands, k=30, strategy="greedy", lower_is_better=True,
                         max_per_cluster=2)
    per = {}
    for c in cands:
        if c.cid in picks:
            per[c.cluster] = per.get(c.cluster, 0) + 1
    assert per == {0: 2, 1: 2, 2: 2}      # 3 clusters, 2 each — not 30 compounds


def test_preds_without_cluster_column_still_load(tmp_path):
    from chemflow.active_learning.workflows.ml_predict import _read_preds

    preds = tmp_path / "preds.csv"
    preds.write_text("id,pred,sigma\nA,-9,0.3\nB,-8,0.2\n", encoding="utf-8")
    cands, _, _ = _read_preds(preds)
    assert [c.cluster for c in cands] == [None, None]


# --- Sharded library prediction (the predict_shards.sh asset) ---------------
#
# split -> predict (+ uncertainty in one pass) -> merge -> sort. Driven here by a
# stub `chemprop` so the shape of the contract is tested without a GPU.

import os
import shutil
import subprocess
from pathlib import Path

_STUB_CHEMPROP = '''#!/usr/bin/env python3
"""Stand-in for `chemprop predict`: one prediction row per input row, in order."""
import csv, sys
a = sys.argv
rows = list(csv.DictReader(open(a[a.index("--test-path") + 1])))
out = a[a.index("--preds-path") + 1]
ensemble = "--uncertainty-method" in a
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["smiles", "docking_score", "cnn_affinity"]
               + (["docking_score_unc"] if ensemble else []))
    for i, r in enumerate(rows):
        w.writerow([r["smiles"], -7 - i / 100.0, 6 + i / 200.0]
                   + ([0.3 + i / 500.0] if ensemble else []))
'''


def _predict_env(tmp_path, n_models=2):
    """A stub chemprop on PATH, n_models checkpoints, and a 2-shard library."""
    binr = tmp_path / "bin"
    binr.mkdir()
    stub = binr / "chemprop"
    stub.write_text(_STUB_CHEMPROP, encoding="utf-8")
    stub.chmod(0o755)
    model = tmp_path / "model"
    for i in range(n_models):
        (model / f"model_{i}").mkdir(parents=True)
        (model / f"model_{i}" / "best.pt").write_text("w", encoding="utf-8")
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "a.cxsmiles").write_text(
        "smiles\tid\n" + "".join(f"CCO |&1:2| \tZ{i:05d}\t350\n" for i in range(500)),
        encoding="utf-8")
    (lib / "b.cxsmiles").write_text(
        "".join(f"c1ccccc1\tY{i:05d}\t300\n" for i in range(300)), encoding="utf-8")
    env = dict(os.environ, PATH=f"{binr}:{os.environ['PATH']}", PREDICT_LOCAL="1")
    return model, lib, env


def _run_predict(tmp_path, env, model, lib, out, *args):
    script = (Path(__file__).resolve().parents[1] / "src" / "chemflow" /
              "active_learning" / "assets" / "predict_shards.sh")
    proc = subprocess.run(["bash", str(script), str(model), str(lib / "*.cxsmiles"),
                           str(out), *[str(a) for a in args]],
                          capture_output=True, text=True, env=env, cwd=tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


def test_predict_shards_splits_merges_and_sorts(tmp_path):
    if not shutil.which("bash"):
        pytest.skip("needs bash")
    model, lib, env = _predict_env(tmp_path)
    out = tmp_path / "preds.csv"
    log = _run_predict(tmp_path, env, model, lib, out, "docking_score", 300, "asc", 0)

    assert "3 task(s)" in log or "task(s)" in log          # 800 compounds / 300
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 800
    # a multitask model's OTHER targets ride along for predict_filter to funnel on
    assert set(rows[0]) == {"id", "pred", "sigma", "smiles", "cnn_affinity"}
    # ids survive, and the CXSMILES '|...|' block is stripped from the SMILES
    assert {r["id"][0] for r in rows} == {"Z", "Y"}
    assert all(r["smiles"] in ("CCO", "c1ccccc1") for r in rows)
    # two checkpoints -> an ensemble call -> a real sigma column
    assert all(float(r["sigma"]) > 0 for r in rows)
    # asc = best (most negative) docking score first
    preds = [float(r["pred"]) for r in rows]
    assert preds == sorted(preds)


def test_predict_shards_desc_and_top(tmp_path):
    if not shutil.which("bash"):
        pytest.skip("needs bash")
    model, lib, env = _predict_env(tmp_path)
    out = tmp_path / "preds.csv"
    # cnn_affinity: higher is better, and keep only the best 25
    _run_predict(tmp_path, env, model, lib, out, "cnn_affinity", 300, "desc", 25)

    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 25
    preds = [float(r["pred"]) for r in rows]
    assert preds == sorted(preds, reverse=True)


def test_predict_shards_resumes_finished_shards(tmp_path):
    if not shutil.which("bash"):
        pytest.skip("needs bash")
    model, lib, env = _predict_env(tmp_path)
    out = tmp_path / "preds.csv"
    env = dict(env, PREDICT_KEEP="1")          # keep the per-shard files
    _run_predict(tmp_path, env, model, lib, out, "docking_score", 300, "asc", 0)
    log = _run_predict(tmp_path, env, model, lib, out, "docking_score", 300, "asc", 0)
    assert "reuse" in log                      # second pass skipped the finished shards
    assert len(list(csv.DictReader(out.open()))) == 800


def test_scaffold_writes_the_predict_script(tmp_path):
    from chemflow.active_learning.scaffold import write_assets

    written = write_assets(tmp_path, which="predict")
    # the sharded predictor, plus the per-stage submitter it may be wrapped in
    assert [p.name for p in written] == ["predict_shards.sh", "stage_job.sh"]
    assert all(os.access(p, os.X_OK) for p in written)


# --- Final selection: shortlist the best predictions and dock them ----------

def _final_job(tmp_path, **over):
    """A 1-round job whose predict step writes a ranked library prediction."""
    shards = tmp_path / "shards"
    shards.mkdir(exist_ok=True)      # a test may have put its own library there
    (shards / "s0.smi").write_text(
        "".join(f"CCO\tLIB{i:05d}\n" for i in range(200)), encoding="utf-8")
    pred = tmp_path / "mkpred.py"
    pred.write_text("import csv,sys\n"
                    "w=csv.writer(open(sys.argv[1],'w'))\n"
                    "w.writerow(['id','pred','sigma','smiles'])\n"
                    "[w.writerow(['LIB%05d' % i, -7 - i/100.0, 0.3, 'CCO'])"
                    " for i in range(200)]\n", encoding="utf-8")
    dock = tmp_path / "dock.sh"
    dock.write_text('echo "id,score" > "$2"\nawk \'{print $2",-9.5"}\' "$1" >> "$2"\n',
                    encoding="utf-8")
    cfg = {"workdir": str(tmp_path), "job_name": "run", "library": "custom",
           "library_shards": "shards/*.smi", "rounds": 1, "seed_size": 10,
           "batch_size": 5, "seed_method": "random", "docking_engine": "vsw",
           "receptor": "g.zip", "rescore": "none", "train_config": "",
           "train_command": "true", "top_n": 5,
           "oracle_command": f"bash {dock} {{batch}} {{out}}",
           "predict_command": f"python3 {pred} {{out}}",
           "final_select": True, "final_top_n": 20}
    cfg.update(over)
    path = tmp_path / "al.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_final_selection_docks_the_shortlist(tmp_path):
    from chemflow.active_learning.workflow import run_loop

    assert run_loop(_final_job(tmp_path)) == 0
    final = tmp_path / "run" / "final"
    batch = [ln.split("\t")[1] for ln in
             (final / "batch.smi").read_text().splitlines()]
    assert len(batch) == 20
    # the shortlist is the BEST predicted compounds (pred = -7 - i/100, so high i)
    assert "LIB00199" in batch
    # and nothing already docked in the loop is in it
    seeded = {ln.split("\t")[1] for ln in
              (tmp_path / "run" / "round_00" / "batch.smi").read_text().splitlines()}
    assert not (set(batch) & seeded)
    # its scores joined the labels, so top_hits ranks measured compounds
    rows = list(csv.DictReader((tmp_path / "run" / "labels.csv").open()))
    assert len(rows) == 30                      # 10 seed + 20 final
    assert (final / "oracle_scores.csv").is_file()


def test_final_selection_can_stop_before_docking(tmp_path):
    from chemflow.active_learning.workflow import run_loop

    assert run_loop(_final_job(tmp_path, final_dock=False)) == 0
    final = tmp_path / "run" / "final"
    assert (final / "batch.smi").is_file()
    assert not (final / "oracle_scores.csv").exists()
    rows = list(csv.DictReader((tmp_path / "run" / "labels.csv").open()))
    assert len(rows) == 10                      # only the seed was docked


def test_final_selection_is_opt_in(tmp_path):
    from chemflow.active_learning.workflow import run_loop

    assert run_loop(_final_job(tmp_path, final_select=False)) == 0
    assert not (tmp_path / "run" / "final").exists()


# --- Prediction funnel: narrow by one predicted metric, then another --------

def test_predict_filter_chains_metrics_in_order(tmp_path):
    from chemflow.active_learning.workflows.fetch_batch import _apply_predict_filter, _parse_filter
    from chemflow.active_learning.workflows.ml_predict import _read_preds

    preds = tmp_path / "preds.csv"
    rows = ["id,pred,sigma,smiles,cnn_score"]
    for i in range(100):
        # docking improves with i; cnn_score is the reverse, so the two stages
        # genuinely disagree and the ORDER of the funnel decides the survivors
        rows.append(f"C{i:03d},{-6 - i / 50},0.2,CCO,{(99 - i) / 100}")
    preds.write_text("\n".join(rows) + "\n", encoding="utf-8")

    cands, smiles, extra = _read_preds(preds)
    assert len(cands) == 100 and extra["C000"]["cnn_score"] == 0.99

    stages = _parse_filter([{"metric": "docking_score", "keep": "20%"},
                            {"metric": "cnn_score", "keep": "50%"}],
                           ["docking_score", "cnn_score"])
    directions = {"docking_score": True, "cnn_score": False}
    kept = _apply_predict_filter(cands, extra, stages, directions, "docking_score")

    # 20% by docking = the 20 most negative = C080..C099; then the best half of
    # those by cnn_score = the ten with the LOWEST index among them
    assert len(kept) == 10
    assert {c.cid for c in kept} == {f"C{i:03d}" for i in range(80, 90)}


def test_predict_filter_accepts_shorthand_and_counts(tmp_path):
    from chemflow.active_learning.workflows.fetch_batch import _apply_predict_filter, _parse_filter

    assert _parse_filter(["docking_score:10%", "cnn_score:0.5"],
                         ["docking_score", "cnn_score"]) == [
        ("docking_score", "10%"), ("cnn_score", "0.5")]

    from chemflow.active_learning.workflows.acquisition import Candidate
    cands = [Candidate(f"C{i}", pred=-i) for i in range(50)]
    kept = _apply_predict_filter(cands, {}, [("docking_score", 7)],
                                 {"docking_score": True}, "docking_score")
    assert len(kept) == 7                      # an absolute count works too


def test_predict_filter_rejects_an_unpredicted_metric(tmp_path):
    from chemflow.active_learning.workflows.fetch_batch import _parse_filter

    with pytest.raises(ValueError, match="not predicted by this configuration"):
        _parse_filter([{"metric": "pIC50", "keep": "10%"}], ["docking_score"])


def test_predict_filter_drops_rows_missing_the_metric(tmp_path):
    from chemflow.active_learning.workflows.acquisition import Candidate
    from chemflow.active_learning.workflows.fetch_batch import _apply_predict_filter

    cands = [Candidate(f"C{i}", pred=-i) for i in range(10)]
    extra = {f"C{i}": {"cnn_score": i / 10} for i in range(5)}   # half have no CNN
    kept = _apply_predict_filter(cands, extra, [("cnn_score", "100%")],
                                 {"cnn_score": False}, "docking_score")
    assert {c.cid for c in kept} == {f"C{i}" for i in range(5)}


def test_final_filter_overrides_the_loop_funnel(tmp_path):
    from chemflow.active_learning.workflow import run_loop

    # The gnina engine reports cnn_affinity (primary, higher = better) AND cnn_score,
    # so the predictions can carry both without a rescore step.
    # a different name: _final_job writes its own mkpred.py at the same path
    pred = tmp_path / "mkpred_multitask.py"
    pred.write_text("import csv,sys\n"
                    "w=csv.writer(open(sys.argv[1],'w'))\n"
                    "w.writerow(['id','pred','sigma','smiles','cnn_score'])\n"
                    # pred rises with i; cnn_score falls with i, so the two stages
                    # pull in opposite directions and the second one must show
                    "[w.writerow(['LIB%05d' % i, i/100.0, 0.3, 'CCO', (199-i)/200])"
                    " for i in range(200)]\n", encoding="utf-8")
    cfg = _final_job(tmp_path, docking_engine="gnina", receptor="r.pdb",
                     oracle_options="--gnina-autobox-ligand x.sdf",
                     final_top_n=5, final_dock=False,
                     predict_command=f"python3 {pred} {{out}}",
                     predict_filter=[{"metric": "cnn_affinity", "keep": "50%"}],
                     final_filter=[{"metric": "cnn_affinity", "keep": "10%"},
                                   {"metric": "cnn_score", "keep": "50%"}])
    assert run_loop(cfg) == 0

    batch = [ln.split("\t")[1] for ln in
             (tmp_path / "run" / "final" / "batch.smi").read_text().splitlines()]
    assert len(batch) == 5
    # stage 1 keeps only the top ~10% by cnn_affinity (the high indices) ...
    assert all(b >= "LIB00150" for b in batch)
    # ... and stage 2, which runs the other way, means the very best cnn_affinity
    # compound does NOT survive — proof the second stage actually applied
    assert "LIB00199" not in batch


# --- Disjoint library parts across rounds -----------------------------------

def test_library_parts_are_disjoint_across_rounds(tmp_path):
    if not shutil.which("bash"):
        pytest.skip("needs bash")
    model, lib, env = _predict_env(tmp_path, n_models=1)
    seen = []
    for part in range(4):
        out = tmp_path / f"part_{part}.csv"
        _run_predict(tmp_path, env, model, lib, out, "docking_score", 300, "asc", 0,
                     f"{part}/4", 0)
        seen.append({r["id"] for r in csv.DictReader(out.open())})
    # every compound lands in exactly one part: disjoint, and together the library
    assert sum(len(s) for s in seen) == 800
    assert len(set.union(*seen)) == 800
    for i in range(4):
        for j in range(i + 1, 4):
            assert not (seen[i] & seen[j])


def test_random_sample_mode_overlaps_as_warned(tmp_path):
    if not shutil.which("bash"):
        pytest.skip("needs bash")
    model, lib, env = _predict_env(tmp_path, n_models=1)
    draws = []
    for seed in (1, 2):
        out = tmp_path / f"s{seed}.csv"
        _run_predict(tmp_path, env, model, lib, out, "docking_score", 300, "asc", 0,
                     200, seed)
        draws.append({r["id"] for r in csv.DictReader(out.open())})
    assert all(len(d) == 200 for d in draws)
    # Different seeds, but independent draws collide — the reason "i/k" exists.
    assert draws[0] != draws[1]
    assert draws[0] & draws[1]


def test_seed_draw_excludes_what_earlier_rounds_took(tmp_path):
    from chemflow.active_learning.workflows.seed import select_seed

    lib = tmp_path / "lib.smi"
    lib.write_text("".join(f"CCO\tZ{i:05d}\n" for i in range(2000)), encoding="utf-8")

    first = select_seed([str(lib)], 100, method="random", seed=0)
    ids = {cid for cid, _ in first}
    assert len(ids) == 100

    # a different seed alone can still repeat compounds; excluding cannot
    again = select_seed([str(lib)], 100, method="random", seed=1, exclude=ids)
    assert not ({cid for cid, _ in again} & ids)


def test_vsw_wrapper_sizes_glide_and_ligprep_separately(tmp_path):
    if not shutil.which("bash"):
        pytest.skip("needs bash")
    script = (Path(__file__).resolve().parents[1] / "src" / "chemflow" /
              "active_learning" / "glide" / "vsw_dock.sh")
    fake = tmp_path / "schrodinger"
    fake.mkdir()
    (fake / "vsw").write_text('#!/usr/bin/env bash\necho "VSW $*"\n', encoding="utf-8")
    (fake / "vsw").chmod(0o755)
    (tmp_path / "batch.smi").write_text("CCO\tZ1\n", encoding="utf-8")
    (tmp_path / "grid.zip").write_text("", encoding="utf-8")
    template = (Path(__file__).resolve().parents[1] / "src" / "chemflow" /
                "active_learning" / "glide" / "vsw_template.inp")

    def run(*args, cpus_alloc="16"):
        env = dict(os.environ, SCHRODINGER=str(fake), SLURM_JOB_ID="1",
                   SLURM_CPUS_PER_TASK=cpus_alloc, VSW_TEMPLATE=str(template))
        return subprocess.run(["bash", str(script), "batch.smi", "grid.zip", "out.csv",
                               *[str(a) for a in args]],
                              capture_output=True, text=True, env=env, cwd=tmp_path)

    out = run()                       # no arguments: follow the allocation
    assert "-host_glide localhost:16" in out.stdout
    assert "-host_ligprep localhost:16" in out.stdout

    out = run(32, 8)                  # explicit split
    assert "-host_glide localhost:32" in out.stdout
    assert "-host_ligprep localhost:8" in out.stdout
    # asking for more than the allocation holds is a warning, not a silent crawl
    assert "WARNING" in out.stderr and "32" in out.stderr

    out = run(12, 4)                  # inside the allocation: no warning
    assert "WARNING" not in out.stderr


# --- SDF libraries: converted once to the SMILES table everything else reads ---

def test_library_format_check_accepts_tables_and_sdf():
    from chemflow.active_learning.workflows.seed import check_library_format, is_sdf

    assert not is_sdf("a.smi") and is_sdf("lib.sdf") and is_sdf("lib.sdf.gz")
    check_library_format(["a.smi", "b.cxsmiles.bz2"])          # fine
    with pytest.raises(ValueError, match="cannot read"):
        check_library_format(["poses.maegz"])
    with pytest.raises(ValueError, match="cannot read"):
        check_library_format(["receptor.pdbqt"])


def test_sdf_library_is_converted_and_cached(tmp_path):
    Chem = pytest.importorskip("rdkit.Chem")
    from chemflow.active_learning.workflows.seed import (
        ensure_smiles_library, iter_records, sdf_to_smi)

    sdf = tmp_path / "mine.sdf"
    writer = Chem.SDWriter(str(sdf))
    for i, smi in enumerate(["CCO", "c1ccccc1", "CCN"]):
        mol = Chem.MolFromSmiles(smi)
        mol.SetProp("_Name", f"Z{i:04d}")
        writer.write(mol)
    writer.close()

    out = tmp_path / "mine.smi"
    assert sdf_to_smi(sdf, out) == 3
    assert [cid for cid, _ in iter_records(out)] == ["Z0000", "Z0001", "Z0002"]
    assert not list(tmp_path.glob("*.part"))       # nothing half-written left over

    cache = tmp_path / "cache"
    first = ensure_smiles_library([sdf], cache)
    assert [p.name for p in first] == ["mine.smi"]
    assert first == ensure_smiles_library([sdf], cache)        # second call reuses it
    # a table is passed straight through
    assert ensure_smiles_library([out], cache) == [out]


def test_sdf_ids_fall_back_to_a_property_then_a_position(tmp_path):
    Chem = pytest.importorskip("rdkit.Chem")
    from chemflow.active_learning.workflows.seed import sdf_to_smi

    sdf = tmp_path / "vendor.sdf"
    writer = Chem.SDWriter(str(sdf))
    titled = Chem.MolFromSmiles("CCO")
    titled.SetProp("_Name", "HAS-TITLE")
    writer.write(titled)
    by_prop = Chem.MolFromSmiles("CCN")            # blank title, catalogue property
    by_prop.SetProp("catalog_id", "EN-42")
    writer.write(by_prop)
    writer.write(Chem.MolFromSmiles("CCC"))        # nothing at all
    writer.close()

    out = tmp_path / "vendor.smi"
    sdf_to_smi(sdf, out)
    ids = [line.split("\t")[1].strip() for line in out.read_text().splitlines()]
    assert ids[0] == "HAS-TITLE"
    assert ids[1] == "EN-42"
    assert ids[2].startswith("vendor_")            # positional, stable per file


def test_run_loop_converts_an_sdf_library(tmp_path):
    Chem = pytest.importorskip("rdkit.Chem")
    from chemflow.active_learning.workflow import run_loop

    shards = tmp_path / "shards"
    shards.mkdir(exist_ok=True)      # a test may have put its own library there
    writer = Chem.SDWriter(str(shards / "lib.sdf"))
    for i in range(40):
        mol = Chem.MolFromSmiles("CCO" + "C" * (i % 3))
        mol.SetProp("_Name", f"LIB{i:03d}")
        writer.write(mol)
    writer.close()

    dock = tmp_path / "dock.sh"
    dock.write_text('echo "id,score" > "$2"\nawk \'{print $2",-9.5"}\' "$1" >> "$2"\n',
                    encoding="utf-8")
    cfg = _al_job(tmp_path, library_shards="shards/*.sdf", rounds=1, seed_size=5,
                  seed_method="random",
                  oracle_command=f"bash {dock} {{batch}} {{out}}")
    assert run_loop(cfg) == 0
    # the SDF was turned into a table inside the job folder, once
    assert (tmp_path / "run" / "library" / "lib.smi").is_file()
    batch = (tmp_path / "run" / "round_00" / "batch.smi").read_text().splitlines()
    assert len(batch) == 5
    assert all(line.split("\t")[1].startswith("LIB") for line in batch)


# --- CSV libraries: read by header, converted like SDF ----------------------

def test_csv_library_is_read_by_header_not_position(tmp_path):
    from chemflow.active_learning.workflows.seed import is_csv, iter_records

    # id FIRST, smiles second: a positional reader would take the id as the SMILES
    lib = tmp_path / "vendor.csv"
    lib.write_text("id,smiles,MW\nEN-1,CCO,46\nEN-2,c1ccccc1,78\n", encoding="utf-8")
    assert is_csv(lib)
    assert list(iter_records(lib)) == [("EN-1", "CCO"), ("EN-2", "c1ccccc1")]

    upper = tmp_path / "upper.csv"          # uppercase header, no id, semicolons
    upper.write_text("SMILES;MW\nCCN;45\nCCC;44\n", encoding="utf-8")
    assert [smi for _, smi in iter_records(upper)] == ["CCN", "CCC"]
    assert [cid for cid, _ in iter_records(upper)] == ["upper_0", "upper_1"]

    tsv = tmp_path / "cat.tsv"              # tab, catalogue id, canonical_smiles
    tsv.write_text("catalog_id\tcanonical_smiles\nZ9\tCCCC\n", encoding="utf-8")
    assert list(iter_records(tsv)) == [("Z9", "CCCC")]


def test_csv_library_without_a_smiles_column_is_refused(tmp_path):
    from chemflow.active_learning.workflows.seed import iter_records

    lib = tmp_path / "nope.csv"
    lib.write_text("id,mw\nA,100\n", encoding="utf-8")
    with pytest.raises(ValueError, match="MUST have a SMILES column"):
        list(iter_records(lib))


def test_csv_library_is_converted_and_cached(tmp_path):
    from chemflow.active_learning.workflows.seed import ensure_smiles_library, needs_conversion

    lib = tmp_path / "vendor.csv"
    lib.write_text("id,smiles\nEN-1,CCO\nEN-2,CCN\n", encoding="utf-8")
    assert needs_conversion(lib) and not needs_conversion(tmp_path / "x.smi")

    cache = tmp_path / "cache"
    out = ensure_smiles_library([lib], cache)
    assert [p.name for p in out] == ["vendor.smi"]
    assert out[0].read_text() == "CCO\tEN-1\nCCN\tEN-2\n"
    assert out == ensure_smiles_library([lib], cache)      # cached on the second call


def test_run_loop_accepts_a_csv_library(tmp_path):
    from chemflow.active_learning.workflow import run_loop

    shards = tmp_path / "shards"
    shards.mkdir(exist_ok=True)      # a test may have put its own library there
    (shards / "lib.csv").write_text(
        "id,smiles,MW\n" + "".join(f"LIB{i:03d},CCO,46\n" for i in range(40)),
        encoding="utf-8")
    dock = tmp_path / "dock.sh"
    dock.write_text('echo "id,score" > "$2"\nawk \'{print $2",-9.5"}\' "$1" >> "$2"\n',
                    encoding="utf-8")
    cfg = _al_job(tmp_path, library_shards="shards/*.csv", rounds=1, seed_size=5,
                  seed_method="random",
                  oracle_command=f"bash {dock} {{batch}} {{out}}")
    assert run_loop(cfg) == 0
    assert (tmp_path / "run" / "library" / "lib.smi").is_file()
    batch = (tmp_path / "run" / "round_00" / "batch.smi").read_text().splitlines()
    assert len(batch) == 5
    assert all(line.split("\t")[1].startswith("LIB") for line in batch)


# --- auto batch size: the funnel's survivors ARE the batch -------------------

def test_auto_batch_docks_every_survivor_of_the_funnel(tmp_path):
    from chemflow.active_learning.workflow import run_loop

    pred = tmp_path / "mkpred_auto.py"
    pred.write_text("import csv,sys\n"
                    "w=csv.writer(open(sys.argv[1],'w'))\n"
                    "w.writerow(['id','pred','sigma','smiles'])\n"
                    "[w.writerow(['LIB%05d' % i, -7 - i/100.0, 0.3, 'CCO'])"
                    " for i in range(200)]\n", encoding="utf-8")
    dock = tmp_path / "dock.sh"
    dock.write_text('echo "id,score" > "$2"\nawk \'{print $2",-9.5"}\' "$1" >> "$2"\n',
                    encoding="utf-8")
    cfg = _al_job(tmp_path, rounds=2, seed_size=10, seed_method="random",
                  batch_size=0,                     # auto
                  predict_filter=[{"metric": "docking_score", "keep": "10%"}],
                  predict_command=f"python3 {pred} {{out}}",
                  oracle_command=f"bash {dock} {{batch}} {{out}}")
    assert run_loop(cfg) == 0

    # the seed drew 10 from the library; the predictions cover 200 compounds, of
    # which 197 are undocked, and the funnel keeps 10% of those = 20
    batch = (tmp_path / "run" / "round_01" / "batch.smi").read_text().splitlines()
    assert len(batch) == 20
    rows = list(csv.DictReader((tmp_path / "run" / "labels.csv").open()))
    assert len(rows) == 10 + 20


def test_auto_batch_without_a_funnel_is_refused(tmp_path):
    from chemflow.active_learning.workflow import run_loop

    cfg = _al_job(tmp_path, batch_size=0)      # no predict_filter
    with pytest.raises(ValueError, match="no predict_filter"):
        run_loop(cfg)


def test_an_explicit_batch_size_still_caps_the_funnel(tmp_path):
    from chemflow.active_learning.workflow import run_loop

    pred = tmp_path / "mkpred_cap.py"
    pred.write_text("import csv,sys\n"
                    "w=csv.writer(open(sys.argv[1],'w'))\n"
                    "w.writerow(['id','pred','sigma','smiles'])\n"
                    "[w.writerow(['LIB%05d' % i, -7 - i/100.0, 0.3, 'CCO'])"
                    " for i in range(200)]\n", encoding="utf-8")
    dock = tmp_path / "dock.sh"
    dock.write_text('echo "id,score" > "$2"\nawk \'{print $2",-9.5"}\' "$1" >> "$2"\n',
                    encoding="utf-8")
    cfg = _al_job(tmp_path, rounds=2, seed_size=10, seed_method="random",
                  batch_size=7,
                  predict_filter=[{"metric": "docking_score", "keep": "50%"}],
                  predict_command=f"python3 {pred} {{out}}",
                  oracle_command=f"bash {dock} {{batch}} {{out}}")
    assert run_loop(cfg) == 0
    batch = (tmp_path / "run" / "round_01" / "batch.smi").read_text().splitlines()
    assert len(batch) == 7           # the funnel left ~95; the cap took 7


# --- scored seed compounds: all of them train, none of them are filtered ----

def test_scored_seed_compounds_all_reach_training_unfiltered(tmp_path):
    """A seed file that already carries scores is TRAINING DATA, not a candidate
    pool: every row joins labels.csv, and the acquisition funnel never sees them."""
    from chemflow.active_learning.workflow import run_loop

    own = tmp_path / "own.csv"
    with own.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "smiles", "docking_score"])
        for i in range(40):
            w.writerow([f"OWN{i:03d}", "c1ccccc1", -8 - i / 50])

    pred = tmp_path / "mkpred_presc.py"
    pred.write_text("import csv,sys\n"
                    "w=csv.writer(open(sys.argv[1],'w'))\n"
                    "w.writerow(['id','pred','sigma','smiles'])\n"
                    "[w.writerow(['LIB%05d' % i, -7 - i/100.0, 0.3, 'CCO'])"
                    " for i in range(200)]\n", encoding="utf-8")
    dock = tmp_path / "dock.sh"
    dock.write_text('echo "id,score" > "$2"\nawk \'{print $2",-9.5"}\' "$1" >> "$2"\n',
                    encoding="utf-8")
    cfg = _al_job(tmp_path, rounds=1, seed_size=10, seed_method="random",
                  batch_size=0,
                  predict_filter=[{"metric": "docking_score", "keep": "10%"}],
                  seed_include=str(own), seed_include_docked=True,
                  predict_command=f"python3 {pred} {{out}}",
                  oracle_command=f"bash {dock} {{batch}} {{out}}")
    assert run_loop(cfg) == 0

    rows = {r["id"]: r for r in csv.DictReader((tmp_path / "run" / "labels.csv").open())}
    owned = [r for cid, r in rows.items() if cid.startswith("OWN")]
    assert len(owned) == 40                       # all of them, not 10% of them
    assert all(r["docking_score"] for r in owned)
    # and they did not consume the seed budget: 10 fresh compounds were still docked
    batch = (tmp_path / "run" / "round_00" / "batch.smi").read_text().splitlines()
    assert len(batch) == 10
    assert not any(line.split("\t")[1].startswith("OWN") for line in batch)
    assert len(rows) == 50


# --- Glide grid constraints: read from the grid, written into the .inp ------

_CONS_FILE = """Glide-vers:     110163
 1      1803
 4
  35340 HH21 ARG   557  C    23525     80.220    65.571    71.937
  35339 HH22 ARG   557  C    23524     80.288    66.854    70.753
 2 1803    1.00 C:ARG:557:HH21(hbond)
   10  9  6    75.323    63.070    72.498
 2 1804    1.00 C:TYR:511:OH(hbond)
   11  9  6    76.100    63.000    72.000
 3 1805    1.00 M:ZN:999:ZN(metal)
   12  9  6    70.000    60.000    70.000
"""


def _grid_zip(tmp_path, with_cons=True):
    import zipfile

    cons = tmp_path / "grid_C06.cons"
    cons.write_text(_CONS_FILE, encoding="utf-8")
    grid = tmp_path / "grid_C06.zip"
    with zipfile.ZipFile(grid, "w") as z:
        z.writestr("grid_C06.grd", "x")
        z.writestr("grid_C06.site", "x")
        if with_cons:
            z.write(cons, "grid_C06.cons")
    return grid


def test_grid_constraints_are_read_from_the_zip_dir_or_cons(tmp_path):
    from chemflow.active_learning.glide.grid import (
        describe_grid_constraints, read_grid_constraints)

    expected = ["C:ARG:557:HH21(hbond)", "C:TYR:511:OH(hbond)", "M:ZN:999:ZN(metal)"]
    grid = _grid_zip(tmp_path)
    assert read_grid_constraints(grid) == expected              # inside the .zip
    assert read_grid_constraints(tmp_path / "grid_C06.cons") == expected   # bare file

    unpacked = tmp_path / "unpacked"                            # an unzipped grid
    unpacked.mkdir()
    (unpacked / "grid_C06.cons").write_text(_CONS_FILE, encoding="utf-8")
    (unpacked / "grid_C06.grd").write_text("x", encoding="utf-8")
    assert read_grid_constraints(unpacked) == expected

    assert "3 constraint(s)" in describe_grid_constraints(grid)


def test_a_grid_that_is_not_a_grid_says_so(tmp_path):
    """"No constraints" and "I cannot open your grid" are different answers.

    A Glide grid .zip that unzip cannot read is truncated or still being
    written, and Glide will reject it too — reporting that as "no constraints"
    sends people looking for the wrong thing.
    """
    from chemflow.active_learning.glide.grid import (
        describe_grid_constraints,
        grid_problem,
    )

    truncated = tmp_path / "grid_bad.zip"
    truncated.write_bytes(b"PK\x03\x04" + b"\x00" * 4096)
    assert "not a readable zip" in grid_problem(truncated)
    assert "not a readable zip" in describe_grid_constraints(truncated)

    empty = tmp_path / "grid_empty.zip"
    empty.write_bytes(b"")
    assert "EMPTY" in grid_problem(empty)

    assert "not found" in grid_problem(tmp_path / "nope.zip")
    assert grid_problem("") == "no grid set"

    # a real grid, with and without constraints, has no problem to report
    assert grid_problem(_grid_zip(tmp_path)) == ""
    bare_dir = tmp_path / "bare"
    bare_dir.mkdir()
    bare = _grid_zip(bare_dir, with_cons=False)
    assert grid_problem(bare) == ""
    assert "without constraints" in describe_grid_constraints(bare)


def test_a_grid_without_constraints_offers_none(tmp_path):
    from chemflow.active_learning.glide.grid import (
        describe_grid_constraints, read_grid_constraints)

    grid = _grid_zip(tmp_path, with_cons=False)
    assert read_grid_constraints(grid) == []
    assert "no .cons file" in describe_grid_constraints(grid)
    # a path that does not exist must not raise either — the UI calls this on
    # every keystroke while the user is still typing the path
    assert read_grid_constraints(tmp_path / "nope.zip") == []
    assert "not found" in describe_grid_constraints(tmp_path / "nope.zip")


def test_constraint_block_renders_for_the_inp(tmp_path):
    from chemflow.active_learning.glide.grid import render_constraint_block

    block = render_constraint_block(["C:ARG:557:HH21(hbond)", "C:TYR:511:OH(hbond)"])
    assert "[[CONSTRAINT_GROUP:1]]" in block
    assert "USE_CONS   C:ARG:557:HH21(hbond), C:TYR:511:OH(hbond)," in block
    assert "NREQUIRED_CONS   ALL" in block

    assert "NREQUIRED_CONS   1" in render_constraint_block(["a(hbond)", "b(hbond)"], "1")
    # asking for more than you listed is a typo, not an instruction
    assert "NREQUIRED_CONS   ALL" in render_constraint_block(["a(hbond)"], "5")
    assert render_constraint_block([], "ALL") == ""      # nothing ticked, no block


def test_constraint_block_has_a_plain_glide_spelling(tmp_path):
    """A VSW .inp nests the group inside a [STAGE:...]; a Glide .in does not.

    Double brackets in a .in file are a parse error at run time, so the two
    spellings must not be confused.
    """
    from chemflow.active_learning.glide.grid import render_constraint_block

    block = render_constraint_block(["C:ARG:557:HH21(hbond)"], "ALL", style="glide")
    assert block.startswith("[CONSTRAINT_GROUP:1]\n")
    assert "[[" not in block
    assert "USE_CONS   C:ARG:557:HH21(hbond)," in block
    assert render_constraint_block([], "ALL", style="glide") == ""


def test_glide_wrapper_writes_its_own_in_file(tmp_path):
    """glide_dock.sh is the non-VSW path: LigPrep then Glide, same arguments."""
    if not shutil.which("bash"):
        pytest.skip("needs bash")
    glide = (Path(__file__).resolve().parents[1] / "src" / "chemflow" /
             "active_learning" / "glide")
    fake = tmp_path / "schrodinger"
    fake.mkdir()
    for tool in ("ligprep", "glide", "run"):
        (fake / tool).write_text(
            '#!/usr/bin/env bash\necho "%s $*"\n' % tool, encoding="utf-8")
        (fake / tool).chmod(0o755)
    (tmp_path / "batch.smi").write_text("CCO\tZ1\n", encoding="utf-8")
    grid = _grid_zip(tmp_path)
    env = dict(os.environ, SCHRODINGER=str(fake),
               GLIDE_TEMPLATE=str(glide / "glide_template.in"),
               GLIDE_SKIP_LIGPREP="1",          # the fake ligprep writes no .maegz
               PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))

    def run(*args, **kw):
        return subprocess.run(["bash", str(glide / "glide_dock.sh"), "batch.smi",
                               str(grid), "out.csv", *[str(a) for a in args]],
                              capture_output=True, text=True,
                              env=dict(env, **kw), cwd=tmp_path)

    out = run(GLIDE_LIST_CONS="1")
    assert "C:ARG:557:HH21(hbond)" in out.stdout

    run(4, 2, "C:ARG:557:HH21(hbond)", "ALL")
    text = (tmp_path / "glide.in").read_text()
    assert "[CONSTRAINT_GROUP:1]" in text and "[[" not in text
    assert "NREQUIRED_CONS   ALL" in text
    assert "@" not in "".join(l for l in text.splitlines() if not l.startswith("#"))
    assert "POSE_OUTTYPE    PV" in text      # the rescore step needs the receptor

    out = run(4, 2, "C:ARG:999:XX(hbond)", "ALL")
    assert "not defined in this grid" in out.stderr

    (tmp_path / "glide.in").unlink()
    run(4, 2)
    assert "CONSTRAINT_GROUP" not in (tmp_path / "glide.in").read_text()


def test_each_schrodinger_engine_scaffolds_its_own_wrapper(tmp_path):
    """Picking glide must not hand the user the VSW wrapper (or nothing at all):
    the desktop writes `bash glide_dock.sh …`, so that file has to exist."""
    from chemflow.active_learning.scaffold import write_assets

    for engine, wrapper, template in (("vsw", "vsw_dock.sh", "vsw_template.inp"),
                                      ("glide", "glide_dock.sh", "glide_template.in")):
        dest = tmp_path / engine
        write_assets(dest, which=engine)
        assert (dest / wrapper).is_file() and (dest / template).is_file()


def test_vsw_wrapper_writes_the_constraint_group(tmp_path):
    if not shutil.which("bash"):
        pytest.skip("needs bash")
    glide = (Path(__file__).resolve().parents[1] / "src" / "chemflow" /
             "active_learning" / "glide")
    fake = tmp_path / "schrodinger"
    fake.mkdir()
    (fake / "vsw").write_text('#!/usr/bin/env bash\necho "VSW $*"\n', encoding="utf-8")
    (fake / "vsw").chmod(0o755)
    (tmp_path / "batch.smi").write_text("CCO\tZ1\n", encoding="utf-8")
    grid = _grid_zip(tmp_path)
    env = dict(os.environ, SCHRODINGER=str(fake),
               VSW_TEMPLATE=str(glide / "vsw_template.inp"),
               PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))

    def run(*args, **kw):
        return subprocess.run(["bash", str(glide / "vsw_dock.sh"), "batch.smi",
                               str(grid), "out.csv", *[str(a) for a in args]],
                              capture_output=True, text=True,
                              env=dict(env, **kw), cwd=tmp_path)

    # listing mode: what does this grid actually define?
    out = run(VSW_LIST_CONS="1")
    assert "C:ARG:557:HH21(hbond)" in out.stdout

    run(4, 2, "C:ARG:557:HH21(hbond),C:TYR:511:OH(hbond)", "1")
    inp = (tmp_path / "vsw.inp").read_text()
    assert "[[CONSTRAINT_GROUP:1]]" in inp
    assert "USE_CONS   C:ARG:557:HH21(hbond), C:TYR:511:OH(hbond)," in inp
    assert "NREQUIRED_CONS   1" in inp
    assert "@CONSTRAINTS@" not in inp

    # a name the grid does not define is a warning, not a silent pass
    out = run(4, 2, "C:ARG:999:XX(hbond)", "ALL")
    assert "not defined in this grid" in out.stderr

    # and with none asked for, the .inp carries no constraint block at all
    (tmp_path / "vsw.inp").unlink()
    run(4, 2)
    assert "CONSTRAINT_GROUP" not in (tmp_path / "vsw.inp").read_text()


# ---------------------------------------------------------------------------
# Running the loop on SLURM
# ---------------------------------------------------------------------------

def _al_config(tmp_path, **extra):
    import yaml

    data = {
        "workdir": str(tmp_path), "job_name": "", "docking_engine": "vsw",
        # a real (if tiny) grid: the loop now checks it can be opened
        "receptor": str(_grid_zip(tmp_path)), "modules": ["schrodinger"],
        "oracle_command": "bash vsw_dock.sh {batch} {receptor} {out} 32 8",
        "rescore": "none",
        "predict_filter": [{"metric": "docking_score", "keep": "1%"}],
        "batch_size": 0,
    }
    data.update(extra)
    path = tmp_path / "al.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_the_loop_submits_as_ONE_job(tmp_path):
    """The driver blocks on every stage, so the allocation is one long job that
    holds cores for the oracle — not an array, and not a job per round."""
    from chemflow.active_learning.workflows import hpc as al_hpc

    cfg = _al_config(tmp_path)
    res = al_hpc.resolve("al-gpu-cpu32")
    text = al_hpc.render_submit_script(cfg, res)

    assert text.count("chemflow active-learn run") == 1
    assert "--array" not in text                      # nothing fans out
    assert "#SBATCH --cpus-per-task=32" in text
    assert "#SBATCH --gres=gpu:1,lscratch:400" in text  # ONE gres line, both asks
    assert "module load schrodinger" in text          # taken from the config
    assert f"cd {tmp_path}" in text and "run al.yaml" in text


def test_the_submit_script_says_when_the_oracle_outgrows_the_allocation(tmp_path):
    """Schrodinger starts the subjobs it is told to, allocation or not, and the
    run then crawls. Saying so at submit time is the only cheap moment."""
    from chemflow.active_learning.workflows import hpc as al_hpc

    cfg = _al_config(
        tmp_path,
        oracle_command="bash vsw_dock.sh {batch} {receptor} {out} 56 8")
    res = al_hpc.resolve("al-gpu-cpu32")               # 32 cpu
    notes = al_hpc.warnings(al_hpc.load_config(cfg), res)
    assert any("56 processes" in n and "32 cpu" in n for n in notes)
    assert "# NOTE:" in al_hpc.render_submit_script(cfg, res)

    # a GPU-less allocation cannot run the GNINA rescore
    gnina = _al_config(tmp_path, rescore="gnina")
    cpu_only = al_hpc.resolve("al-cpu-only")
    assert any("GPU" in n for n in al_hpc.warnings(al_hpc.load_config(gnina), cpu_only))


def test_submit_dry_run_writes_the_script_but_queues_nothing(tmp_path, monkeypatch,
                                                             capsys):
    import argparse
    import subprocess as sp

    from chemflow.cli.active_learn import _submit

    cfg = _al_config(tmp_path)
    called = []
    monkeypatch.setattr(sp, "run", lambda *a, **k: called.append(a) or
                        sp.CompletedProcess(a, 0, "Submitted batch job 1\n", ""))

    args = argparse.Namespace(config=cfg, preset="al-smoke", list_presets=False,
                              job_name="al_loop", partition=None, account=None,
                              cpus=None, mem=None, time=None, gpus=None,
                              gpu_type=None, lscratch=None, conda_env=None,
                              script=None, dry_run=True)
    assert _submit(args) == 0
    assert (tmp_path / "al_loop.sh").is_file()
    assert not called, "a dry run must not call sbatch"
    assert "did not submit" in capsys.readouterr().out


def test_an_unknown_preset_is_refused_before_anything_is_written(tmp_path):
    from chemflow.active_learning.workflows import hpc as al_hpc

    with pytest.raises(KeyError):
        al_hpc.resolve("al-does-not-exist")


# ---------------------------------------------------------------------------
# Schema 2: the config written as the stages that run it
# ---------------------------------------------------------------------------

def test_the_stage_form_round_trips_through_the_translator():
    """to_v2 and from_v2 are inverses — otherwise the desktop writes one dialect
    and the loop reads another, which is the kind of bug you find on a cluster."""
    from chemflow.active_learning.config_v2 import from_v2, is_v2, to_v2

    flat = {
        "workdir": ".", "job_name": "al_run", "library": "custom",
        "library_shards": "db/*.csv", "rounds": 5,
        "seed": 0, "seed_size": 100000, "seed_method": "diverse",
        "seed_include": "own.csv", "seed_include_docked": True,
        "docking_engine": "vsw", "receptor": "g.zip", "modules": ["schrodinger"],
        "oracle_command": "bash vsw_dock.sh {batch} {receptor} {out} 20 8",
        "batch_size": 20000,
        "predict_filter": [{"metric": "docking_score", "keep": 80000},
                           {"metric": "cnn_affinity", "keep": 40000}],
        "keep_positive_score": False, "extract_ligand_pose": True,
        "ligand_pose": "poses_round{number}.sdf",
        "rescore": "gnina", "rescore_receptor": "r.pdb", "oracle_pass_to_next": "100%",
        "train_models": 5, "train_targets": ["docking_score", "cnn_score"],
        "primary_metric": "docking_score", "train_sample_size": 10000,
        "train_sample_method": "diverse", "train_sample_max_per_cluster": 5,
        "final_select": True, "final_top_n": 1000000, "final_dock": True,
    }
    nested = to_v2(flat)
    assert is_v2(nested)
    assert nested["stages"]["stage_loop"]["docking"]["dock_top_n"] == 20000
    assert nested["stages"]["seed_generation"]["seed_include_need_dock"] is False

    back = from_v2(nested)
    for key, value in flat.items():
        assert back.get(key) == value, key


def test_the_stage_form_accepts_what_people_type(tmp_path):
    """Dotted section keys, thousands separators, "vsw (schrodinger)", and a
    percentage where a ratio is meant."""
    from chemflow.active_learning.config_v2 import from_v2

    flat = from_v2({
        "stages.seed_generation": {"fetch_seed_size": "100,000",
                                   "seed_include_need_dock": True},
        "stages.stage_loop.docking": {
            "engine": "vsw (schrodinger)",
            "dock_top_n": "20,000",
            "rank_by": ["docking_score", "CNNaffinity"],
            "vsw": {"constraint": True, "ligprep_jobs": 8, "docking_jobs": 20},
            "rescore": {"enabled": True, "engine": "gnina", "ratio": "50%"},
        },
        "stages.stage_loop.ml": {"training_metrics": ["docking_score", "CNNscore"]},
    })
    assert flat["seed_size"] == 100000
    assert flat["seed_include_docked"] is False      # need_dock: true -> not docked
    assert flat["docking_engine"] == "vsw"
    assert flat["batch_size"] == 20000
    # every stage leaves 2x headroom, so acquisition still has a choice to make
    assert flat["predict_filter"] == [{"metric": "docking_score", "keep": 80000},
                                      {"metric": "cnn_affinity", "keep": 40000}]
    # the engine block becomes the wrapper call, nobody types it
    assert flat["oracle_command"].startswith("bash vsw_dock.sh")
    assert " 20 8 " in flat["oracle_command"] and '"auto" ALL' in flat["oracle_command"]
    assert flat["rescore"] == "gnina" and flat["oracle_pass_to_next"] == "50%"
    # CNNscore / CNNaffinity are written the way Schrodinger and GNINA print them
    assert flat["train_targets"] == ["docking_score", "cnn_score"]


def test_the_shipped_reference_config_loads():
    """example/active_learning/al.yaml is the documentation; it must parse."""
    from chemflow.active_learning.workflows.utils import load_config

    path = (Path(__file__).resolve().parents[1] / "example" / "active_learning"
            / "al.yaml")
    conf = load_config(path)
    assert conf["rounds"] == 5 and conf["batch_size"] == 20000
    assert conf["docking_engine"] == "vsw" and conf["seed_size"] == 100000
    assert conf["predict_filter"] == [{"metric": "docking_score", "keep": 40000}]
    # the surrogate learns the two regressable quantities …
    assert conf["train_targets"] == ["docking_score", "cnn_affinity"]
    assert conf["primary_metric"] == "cnn_affinity"
    # … while the pose probability gates and the composite ranks, on MEASURED
    # values, at the very end
    assert conf["final_require"] == {"cnn_score": ">= 0.5"}
    assert conf["final_rank_by"] == "cnn_vs"
    assert conf["train_sample_size"] == 10000


def test_a_flat_config_still_loads(tmp_path):
    """Schema 1 is not deprecated: a file with no `stages:` reads as before."""
    from chemflow.active_learning.workflows.utils import load_config

    path = tmp_path / "al.yaml"
    path.write_text(yaml.safe_dump({"rounds": 3, "batch_size": 500}), encoding="utf-8")
    conf = load_config(path)
    assert conf["rounds"] == 3 and conf["batch_size"] == 500


def test_new_creates_a_runnable_job_folder(tmp_path, capsys):
    """`active-learn new` is the one command that makes a campaign: the config,
    the wrapper scripts it calls, and the predict runner, all in one folder."""
    import argparse

    from chemflow.active_learning.workflows.utils import load_config
    from chemflow.cli.active_learn import _new_job

    (tmp_path / "db").mkdir()
    (tmp_path / "db" / "s0.smi").write_text("CCO\tZ1\n", encoding="utf-8")
    args = argparse.Namespace(job_name="pde4b", dir=str(tmp_path), engine="vsw",
                              rescore="gnina", library=str(tmp_path / "db" / "*.smi"),
                              receptor="/grids/g.zip", rounds=3, force=False)
    assert _new_job(args) == 0

    job = tmp_path / "pde4b"
    for name in ("al.yaml", "vsw_dock.sh", "vsw_template.inp", "predict_shards.sh"):
        assert (job / name).is_file(), name

    conf = load_config(job / "al.yaml")
    # workdir points AT the folder (job_name empty), so outputs do not nest
    assert Path(conf["workdir"]) == job and conf["job_name"] == ""
    assert conf["rounds"] == 3 and conf["receptor"] == "/grids/g.zip"
    assert conf["docking_engine"] == "vsw" and conf["rescore"] == "gnina"
    # dock_top_n became the batch; the cut leaves twice that to rank among
    assert conf["batch_size"] == 2000
    assert conf["predict_filter"] == [{"metric": "docking_score", "keep": 4000}]
    assert conf["primary_metric"] == "cnn_affinity"
    assert conf["final_rank_by"] == "cnn_vs"      # the composite ranks the end
    assert _new_job(args) == 1          # refuses to overwrite without --force


def test_every_engine_generates_a_config_the_loop_can_read(tmp_path):
    from chemflow.active_learning.workflows.oracles import _parse_oracles
    from chemflow.active_learning.workflows.utils import load_config
    from chemflow.cli.al_template import build_template

    for engine in ("vsw", "glide", "vina", "gnina", "diffdock", "boltz2"):
        path = tmp_path / f"{engine}.yaml"
        path.write_text(build_template(engine, "gnina"), encoding="utf-8")
        conf = load_config(path)
        assert conf["docking_engine"] == engine, engine
        specs = _parse_oracles(conf)
        assert specs[0]["name"] == engine
        # an engine with no poses must not be left with a rescore it cannot run
        if engine in ("vina", "boltz2", "gnina"):
            assert conf["rescore"] == "none", engine


# ---------------------------------------------------------------------------
# One job per stage
# ---------------------------------------------------------------------------

def test_a_command_can_carry_env_assignments(tmp_path):
    """`VAR=1 prog` is shell syntax, and the loop runs commands WITHOUT a shell.

    The stage wrapper writes its resources that way so they show up in the
    printed command; without this the loop tried to execute a program called
    'STAGE_CPUS=8'.
    """
    import os

    from chemflow.active_learning.workflows.utils import _run, _split_env

    env, argv = _split_env('A="1" B=two bash x.sh run')
    assert env == {"A": "1", "B": "two"} and argv == ["bash", "x.sh", "run"]

    probe = tmp_path / "probe.sh"
    probe.write_text('#!/bin/bash\necho "$STAGE_CPUS|$STAGE_GRES|$1" > out.txt\n',
                     encoding="utf-8")
    probe.chmod(0o755)
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        _run(f'STAGE_CPUS="8" STAGE_GRES="gpu:1" bash {probe} train', dry_run=False)
        assert (tmp_path / "out.txt").read_text().strip() == "8|gpu:1|train"
        _run(f"bash {probe} plain", dry_run=False)
        assert (tmp_path / "out.txt").read_text().strip() == "||plain"
    finally:
        os.chdir(cwd)
    assert "STAGE_CPUS" not in os.environ      # the driver's env is untouched


def test_stage_jobs_decides_what_is_submitted():
    from chemflow.active_learning.workflows.utils import stage_policy, stage_wrap

    # the bare word means the three stages that actually cost money
    assert stage_policy({"stage_jobs": "submit"}) == {
        "dock": True, "rescore": True, "train": True}
    assert stage_policy({}) == {}
    assert stage_policy({"stage_jobs": {"train": "submit", "dock": "inline"}}) == {
        "train": True, "dock": False}

    conf = {"stage_jobs": {"train": "submit"}}
    wrapped = stage_wrap("chemflow train chemprop {config}", "train", conf)
    # resources ride in front of the command, so a dry run shows the real ask
    assert wrapped.startswith("STAGE_CPUS=") and "STAGE_GRES=\"gpu:1\"" in wrapped
    assert "bash stage_job.sh train chemflow train chemprop {config}" in wrapped
    # a stage that was not asked for is untouched, and nothing is wrapped twice
    assert stage_wrap("dock.sh", "dock", conf) == "dock.sh"
    assert stage_wrap(wrapped, "train", conf) == wrapped


def test_stage_resources_override_the_defaults():
    from chemflow.active_learning.workflows.utils import stage_wrap

    conf = {"stage_jobs": "submit",
            "stage_resources": {"dock": {"cpus": 56, "time": "3-00:00:00",
                                         "gres": "lscratch:800"}}}
    cmd = stage_wrap("bash vsw_dock.sh {batch} {receptor} {out} 56 8", "dock", conf)
    assert 'STAGE_CPUS="56"' in cmd and 'STAGE_TIME="3-00:00:00"' in cmd
    assert 'STAGE_GRES="lscratch:800"' in cmd
    assert 'STAGE_MEM="120g"' in cmd          # untouched key keeps its default


def test_a_submitted_loop_runs_each_stage_through_the_wrapper(tmp_path):
    """The dry run must show the stage jobs, not the bare commands — that is how
    you check what the cluster will be asked for before anything queues."""
    import io
    from contextlib import redirect_stdout

    from chemflow.active_learning.workflow import run_loop

    cfg = _al_job(tmp_path, rounds=1, seed_size=5,
                  stage_jobs="submit", rescore="none",
                  oracle_command="bash vsw_dock.sh {batch} {receptor} {out} 32 8",
                  train_command="chemflow train chemprop {config}")
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert run_loop(cfg, dry_run=True) == 0
    out = buf.getvalue()
    assert "bash stage_job.sh dock bash vsw_dock.sh" in out
    assert "bash stage_job.sh train chemflow train chemprop" in out
    assert 'STAGE_GRES="lscratch:400"' in out        # docking wants scratch
    assert 'STAGE_GRES="gpu:1"' in out               # training wants a GPU


def test_the_driver_stops_needing_a_gpu_when_the_stages_are_submitted(tmp_path):
    from chemflow.active_learning.workflows import hpc as al_hpc

    cfg = _al_config(tmp_path, rescore="gnina", stage_jobs="submit")
    conf = al_hpc.load_config(cfg)
    driver = al_hpc.resolve("al-cpu-driver")
    assert driver.gpus == 0 and driver.cpus_per_task <= 4
    assert al_hpc.warnings(conf, driver) == []       # nothing left to complain about

    # and the submit script tells a stage job how to rejoin the environment
    text = al_hpc.render_submit_script(cfg, driver)
    assert 'export STAGE_ENV="chemflow"' in text
    assert "DRIVER only" in text

    # with everything inline, the same CPU-only allocation IS a problem
    inline = al_hpc.load_config(_al_config(tmp_path, rescore="gnina"))
    assert any("GPU" in w for w in al_hpc.warnings(inline, driver))


def test_stage_job_waits_without_sbatch_wait(tmp_path):
    """Biowulf's sbatch wrapper refuses --wait, so the stage submits and polls.

    The job's own exit state has to come back, or a failed round would look
    like a successful one.
    """
    if not shutil.which("bash"):
        pytest.skip("needs bash")
    script = (Path(__file__).resolve().parents[1] / "src" / "chemflow" /
              "active_learning" / "assets" / "stage_job.sh")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sbatch").write_text(
        '#!/bin/bash\n'
        'for a in "$@"; do [ "$a" = "--wait" ] && '
        '{ echo "Error: --wait option is not supported." >&2; exit 1; }; done\n'
        'echo "$@" >> "$PWD/sbatch.argv"\n'
        'echo 4242\n'
        '( bash "${@: -1}" >/dev/null 2>&1; echo $? > "$PWD/rc" ) &\n',
        encoding="utf-8")
    (bin_dir / "squeue").write_text(
        '#!/bin/bash\n[ -f "$PWD/rc" ] && exit 0\necho RUNNING\n', encoding="utf-8")
    (bin_dir / "sacct").write_text(
        '#!/bin/bash\nrc="$(cat "$PWD/rc" 2>/dev/null || echo 0)"\n'
        '[ "$rc" = 0 ] && echo COMPLETED || echo FAILED\n', encoding="utf-8")
    for tool in bin_dir.iterdir():
        tool.chmod(0o755)

    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}",
               STAGE_POLL="1", STAGE_LOGDIR=str(tmp_path / "logs"))

    ok = subprocess.run(["bash", str(script), "train", "true"],
                        capture_output=True, text=True, cwd=tmp_path, env=env)
    assert ok.returncode == 0, ok.stderr
    assert "--wait" not in (tmp_path / "sbatch.argv").read_text()
    assert "--parsable" in (tmp_path / "sbatch.argv").read_text()

    (tmp_path / "rc").unlink()
    bad = subprocess.run(["bash", str(script), "train", "false"],
                         capture_output=True, text=True, cwd=tmp_path, env=env)
    assert bad.returncode != 0                      # the job's failure comes back
    assert "FAILED" in bad.stdout + bad.stderr


def test_stage_job_runs_locally_without_slurm(tmp_path):
    """No sbatch (a workstation, or STAGE_LOCAL=1) must not mean no run."""
    if not shutil.which("bash"):
        pytest.skip("needs bash")
    script = (Path(__file__).resolve().parents[1] / "src" / "chemflow" /
              "active_learning" / "assets" / "stage_job.sh")
    out = subprocess.run(["bash", str(script), "train", "echo", "trained"],
                         capture_output=True, text=True, cwd=tmp_path,
                         env=dict(os.environ, STAGE_LOCAL="1"))
    assert out.returncode == 0
    assert "running in place" in out.stdout and "trained" in out.stdout
    assert not (tmp_path / "stage_jobs").exists()    # nothing was written

    # a failing command must fail the stage, not be swallowed
    bad = subprocess.run(["bash", str(script), "train", "false"],
                         capture_output=True, text=True, cwd=tmp_path,
                         env=dict(os.environ, STAGE_LOCAL="1"))
    assert bad.returncode != 0


# ---------------------------------------------------------------------------
# The behaviours the stage keys name
# ---------------------------------------------------------------------------

def test_a_positive_docking_score_is_forgotten_but_the_compound_is_not(tmp_path):
    """keep_positive_score: false. A score >= 0 means the compound did not fit;
    training on that number teaches the surrogate an artefact. The id stays, so
    acquisition never offers it again."""
    from chemflow.active_learning.workflow import run_loop

    dock = tmp_path / "dock.sh"
    # half the batch comes back with a positive score
    dock.write_text('echo "id,score" > "$2"\n'
                    'awk \'{print $2","(NR%2?"-9.5":"3.2")}\' "$1" >> "$2"\n',
                    encoding="utf-8")
    cfg = _al_job(tmp_path, seed_size=10, keep_positive_score=False,
                  oracle_command=f"bash {dock} {{batch}} {{out}}")
    assert run_loop(cfg) == 0

    rows = list(csv.DictReader((tmp_path / "run" / "labels.csv").open()))
    assert len(rows) == 10                                   # every compound is there
    scored = [r for r in rows if r["docking_score"] != ""]
    assert scored and all(float(r["docking_score"]) < 0 for r in scored)
    assert len(scored) < len(rows)                           # the positives were dropped


def test_the_training_set_can_be_capped(tmp_path):
    from chemflow.active_learning.workflows.utils import sample_labels_file

    labels = tmp_path / "labels.csv"
    with labels.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "smiles", "docking_score"])
        for i in range(100):
            w.writerow([f"C{i}", "CCO" if i % 2 else "c1ccccc1", -7 - i / 100])

    assert sample_labels_file(labels, tmp_path / "x.csv", size=0) == labels  # no cap

    out = sample_labels_file(labels, tmp_path / "train.csv", size=20, seed=1)
    assert len(list(csv.DictReader(out.open()))) == 20

    # diverse spreads over scaffolds and honours the per-cluster cap
    out = sample_labels_file(labels, tmp_path / "div.csv", size=50,
                             method="diverse", max_per_cluster=3, seed=1)
    rows = list(csv.DictReader(out.open()))
    assert len(rows) <= 6                       # 2 scaffolds x 3
    assert len({r["smiles"] for r in rows}) == 2


def test_a_round_writes_the_csv_the_config_names(tmp_path):
    """docking_csv / {number}: a round is also a docking run you want to open."""
    from chemflow.active_learning.workflow import run_loop

    dock = tmp_path / "dock.sh"
    dock.write_text('echo "id,score" > "$2"\nawk \'{print $2",-9.5"}\' "$1" >> "$2"\n',
                    encoding="utf-8")
    cfg = _al_job(tmp_path, seed_size=6, docking_csv="docking_round{number}.csv",
                  oracle_command=f"bash {dock} {{batch}} {{out}}")
    assert run_loop(cfg) == 0

    out = tmp_path / "run" / "round_00" / "docking_round0.csv"
    assert out.is_file()
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 6
    assert rows[0]["ligand_id"] and rows[0]["smiles"] and rows[0]["docking_score"]
