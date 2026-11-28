"""Pose-aware linker reward: geometry maths, reward composition, scorer protocol (no RDKit)."""

from __future__ import annotations

import io
import json
import math

import numpy as np

from chemflow.generative.reinvent import config as rc
from chemflow.generative.reinvent.linker import geom_reward as gr
from chemflow.generative.reinvent.linker import geom_scorer, steer
from chemflow.generative.reinvent.linker.steer import RewardParams


# ----------------------------------------------------------------------- geometry maths


def test_reference_points_follow_the_exit_vectors():
    # warhead A at the origin leaving along +x, warhead B 10 A away leaving along -x
    pts = gr.reference_points((0, 0, 0), (1, 0, 0), (10, 0, 0), (-1, 0, 0))
    l1, l2 = pts[1], pts[2]
    assert np.allclose(l1, (1.5, 0, 0)) and np.allclose(l2, (8.5, 0, 0))
    assert np.allclose(pts[0], (1.5 - 1.09, 0, 0)) and np.allclose(pts[3], (8.5 + 1.09, 0, 0))


def test_reference_points_normalise_the_direction():
    a = gr.reference_points((0, 0, 0), (2, 0, 0), (5, 0, 0), (0, 3, 0))
    b = gr.reference_points((0, 0, 0), (1, 0, 0), (5, 0, 0), (0, 1, 0))
    assert np.allclose(a, b)


def _random_rotation(seed=0):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q if np.linalg.det(q) > 0 else -q


def test_kabsch_recovers_a_rigid_motion():
    rng = np.random.default_rng(1)
    pts = rng.normal(size=(4, 3)) * 3
    rot, shift = _random_rotation(2), np.array([4.0, -2.0, 1.0])
    target = (rot @ pts.T).T + shift
    r, t, rmsd = gr.kabsch(pts, target)
    assert rmsd < 1e-9 and np.allclose(r, rot, atol=1e-9) and np.allclose(t, shift, atol=1e-9)


def test_kabsch_never_returns_a_mirror_image():
    rng = np.random.default_rng(3)
    pts = rng.normal(size=(4, 3)) * 3
    mirrored = pts * np.array([1.0, 1.0, -1.0])
    r, _t, rmsd = gr.kabsch(pts, mirrored)
    assert np.isclose(np.linalg.det(r), 1.0) and rmsd > 0.1      # handedness mismatch is penalised


def test_wrong_length_or_wrong_exit_direction_scores_low():
    ref = gr.reference_points((0, 0, 0), (1, 0, 0), (10, 0, 0), (-1, 0, 0))
    # a linker conformer built to match exactly
    assert gr.kabsch(ref, ref)[2] < 1e-9
    # same exit directions but the far end 3 A too far away
    longer = gr.reference_points((0, 0, 0), (1, 0, 0), (13, 0, 0), (-1, 0, 0))
    r_long = gr.kabsch(longer, ref)[2]
    # right distance but second exit vector rotated 90 degrees
    twisted = gr.reference_points((0, 0, 0), (1, 0, 0), (10, 0, 0), (0, 1, 0))
    r_twist = gr.kabsch(twisted, ref)[2]
    assert r_long > 1.0 and r_twist > 0.5
    sigma = 0.6
    assert gr.geometry_score(0.0, sigma) == 1.0
    assert gr.geometry_score(r_long, sigma) < 0.2 and gr.geometry_score(r_twist, sigma) < 0.5


def test_geometry_score_curve():
    assert math.isclose(gr.geometry_score(0.6, 0.6), math.exp(-0.5))
    assert gr.geometry_score(0.3, 0.6) > gr.geometry_score(0.9, 0.6)


def test_contact_counting_and_clearance():
    protein = np.array([[0, 0, 0], [10, 0, 0]], float)
    linker = np.array([[1.0, 0, 0], [2.9, 0, 0], [5.0, 0, 0]], float)
    assert gr.count_contacts(linker, protein, 3.0) == 2          # both close to atom 0
    assert gr.count_contacts(linker, protein, 1.5) == 1
    assert gr.count_contacts(linker, np.zeros((0, 3)), 3.0) == 0
    assert gr.clearance_score(0, 3.0) == 1.0
    assert 0.3 < gr.clearance_score(3, 3.0) < 0.4 and gr.clearance_score(30, 3.0) < 1e-3


def test_contact_counting_handles_proteins_larger_than_one_block():
    protein = np.zeros((9000, 3)) + 50.0
    protein[8999] = (0.0, 0.0, 0.0)                               # the only close atom, last block
    assert gr.count_contacts(np.array([[1.0, 0, 0]]), protein, 3.0) == 1


def test_combine_pocket_only_counts_conformers_that_fit_the_geometry():
    geometry = [0.05, 0.9, 0.4]
    clearance = [1.0, 0.2, 0.8]            # the empty-space conformer (0.05) must not win "pocket"
    out = gr.combine(geometry, clearance, geometry_min=0.3)
    assert out["geometry"] == 0.9
    assert out["pocket"] == 0.8             # best clearance among conformers with geometry >= 0.3
    assert math.isclose(out["pose"], max(0.05 * 1.0, 0.9 * 0.2, 0.4 * 0.8))


def test_combine_without_protein_and_without_conformers():
    out = gr.combine([0.2, 0.7], [None, None], 0.3)
    assert out == {"geometry": 0.7, "pocket": 1.0, "pose": 0.7}
    assert gr.combine([], [], 0.3) == {"geometry": 0.0, "pocket": 0.0, "pose": 0.0}


# ----------------------------------------------------------------------- reward composition


def test_reverse_sigmoid_is_half_at_midpoint_and_falls_above_it():
    t = steer.reverse_sigmoid_transform(4.0)
    assert math.isclose(steer.reverse_sigmoid_value(4.0, t), 0.5)
    # one unit below the midpoint: 1 - 1/(1 + 10**+1) = 0.909 (easier-than-midpoint SA scores)
    assert math.isclose(steer.reverse_sigmoid_value(3.0, t), 1 - 1 / (1 + 10 ** 1.0), rel_tol=1e-9)
    assert steer.reverse_sigmoid_value(2.0, t) > 0.98 and steer.reverse_sigmoid_value(7.0, t) < 0.01
    assert t["type"] == "reverse_sigmoid" and t["high"] > t["low"]


def test_plan_has_the_chosen_terms_with_reinvent_component_names():
    reward = RewardParams()
    components, scorers = steer.reward_plan(
        4, 8, reward=reward, heads_file="h.json", protein_file="p.npy", python="/py")
    names = [c["name"] for c in components]
    assert names == ["Qed", "SAScore", "FragmentEffectiveLength", "FragmentNumRotBond"]
    assert [s["name"] for s in scorers] == ["Pose geometry", "Pocket clearance"]
    weights = {c["endpoint_name"]: c["weight"] for c in components}
    assert weights["QED"] == 0.3 and weights["SA score"] == 0.3
    sa = next(c for c in components if c["name"] == "SAScore")
    assert sa["transform"]["type"] == "reverse_sigmoid"
    for s in scorers:
        assert s["module"] == steer.GEOM_SCORER_MODULE and s["python"] == "/py"
        assert "--heads" in s["args"] and "h.json" in s["args"] and "--protein" in s["args"]
    assert [s["args"][s["args"].index("--metric") + 1] for s in scorers] == ["geometry", "pocket"]


def test_pocket_term_dropped_without_a_protein():
    _c, scorers = steer.reward_plan(4, 8, reward=RewardParams(), heads_file="h.json", protein_file=None)
    assert [s["name"] for s in scorers] == ["Pose geometry"]
    assert "--protein" not in scorers[0]["args"]


def test_terms_can_be_switched_off_and_reweighted():
    reward = RewardParams(druglike=False, rigidity=False, length_guide=False,
                          geometry_weight=2.0, pocket=False)
    components, scorers = steer.reward_plan(4, 8, reward=reward, heads_file="h.json",
                                            protein_file="p.npy")
    assert components == []
    assert [s["name"] for s in scorers] == ["Pose geometry"] and scorers[0]["weight"] == 2.0


def test_ring_term_only_when_a_ring_limit_is_set():
    names = lambda **kw: [c["name"] for c in steer.reward_plan(  # noqa: E731
        4, 8, reward=RewardParams(), heads_file="h.json", **kw)[0]]
    assert "FragmentNumRings" not in names()
    assert "FragmentNumRings" in names(min_rings=1, max_rings=1)


def test_length_guide_is_a_soft_window():
    components, _s = steer.reward_plan(4, 8, reward=RewardParams(), heads_file=None)
    guide = next(c for c in components if c["name"] == "FragmentEffectiveLength")
    assert guide["transform"]["coef_si"] == steer.SOFT_STEEPNESS
    assert guide["weight"] < 1.0                                 # a hint, not the objective


def test_reward_stage_and_empty_reward():
    stage, scorers = steer.reward_stage(4, 8, reward=RewardParams(), heads_file="h.json",
                                        protein_file="p.npy")
    assert stage["max_steps"] == 100
    # arithmetic, NOT geometric: with a far-off target every term starts near 0 and the
    # geometric mean would make every molecule score 0 — no gradient, no learning.
    assert stage["scoring"]["type"] == "arithmetic_mean"
    assert len(scorers) == 2
    try:
        steer.reward_stage(None, None, reward=RewardParams(
            geometry=False, pocket=False, druglike=False, length_guide=False, rigidity=False))
    except ValueError as exc:
        assert "no terms" in str(exc)
    else:
        raise AssertionError("expected ValueError for an empty reward")


def test_reward_toml_contains_builtin_and_external_components():
    stage, scorers = steer.reward_stage(4, 8, reward=RewardParams(), heads_file="/w/h.json",
                                        protein_file="/w/p.npy", python="/env/bin/python")
    conf = rc._deep_merge(rc.DEFAULTS, {
        "model": "linkinvent", "run_type": "staged_learning", "prior_file": "p.prior",
        "smiles_file": "w.smi", "device": "cpu", "out_dir": "o", "workdir": "."})
    conf["stages"] = [stage]
    conf["chemflow_scorers"] = scorers
    rc._validate_chemflow_scorer(scorers[0])                     # module scorers need no model
    toml = rc.build_toml(conf)
    assert "[stage.scoring.component.SAScore]" in toml
    assert "[stage.scoring.component.Qed]" in toml
    assert toml.count("[stage.scoring.component.ExternalProcess]") == 2
    assert "/env/bin/python" in toml and "geom_scorer" in toml and "--metric" in toml


def test_module_scorer_endpoint_args():
    endpoint = rc.chemflow_scorer_endpoint({
        "name": "x", "module": "pkg.mod", "args": ["--a", "1 2"], "weight": 0.5, "python": "/p"})
    assert endpoint["weight"] == 0.5 and endpoint["params"]["executable"] == "/p"
    assert endpoint["params"]["args"].startswith("-m pkg.mod --a ") and "'1 2'" in endpoint["params"]["args"]
    assert endpoint["params"]["property"] == "score"


# ----------------------------------------------------------------------- scorer protocol


def _run(smiles, metric, fake):
    out = io.StringIO()
    rc_ = geom_scorer.main(["--heads", "h.json", "--metric", metric],
                           stdin=io.StringIO("\n".join(smiles) + "\n"), stdout=out, score_one=fake)
    assert rc_ == 0
    return json.loads(out.getvalue())


def test_scorer_returns_the_requested_metric_per_line_and_nan_for_failures():
    def fake(smi):
        if smi == "bad":
            return None
        if smi == "boom":
            raise RuntimeError("embedding failed")
        return {"geometry": 0.9, "pocket": 0.4, "pose": 0.36}

    payload = _run(["CCO", "bad", "boom", "CCC"], "pocket", fake)
    scores = payload["payload"]["score"]
    assert payload["version"] == 1 and len(scores) == 4
    assert scores[0] == 0.4 and scores[3] == 0.4
    assert math.isnan(scores[1]) and math.isnan(scores[2])        # failures never become 0 or crash


def test_scorer_rejects_an_unknown_metric():
    try:
        geom_scorer.score_all(["C"], "nonsense", lambda s: {})
    except ValueError as exc:
        assert "metric" in str(exc)
    else:
        raise AssertionError("expected ValueError")
