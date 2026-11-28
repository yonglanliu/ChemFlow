"""RL steering of LinkInvent toward a linker-length window (no REINVENT4 / RDKit needed)."""

from __future__ import annotations

from chemflow.generative.reinvent import config as rc
from chemflow.generative.reinvent.linker import steer
from chemflow.generative.reinvent.linker.steer import SteerParams


def test_defaults_are_reinvent4_reference_values():
    p = SteerParams()
    # configs/staged_learning.toml: batch_size 64, max_steps 100, min_steps 25,
    # learning_strategy sigma 128 / rate 0.0001, stage max_score 0.6-0.7
    assert (p.steps, p.batch_size, p.min_steps) == (100, 64, 25)
    assert (p.sigma, p.rate) == (128.0, 0.0001)
    assert 0.6 <= p.stop_score <= 0.7
    assert p.steepness is None                      # auto, from the window width


def test_auto_steepness_scales_with_window_width_like_the_shipped_example():
    # shipped example: MW window 200-500 with coef_si/coef_div = 20/500 = 0.04 per unit,
    # i.e. 12 decades across the window -> k = 12 / width
    assert abs(0.04 * 300 - steer.EDGE_DECADES) < 1e-9
    assert abs(steer.auto_steepness(4, 8) - 12 / 5) < 1e-9
    assert steer.auto_steepness(0, 29) == steer.K_MIN               # wide -> gentle, floored
    assert steer.auto_steepness(6, 6) == steer.K_MAX                # one value -> sharp, capped
    assert steer.auto_steepness(None, None) == steer.K_MIN


def test_window_transform_matches_reinvent_formula():
    t = steer.window_transform(4, 8)
    assert t["type"] == "double_sigmoid" and t["low"] == 3.5 and t["high"] == 8.5
    assert t["coef_div"] == 1.0 and t["coef_si"] == t["coef_se"] == steer.auto_steepness(4, 8)
    inside = [steer.double_sigmoid_value(x, t) for x in range(4, 9)]
    assert all(v > 0.9 for v in inside), inside                  # whole window scores ~1
    just_out = (steer.double_sigmoid_value(3, t), steer.double_sigmoid_value(9, t))
    assert all(v < 0.15 for v in just_out), just_out             # one bond outside is penalised
    assert steer.double_sigmoid_value(0, t) < 1e-3 and steer.double_sigmoid_value(20, t) < 1e-3


def test_explicit_steepness_overrides_auto():
    t = steer.window_transform(4, 8, steepness=1.0)
    assert t["coef_si"] == t["coef_se"] == 1.0
    assert steer.double_sigmoid_value(3, t) > 0.2                # softer edge than auto


def test_open_ended_windows():
    t_min_only = steer.window_transform(5, None)                 # at least 5 bonds
    assert steer.double_sigmoid_value(30, t_min_only) > 0.9
    assert steer.double_sigmoid_value(2, t_min_only) < 0.01
    t_max_only = steer.window_transform(None, 6)                 # at most 6 bonds
    assert steer.double_sigmoid_value(0, t_max_only) > 0.9
    try:
        steer.window_transform(9, 4)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for max < min")


def test_single_value_window():
    t = steer.window_transform(6, 6)
    assert steer.double_sigmoid_value(6, t) > 0.9
    assert steer.double_sigmoid_value(8, t) < 0.01


def test_stage_follows_params():
    stage = steer.steering_stage(4, 8)
    assert (stage["max_steps"], stage["min_steps"], stage["max_score"]) == (100, 25, 0.7)
    custom = steer.steering_stage(4, 8, params=SteerParams(steps=12, min_steps=25, stop_score=0.9))
    assert (custom["max_steps"], custom["min_steps"], custom["max_score"]) == (12, 12, 0.9)
    names = [c["name"] for c in stage["scoring"]["components"]]
    assert names == ["FragmentEffectiveLength"]
    both = steer.steering_stage(4, 8, min_rings=1, max_rings=1)
    assert [c["name"] for c in both["scoring"]["components"]] == [
        "FragmentEffectiveLength", "FragmentNumRings"]
    try:
        steer.steering_stage(None, None)
    except ValueError as exc:
        assert "nothing to steer" in str(exc)
    else:
        raise AssertionError("expected ValueError with no constraints")


def test_ring_only_steering():
    stage = steer.steering_stage(None, None, min_rings=1, max_rings=1)
    assert [c["name"] for c in stage["scoring"]["components"]] == ["FragmentNumRings"]


def test_user_steepness_reaches_the_component_transform():
    stage = steer.steering_stage(4, 8, params=SteerParams(steepness=1.3))
    transform = stage["scoring"]["components"][0]["transform"]
    assert transform["coef_si"] == transform["coef_se"] == 1.3


def _rl_conf(params=None):
    stage = steer.steering_stage(3, 7, params=params)
    conf = rc._deep_merge(rc.DEFAULTS, {
        "model": "linkinvent", "run_type": "staged_learning", "prior_file": "p.prior",
        "smiles_file": "w.smi", "batch_size": (params or SteerParams()).batch_size,
        "device": "cpu", "out_dir": "o", "workdir": "."})
    conf["stages"] = [stage]
    conf["learning_strategy"] = steer.learning_strategy(params)
    return conf


def test_generated_toml_is_a_linkinvent_rl_run_with_the_length_score():
    toml = rc.build_toml(_rl_conf())
    assert 'run_type = "staged_learning"' in toml
    assert "[stage.scoring.component.FragmentEffectiveLength]" in toml
    assert "double_sigmoid" in toml and "smiles_file" in toml
    assert "max_steps = 100" in toml and "min_steps = 25" in toml


def test_user_learning_parameters_reach_the_toml():
    toml = rc.build_toml(_rl_conf(SteerParams(sigma=64, rate=0.0005, batch_size=100)))
    assert "sigma = 64" in toml and "rate = 0.0005" in toml and "batch_size = 100" in toml


def test_steering_run_has_no_diversity_filter():
    conf = _rl_conf()
    assert "[diversity_filter]" in rc.build_toml(conf)           # the default run has one ...
    conf.update(steer.RL_OVERRIDES)
    assert "[diversity_filter]" not in rc.build_toml(conf)       # ... steering must not


def test_describe_lists_the_parameters_in_use():
    text = steer.describe(4, 8, SteerParams(steps=80, sigma=64, rate=0.0003))
    for fragment in ("80 steps", "sigma 64", "rate 0.0003", "4-8", "steepness"):
        assert fragment in text, (fragment, text)
