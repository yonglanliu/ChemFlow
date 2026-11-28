"""Steer LinkInvent toward a linker length (and ring count) with reinforcement learning.

LinkInvent samples linkers from a learned distribution; it has no length argument, so cutting
the sample afterwards wastes it. The supported way to bias the *generator* is REINVENT4's
staged learning with a scoring component on the linker fragment (LinkInvent RL hands the
linker, ``sampled.items2``, to the ``Fragment*`` components):

* ``FragmentEffectiveLength`` -- bonds on the shortest path between the two attachment atoms
  (identical to ChemFlow's ``linker_length`` column);
* ``FragmentNumRings`` -- rings in the linker.

Each goes through a ``double_sigmoid`` transform that scores ~1 inside the wanted window and
decays outside it. Every number here is a :class:`SteerParams` field the user can change;
defaults come from REINVENT4's shipped ``configs/staged_learning.toml`` wherever it states one
(marked [ref]) and are labelled [mine] where it does not.

REINVENT4's double sigmoid (reinvent/scoring/transforms/sigmoid_functions.py), with
``k = coef_si / coef_div``: left branch ``1 / (1 + 10**(-k * (x - low)))``, right branch
``1 / (1 + 10**(k * (x - high)))``. Lengths are integers, so the 0.5 points sit half a bond
outside the window (``low = lo - 0.5``, ``high = hi + 0.5``).

Pure Python (no RDKit / REINVENT import) so it can be unit tested.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

UNBOUNDED_MAX = 60                      # "no maximum" for the transform

# [ref] The shipped example scores molecular weight with low=200, high=500, coef_div=500,
# coef_si=coef_se=20, i.e. k = 0.04 per unit across a 300-unit window: the edge is a fixed
# ~12 decades across the window, so steepness scales with window width. Same idea here.
EDGE_DECADES = 12.0
K_MIN, K_MAX = 0.7, 3.0                 # [mine] keep it learnable (not flat) and not a hard step
OPEN_ENDED_WIDTH = 5                    # [mine] nominal width for "at least N" / "at most N"

# Applied on top of the RL defaults for a steering run. The scaffold diversity filter is OFF:
# it zeroes any molecule seen more than ``bucket_size`` times, and a narrow window may hold
# only a handful of distinct linkers -- the filter would erase exactly the reward the agent
# must follow. Diversity is recovered at sampling time and by stopping early (``stop_score``).
RL_OVERRIDES: dict[str, Any] = {"diversity_filter": None}


@dataclass
class SteerParams:
    """Every tunable of the steering run (all editable on the page)."""

    steps: int = 100            # [ref] max_steps = 100
    batch_size: int = 64        # [ref] batch_size = 64
    min_steps: int = 25         # [ref] stage 1 min_steps = 25 (capped to ``steps``)
    stop_score: float = 0.7     # [ref] stage 2 max_score = 0.7 (stage 1 uses 0.6)
    sigma: float = 128.0        # [ref] learning_strategy sigma = 128
    rate: float = 0.0001        # [ref] learning_strategy rate = 0.0001
    steepness: float | None = None   # [mine] None = auto from window width (see ``auto_steepness``)
    ring_steepness: float | None = None
    aggregation: str = "arithmetic_mean"
    # ^ [mine] NOT geometric_mean, which is REINVENT4's default and the right choice for ranking
    # finished molecules. During steering it is a trap: the geometric mean of a near-zero term is
    # near zero, so if the target window is far from what the prior produces, EVERY molecule in
    # the first batch scores ~0, there is no gradient, and the run burns every step learning
    # nothing. The arithmetic mean gives partial credit, so "closer" beats "far" and the agent
    # can climb. The geometric mean is still used to rank the finished linkers afterwards.


def auto_steepness(lo: int | None, hi: int | None) -> float:
    """Per-bond steepness ``k = coef_si / coef_div`` scaled to the window width.

    Follows the shipped example (about 12 decades across the window), clamped to
    ``[K_MIN, K_MAX]``: wide windows get gentle edges, a one-value window a sharp one, and the
    agent always keeps a gradient from samples that start far outside the window.
    """
    lo_v = 0 if lo is None else int(lo)
    hi_v = UNBOUNDED_MAX if hi is None else int(hi)
    if (lo is None) != (hi is None):
        width = OPEN_ENDED_WIDTH          # a one-sided limit ("at least 5") has one real edge
    else:
        width = max(1, hi_v - lo_v + 1)
    return min(K_MAX, max(K_MIN, EDGE_DECADES / width))


def window_transform(lo: int | None, hi: int | None, steepness: float | None = None) -> dict[str, Any]:
    """``double_sigmoid`` transform that is high for integer values in ``[lo, hi]``."""
    lo_v = 0 if lo is None else int(lo)
    hi_v = UNBOUNDED_MAX if hi is None else int(hi)
    if hi_v < lo_v:
        raise ValueError(f"window maximum {hi_v} is below minimum {lo_v}")
    k = auto_steepness(lo, hi) if steepness is None else float(steepness)
    return {
        "type": "double_sigmoid",
        "low": lo_v - 0.5,
        "high": hi_v + 0.5,
        "coef_div": 1.0,
        "coef_si": k,
        "coef_se": k,
    }


def double_sigmoid_value(x: float, transform: dict[str, Any]) -> float:
    """Pure-Python copy of REINVENT4's double sigmoid (for tests and the console preview)."""
    low, high = transform["low"], transform["high"]
    k = transform["coef_si"] / transform["coef_div"]
    k_r = transform["coef_se"] / transform["coef_div"]
    center = (high - low) / 2 + low
    if x < center:
        return 1.0 / (1.0 + 10.0 ** (-k * (x - low)))
    return 1.0 / (1.0 + 10.0 ** (k_r * (x - high)))


def steering_components(lo: int | None, hi: int | None, *,
                        min_rings: int | None = None, max_rings: int | None = None,
                        params: SteerParams | None = None) -> list[dict]:
    """Scoring components for the length window (and, optionally, the ring count)."""
    p = params or SteerParams()
    components: list[dict] = []
    if lo is not None or hi is not None:
        components.append({
            "name": "FragmentEffectiveLength", "endpoint_name": "Linker length", "weight": 1.0,
            "transform": window_transform(lo, hi, p.steepness)})
    if min_rings is not None or max_rings is not None:
        components.append({
            "name": "FragmentNumRings", "endpoint_name": "Linker rings", "weight": 1.0,
            "transform": window_transform(min_rings, max_rings, p.ring_steepness)})
    return components


def steering_stage(lo: int | None, hi: int | None, steps: int | None = None, *,
                   min_rings: int | None = None, max_rings: int | None = None,
                   params: SteerParams | None = None,
                   chkpt_file: str = "linker_steer.chkpt") -> dict:
    """One staged-learning stage that rewards linkers inside the window.

    Stops once the batch-average score reaches ``params.stop_score`` (after ``min_steps``), so
    a window the model already favours costs few steps and diversity is not trained away.
    """
    p = params or SteerParams()
    components = steering_components(lo, hi, min_rings=min_rings, max_rings=max_rings, params=p)
    if not components:
        raise ValueError("nothing to steer: set a length window and/or a ring limit")
    max_steps = max(1, int(steps if steps is not None else p.steps))
    return {
        "chkpt_file": chkpt_file,
        "termination": "simple",
        "max_score": float(p.stop_score),
        "min_steps": min(int(p.min_steps), max_steps),
        "max_steps": max_steps,
        "scoring": {"type": p.aggregation, "components": components},
    }


def learning_strategy(params: SteerParams | None = None) -> dict[str, Any]:
    p = params or SteerParams()
    return {"type": "dap", "sigma": float(p.sigma), "rate": float(p.rate)}


# ---------------------------------------------------------------------------------------
# Pose-aware reward: what the agent is rewarded for when it knows the poses and the protein
# ---------------------------------------------------------------------------------------

GEOM_SCORER_MODULE = "chemflow.generative.reinvent.linker.geom_scorer"
SOFT_STEEPNESS = 0.7                    # [mine] gentle guide term: a hint, not a wall
LONG_LINKER_BONDS = 12                  # [mine] above this, "drug-like and rigid" fights the goal


def conflicting_terms(lo: int | None, reward: "RewardParams") -> list[str]:
    """Reward terms that pull *against* a long-linker target, with the reason.

    A long linker is by construction heavy, floppy and harder to make, so QED, SA score and the
    rotatable-bond term all score it down. They were added to give the agent a gradient while
    the pose terms sit near zero — but when the target is long they are the only *live* terms,
    and the agent follows them to shorter linkers: the opposite of what was asked.
    """
    if lo is None or lo < LONG_LINKER_BONDS:
        return []
    out = []
    if reward.rigidity:
        out.append(f"'rigidity' rewards FEW rotatable bonds, but a {lo}+ bond linker needs many")
    if reward.druglike:
        out.append("'drug-likeness' (QED, SA score) scores large conjugates near zero, so it "
                   "adds no gradient and penalises every long linker equally")
    return out


@dataclass
class RewardParams:
    """Which terms make up the reward and how much each counts.

    Weights are relative (REINVENT4 normalises them); a term that is off is simply absent.
    The pose terms are the ones that know your poses and protein; the others keep the
    molecules drug-like and give the agent a gradient while the pose terms are still ~0.
    """

    geometry: bool = True
    geometry_weight: float = 1.0        # linker reaches both attachment points, right exit vectors
    pocket: bool = True
    pocket_weight: float = 1.0          # ... and does not clash with the protein (needs a protein)
    druglike: bool = True
    qed_weight: float = 0.3             # RDKit QED of the whole molecule
    sa_weight: float = 0.3              # synthetic accessibility (SA score 1-10, lower is easier)
    sa_mid: float = 4.0                 # SA score at which the term is 0.5
    length_guide: bool = True
    length_weight: float = 0.3          # soft linker-length window from the pose gap / your range
    rigidity: bool = True
    rotb_weight: float = 0.3            # few linker rotatable bonds (rigid linkers for bitopic)
    rotb_mid: float = 6.0               # linker rotatable bonds at which the term is 0.5
    ring_weight: float = 0.5            # used only when a ring limit is set
    pose: Any = None                    # geom_reward.PoseRewardParams (n_confs, sigma, ...)


def reverse_sigmoid_transform(mid: float, per_unit: float = 1.0, width: float = 8.0) -> dict[str, Any]:
    """REINVENT4 ``reverse_sigmoid``: 0.5 at ``mid``, falling ~10**per_unit per unit above it.

    REINVENT4 computes ``1 - 1 / (1 + 10**(-k' * (x - mid)))`` with
    ``k' = 10 * k / (high - low)``; ``low``/``high`` only set that scale, so ``k`` is chosen
    to make ``k' = per_unit``.
    """
    return {"type": "reverse_sigmoid", "low": mid - width / 2, "high": mid + width / 2,
            "k": per_unit * width / 10.0}


def reverse_sigmoid_value(x: float, transform: dict[str, Any]) -> float:
    """Pure-Python copy of REINVENT4's reverse sigmoid (tests / console preview)."""
    mid = (transform["high"] + transform["low"]) / 2
    k_prime = 10.0 * transform["k"] / (transform["high"] - transform["low"])
    return 1.0 - 1.0 / (1.0 + 10.0 ** (-k_prime * (x - mid)))


def reward_plan(lo: int | None, hi: int | None, *, min_rings: int | None = None,
                max_rings: int | None = None, reward: RewardParams,
                heads_file: str | None = None, protein_file: str | None = None,
                python: str | None = None) -> tuple[list[dict], list[dict]]:
    """``(built_in_components, external_scorers)`` for the pose-aware reward.

    ``built_in_components`` are REINVENT4 components for the stage; ``external_scorers`` are
    ChemFlow-module scorers (the geometry and pocket terms) for ``conf["chemflow_scorers"]``.
    The pocket term is dropped when there is no protein file.
    """
    components: list[dict] = []
    long_target = lo is not None and lo >= LONG_LINKER_BONDS
    if reward.druglike and not long_target:
        components.append({"name": "Qed", "endpoint_name": "QED", "weight": reward.qed_weight})
        components.append({"name": "SAScore", "endpoint_name": "SA score",
                           "weight": reward.sa_weight,
                           "transform": reverse_sigmoid_transform(reward.sa_mid)})
    if reward.length_guide and (lo is not None or hi is not None):
        # For a long target this is no longer a soft hint: it is the only term that knows which
        # way is "longer", so it gets the full weight instead of a fraction.
        components.append({"name": "FragmentEffectiveLength", "endpoint_name": "Linker length",
                           "weight": 1.0 if long_target else reward.length_weight,
                           "transform": window_transform(lo, hi, SOFT_STEEPNESS)})
    if reward.rigidity and not long_target:
        components.append({"name": "FragmentNumRotBond", "endpoint_name": "Linker rot. bonds",
                           "weight": reward.rotb_weight,
                           "transform": reverse_sigmoid_transform(reward.rotb_mid)})
    if min_rings is not None or max_rings is not None:
        components.append({"name": "FragmentNumRings", "endpoint_name": "Linker rings",
                           "weight": reward.ring_weight,
                           "transform": window_transform(min_rings, max_rings, SOFT_STEEPNESS)})

    scorers: list[dict] = []
    if (reward.geometry or reward.pocket) and heads_file:
        pose = reward.pose
        base = ["--heads", str(heads_file)]
        if protein_file:
            base += ["--protein", str(protein_file)]
        if pose is not None:
            base += ["--confs", str(pose.n_confs), "--sigma", str(pose.sigma),
                     "--cutoff", str(pose.clash_cutoff), "--scale", str(pose.clash_scale),
                     "--geometry-min", str(pose.geometry_min), "--seed", str(pose.seed)]
        for enabled, metric, label, weight in (
                (reward.geometry, "geometry", "Pose geometry", reward.geometry_weight),
                (reward.pocket and bool(protein_file), "pocket", "Pocket clearance",
                 reward.pocket_weight)):
            if enabled:
                entry = {"name": label, "module": GEOM_SCORER_MODULE,
                         "args": base + ["--metric", metric], "weight": weight}
                if python:
                    entry["python"] = python
                scorers.append(entry)
    return components, scorers


def reward_stage(lo: int | None, hi: int | None, *, min_rings: int | None = None,
                 max_rings: int | None = None, params: SteerParams | None = None,
                 reward: RewardParams, heads_file: str | None = None,
                 protein_file: str | None = None, python: str | None = None,
                 chkpt_file: str = "linker_steer.chkpt") -> tuple[dict, list[dict]]:
    """``(stage, external_scorers)`` for staged learning with the pose-aware reward."""
    p = params or SteerParams()
    components, scorers = reward_plan(
        lo, hi, min_rings=min_rings, max_rings=max_rings, reward=reward,
        heads_file=heads_file, protein_file=protein_file, python=python)
    if not components and not scorers:
        raise ValueError("the reward has no terms: tick at least one")
    stage = {
        "chkpt_file": chkpt_file, "termination": "simple", "max_score": float(p.stop_score),
        "min_steps": min(int(p.min_steps), max(1, int(p.steps))), "max_steps": max(1, int(p.steps)),
        "scoring": {"type": p.aggregation, "components": components},
    }
    return stage, scorers


def expected_score(length: int, lo: int | None, hi: int | None,
                   steepness: float | None = None) -> float:
    """What the length component scores for a linker of ``length`` bonds."""
    return double_sigmoid_value(float(length), window_transform(lo, hi, steepness))


def describe(lo: int | None, hi: int | None, params: SteerParams | None = None) -> str:
    p = params or SteerParams()
    lo_t = 0 if lo is None else lo
    hi_t = "any" if hi is None else hi
    k = auto_steepness(lo, hi) if p.steepness is None else p.steepness
    inside = expected_score(max(lo_t, 0), lo, hi, p.steepness)
    outside = expected_score(lo_t - 1 if lo_t > 0 else (hi or 0) + 1, lo, hi, p.steepness)
    return (f"Steering: up to {p.steps} steps x {p.batch_size} molecules (stop at mean score "
            f"{p.stop_score:g}, at least {min(p.min_steps, p.steps)} steps), sigma {p.sigma:g}, "
            f"rate {p.rate:g}. Length {lo_t}-{hi_t} bonds, steepness {k:.2f}/bond: a linker at the "
            f"window edge scores ~{inside:.2f}, one bond outside ~{outside:.2f}.")


__all__ = ["SteerParams", "RewardParams", "window_transform", "steering_components",
           "steering_stage", "learning_strategy", "double_sigmoid_value", "expected_score",
           "describe", "auto_steepness", "RL_OVERRIDES", "reward_plan", "reward_stage",
           "reverse_sigmoid_transform", "reverse_sigmoid_value", "GEOM_SCORER_MODULE"]
