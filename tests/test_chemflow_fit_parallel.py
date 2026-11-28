"""Parallel 3D fit: worker-count resolution, process fan-out and the serial fallback."""

from __future__ import annotations

from chemflow.generative.reinvent.linker import fit3d
from chemflow.generative.reinvent.linker.fit3d import (
    FitResult, fit_candidates, resolve_workers,
)
from chemflow.generative.reinvent.linker.results import LinkerCandidate


def _cand(i, smiles, length=5):
    c = LinkerCandidate(index=i, protac_smiles=smiles, linker_smiles="*CC*")
    c.scores["linker_length"] = length
    return c


class _Ctx:
    """Stand-in for FitContext: only n_threads matters to the code under test."""

    def __init__(self):
        self.n_threads = 0


def test_resolve_workers_never_exceeds_the_work():
    assert resolve_workers(32, 3) == 3            # 3 molecules cannot use 32 processes
    assert resolve_workers(4, 100) == 4
    assert resolve_workers(1, 100) == 1
    assert resolve_workers(None, 100) >= 1        # auto: one per core, at least one
    assert resolve_workers(0, 100) >= 1
    assert resolve_workers(8, 0) == 1             # no work: still a valid count


def test_serial_path_scores_every_candidate(monkeypatch=None):
    calls = []
    real = fit3d.evaluate_fit
    try:
        fit3d.evaluate_fit = lambda smi, ctx, length=None: (
            calls.append(smi) or FitResult(True, "", n_embedded=3, clashes=0, strain=1.0))
        cands = [_cand(1, "CCO"), _cand(2, "CCN")]
        seen = []
        fit_candidates(cands, _Ctx(), progress=lambda i, n: seen.append((i, n)), n_workers=1)
    finally:
        fit3d.evaluate_fit = real
    assert calls == ["CCO", "CCN"]
    assert seen == [(1, 2), (2, 2)]
    assert [c.scores["fit_status"] for c in cands] == ["clash-free", "clash-free"]


def test_a_failing_molecule_does_not_stop_the_batch():
    real = fit3d.evaluate_fit
    try:
        def boom(smi, ctx, length=None):
            if smi == "bad":
                raise RuntimeError("embedding exploded")
            return FitResult(True, "", n_embedded=3, clashes=0)
        fit3d.evaluate_fit = boom
        cands = [_cand(1, "bad"), _cand(2, "CCO")]
        fit_candidates(cands, _Ctx(), n_workers=1)
    finally:
        fit3d.evaluate_fit = real
    assert cands[0].scores["fit_status"] == "not evaluated"
    assert "exploded" in cands[0].scores["fit_note"]
    assert cands[1].scores["fit_status"] == "clash-free"


def test_empty_input_is_a_noop():
    assert fit_candidates([], _Ctx()) == []


def test_pool_failure_falls_back_to_serial_rather_than_losing_the_fit():
    # A pool can fail for reasons unrelated to chemistry (no fork, pickling, a sandbox).
    real_eval, real_cf = fit3d.evaluate_fit, __import__("concurrent.futures")
    try:
        fit3d.evaluate_fit = lambda smi, ctx, length=None: FitResult(
            True, "", n_embedded=2, clashes=0)

        import concurrent.futures as cf

        def explode(*_a, **_k):
            raise OSError("no subprocesses here")
        original = cf.ProcessPoolExecutor
        cf.ProcessPoolExecutor = explode
        try:
            cands = [_cand(i, f"C{'C' * i}O") for i in range(4)]
            fit_candidates(cands, _Ctx(), n_workers=4)
        finally:
            cf.ProcessPoolExecutor = original
    finally:
        fit3d.evaluate_fit = real_eval
    assert all(c.scores["fit_status"] == "clash-free" for c in cands)


def test_worker_wrapper_turns_an_exception_into_a_result():
    real = fit3d.evaluate_fit
    try:
        fit3d.evaluate_fit = lambda smi, ctx, length=None: 1 / 0
        fit3d._init_worker(_Ctx())
        result = fit3d._fit_worker(("CCO", 5))
    finally:
        fit3d.evaluate_fit = real
    assert result.ok is None and "3D fit failed" in result.reason
