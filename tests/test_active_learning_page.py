"""The active-learning page must CONSTRUCT — a blank window is the failure mode.

Every widget on that page is wired to a refresh handler, and the handlers run
during construction. One attribute deleted in a refactor (or created after the
page that reads it) raises inside ``__init__``, the page never builds, and the
dashboard shows nothing at all — with the traceback only on the console.

These tests build the real page with a real Qt, offscreen, then run every
handler a click could trigger. They skip where PySide6 is not installed.
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("PySide6")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def page(app):
    from chemflow.desktop.active_learning_page import ActiveLearningPage

    return ActiveLearningPage()


def test_page_constructs_with_every_node(page):
    # "acquisition" is not a step of the round — it is the rule the round obeys, so
    # it has its own panel reached from the loop header rather than a node button.
    expected = {"library", "seed", "oracle", "train", "acquire", "predict", "final",
                "acquisition"}
    assert set(page._node_buttons) == expected
    assert page._stack.count() == len(expected)


def test_fetch_and_acquisition_are_separate_panels(page):
    """Fetching a subset OUT of the database and choosing which of it to dock are
    different steps; mixing their controls was the bug this guards."""
    fetch = page._stack.widget(page._btn_group.id(page._node_buttons["acquire"]))
    acq = page._stack.widget(page._btn_group.id(page._btn_acquisition))
    assert fetch is not acq

    def owns(panel, widget):
        parent = widget.parent()
        while parent is not None:
            if parent is panel:
                return True
            parent = parent.parent()
        return False

    # the library-scope controls belong to the fetch step …
    assert owns(fetch, page.predict_scope) and owns(fetch, page.predict_scope_n)
    assert not owns(acq, page.predict_scope)
    # … and the selection rule to batch acquisition. There is no batch-size box:
    # the funnel's survivors ARE the batch.
    for w in (page.strategy, page.kappa, page.max_per_cluster,
              page.predict_filter_box):
        assert owns(acq, w), w
        assert not owns(fetch, w), w


def test_every_refresh_handler_runs(page):
    # These fire on clicks and on engine changes; each one reads a dozen widgets,
    # so running them all is the cheap way to catch a stale attribute reference.
    for name in ("_refresh_seed", "_refresh_oracle", "_refresh_train",
                 "_refresh_predict", "_refresh_predict_filter", "_refresh_final",
                 "_refresh_library_format", "_on_predict_mode", "_on_predict_scope",
                 "_refresh_run_target", "_on_engine_changed"):
        getattr(page, name)()


def test_every_engine_can_be_selected(page):
    from chemflow.active_learning.workflows.oracles import _ENGINES

    for i in range(page.engine.count()):
        page.engine.setCurrentIndex(i)
        assert page.current_engine() in _ENGINES
        cfg = page._config_dict()
        assert cfg["docking_engine"] == page.current_engine()
        assert cfg["primary_metric"] in page.training_targets()


def test_config_dict_only_emits_keys_the_loop_knows(page):
    from chemflow.active_learning.workflow import _DEFAULTS

    cfg = page._config_dict()
    # keys the loop reads directly rather than from _DEFAULTS
    extra = {"nodes_enabled", "primary_metric", "rescore", "rescore_receptor",
             "rescore_options", "rescore_modules", "docking_engine", "receptor",
             "modules"}
    unknown = sorted(set(cfg) - set(_DEFAULTS) - extra)
    assert not unknown, f"config keys the loop would ignore: {unknown}"


def test_the_written_config_runs_through_the_loop_parser(tmp_path, page):
    import yaml

    from chemflow.active_learning.config_v2 import from_v2, is_v2, to_v2
    from chemflow.active_learning.workflow import load_config
    from chemflow.active_learning.workflows.oracles import _parse_oracles

    cfg = page._config_dict()
    cfg["workdir"] = str(tmp_path)
    cfg["train_config"] = ""                     # the page's default path need not exist
    # The page writes STAGES now; the file must still read back as the same run.
    nested = to_v2(cfg)
    assert is_v2(nested)
    back = from_v2(nested)
    for key, value in cfg.items():
        assert back.get(key) == value, f"{key} did not survive the round trip"

    path = tmp_path / "al.yaml"
    path.write_text(yaml.safe_dump(nested), encoding="utf-8")
    specs = _parse_oracles(load_config(path))
    assert specs and specs[0]["name"] == cfg["docking_engine"]


def test_selecting_a_node_from_the_loop_header(page):
    page._select_node("acquire")
    assert page._node_buttons["acquire"].isChecked()


def test_library_node_names_the_format(page, tmp_path):
    """The Library node must say what it found — an SDF is converted, a .maegz is
    refused, and the user should learn that before the run, not during it."""
    (tmp_path / "a.smi").write_text("CCO\tZ1\n", encoding="utf-8")
    (tmp_path / "b.smi").write_text("CCN\tZ2\n", encoding="utf-8")
    page.library.setText(str(tmp_path / "*.smi"))
    assert "2 SMILES shard" in page.library_format.text()
    # isVisible() is False for everything while the window was never shown, so the
    # explicit hidden flag is what carries the intent here.
    assert page._btn_convert.isHidden()

    (tmp_path / "lib.sdf").write_text("", encoding="utf-8")
    page.library.setText(str(tmp_path / "*.sdf"))
    assert "SDF" in page.library_format.text()
    assert not page._btn_convert.isHidden()       # offers to convert ahead of the run

    (tmp_path / "poses.maegz").write_text("", encoding="utf-8")
    page.library.setText(str(tmp_path / "*.maegz"))
    assert "refuse" in page.library_format.text()

    page.library.setText(str(tmp_path / "*.nothing"))
    assert "no files match" in page.library_format.text()


def test_the_default_config_can_actually_start(page, tmp_path):
    """A page straight out of the box must not write a config the loop refuses.

    batch_size is auto (the funnel's survivors ARE the batch), so a config with
    no funnel cannot run — the loop would otherwise dock the whole library.
    """
    import yaml

    from chemflow.active_learning.workflows.fetch_batch import _parse_filter

    cfg = page._config_dict()
    stages = _parse_filter(cfg["predict_filter"], page.training_targets())
    auto = str(cfg["batch_size"]).strip().lower() in ("", "0", "auto", "all")
    assert stages, "the loop funnel must ship with one stage ticked"
    assert not (auto and not stages)

    # and it survives a round trip through the loader
    from chemflow.active_learning.workflows.oracles import _parse_oracles
    from chemflow.active_learning.workflows.utils import load_config

    path = tmp_path / "al.yaml"
    cfg.update(workdir=str(tmp_path), train_config="")
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert _parse_oracles(load_config(path))


def test_unticking_the_whole_funnel_still_writes_a_runnable_config(page):
    """Untick everything and the page must not hand the cluster a dead config.

    This is the error the user hit twice: batch_size is auto, no predict_filter,
    and the loop refuses because the 'batch' would be the entire library. The
    page falls back to the primary metric at 1% and says so in the note.
    """
    from chemflow.active_learning.workflows.fetch_batch import _parse_filter

    for row in page.predict_filter_rows.values():
        row["use"].setChecked(False)
    assert page.predict_filter_spec() == []          # nothing ticked …

    cfg = page._config_dict()
    stages = _parse_filter(cfg["predict_filter"], page.training_targets())
    assert len(stages) == 1                          # … but the config still runs
    assert cfg["predict_filter"][0]["metric"] == cfg["primary_metric"]
    assert "falls back" in page.acquisition_note.text()


def test_run_goes_to_the_console_or_to_sbatch(page):
    """The loop driver blocks for the whole campaign, so where Run sends it is
    not a detail: locally it dies with the app (and would dock on a login node)."""
    assert page.run_target() == "local"              # default: nothing is queued

    page.run_on.setCurrentIndex(page.run_on.findData("hpc"))
    assert page.run_target() == "hpc"
    assert not page.hpc_row.isHidden()               # the allocation is now editable
    assert page._btn_run.text() == "Submit (sbatch)"

    flags = page._hpc_flags()
    for flag in ("--preset", "--cpus", "--time", "--gpus", "--lscratch", "--job-name"):
        assert flag in flags
    # the preset must be one the backend can resolve, not a label
    from hpc import presets

    assert flags[flags.index("--preset") + 1] in presets.names("active_learning")

    page.run_on.setCurrentIndex(page.run_on.findData("local"))
    assert page.hpc_row.isHidden() and page._btn_run.text() == "Run"


def test_the_allocation_warns_when_the_oracle_asks_for_more_cpus(page):
    """Schrodinger starts the subjobs it is told to; the job does not grow."""
    page.run_on.setCurrentIndex(page.run_on.findData("hpc"))
    page.stage_jobs.setCurrentIndex(page.stage_jobs.findData("inline"))
    page.engine.setCurrentIndex(
        max(0, next((i for i in range(page.engine.count())
                     if page.engine.itemData(i) == "vsw"), 0)))
    page.hpc_cpus.setValue(8)
    page.vsw_cpus.setValue(32)
    assert "oversubscribe" in page.hpc_note.text()

    page.hpc_cpus.setValue(32)
    assert "oversubscribe" not in page.hpc_note.text()


def test_per_stage_jobs_size_each_stage_separately(page):
    """A job per stage means the driver is tiny and the resources are per stage,
    so the page must stop warning about the driver's own size and start writing
    a stage_resources block the loop can use."""
    page.run_on.setCurrentIndex(page.run_on.findData("hpc"))
    page.stage_jobs.setCurrentIndex(page.stage_jobs.findData("submit"))
    page.engine.setCurrentIndex(
        max(0, next((i for i in range(page.engine.count())
                     if page.engine.itemData(i) == "vsw"), 0)))
    page.vsw_cpus.setValue(32)
    page.hpc_cpus.setValue(2)                 # the driver only orchestrates
    assert not page.stage_row.isHidden()
    assert "oversubscribe" not in page.hpc_note.text()
    assert "only orchestrates" in page.hpc_note.text()

    res = page._config_dict()["stage_resources"]
    assert res["dock"]["cpus"] == 32          # follows the Oracle node, not the driver
    assert res["dock"]["gres"].startswith("lscratch:")
    assert res["train"]["gres"].startswith("gpu:")
    if page.rescore_enabled():
        assert res["rescore"]["gres"].startswith("gpu:")

    # and the loop reads it back as the stages to submit
    from chemflow.active_learning.workflows.utils import stage_policy, stage_wrap

    cfg = page._config_dict()
    assert stage_policy(cfg)["train"] is True
    assert "bash stage_job.sh dock" in stage_wrap("dock.sh", "dock", cfg)

    # switching back hides the row and writes nothing
    page.stage_jobs.setCurrentIndex(page.stage_jobs.findData("inline"))
    assert page.stage_row.isHidden()
    assert page._config_dict()["stage_resources"] == {}
