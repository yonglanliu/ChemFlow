"""Seed handling and stale-result cleanup for LinkInvent sampling (no REINVENT4 needed)."""

from __future__ import annotations

from chemflow.generative.reinvent.linker.designer import DesignOptions
from chemflow.generative.reinvent.run import build_command, find_results


def test_default_options_still_fixed_seed_but_overridable():
    opts = DesignOptions(reinvent_command="reinvent", prior_file="p", workdir=".")
    assert opts.seed == 42                      # the old default: why every run was identical
    assert DesignOptions("reinvent", "p", ".", seed=12345).seed == 12345


def test_seed_goes_to_reinvent_command_line(tmp_path):
    conf = {"reinvent_command": "reinvent", "seed": 777}
    cmd = build_command(conf, tmp_path / "x.toml", tmp_path)
    assert cmd[cmd.index("-s") + 1] == "777"
    assert "-s" not in build_command({"reinvent_command": "reinvent", "seed": None},
                                     tmp_path / "x.toml", tmp_path)


def test_find_results_ignores_missing_or_empty_csv(tmp_path):
    conf = {"run_type": "sampling"}
    assert find_results(conf, tmp_path) == []
    (tmp_path / "sampling.csv").write_text("")
    assert find_results(conf, tmp_path) == []
    (tmp_path / "sampling.csv").write_text("SMILES\nC\n")
    assert len(find_results(conf, tmp_path)) == 1
