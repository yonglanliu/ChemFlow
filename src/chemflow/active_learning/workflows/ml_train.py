"""The Chemprop configuration a round trains from.

The loop owns five things in that config — where the labels are, which targets
exist this round, where the model goes, the seed, and how many models to train —
plus the warm-start checkpoint. Everything else comes from the user's template, so
the file that actually ran is saved next to the model and nothing is hidden.
"""

from __future__ import annotations

from pathlib import Path


def _toml_set(text: str, section: str, key: str, value: str) -> str:
    """Set ``key = value`` inside ``[section]``, adding the key or the section.

    A two-line regex edit, not a TOML parser: the generated and hand-written
    configs here are flat ``key = value`` files, and round-tripping them through a
    writer would drop the comments that explain every choice.
    """
    import re

    head = re.search(rf"^\[{re.escape(section)}\]\s*$", text, flags=re.M)
    if head is None:                                   # no such section: append one
        return text.rstrip("\n") + f"\n\n[{section}]\n{key} = {value}\n"
    start = head.end()
    nxt = re.search(r"^\[", text[start:], flags=re.M)
    end = start + (nxt.start() if nxt else len(text) - start)
    block = text[start:end]
    line = re.search(rf"^{re.escape(key)}\s*=.*$", block, flags=re.M)
    if line:
        block = block[:line.start()] + f"{key} = {value}" + block[line.end():]
    else:
        block = block.rstrip("\n") + f"\n{key} = {value}\n"
    return text[:start] + block + text[end:]


# Used when no train_config template is given: enough to train, with the knobs the
# loop sets per round left where _render_train_config can find them.
_TRAIN_TOML = """\
# Chemprop regression — written by `chemflow active-learn` each round.
# Edit a copy and point train_config at it to change anything below; the loop only
# rewrites dataset_path, target_column, workdir, seed, ensemble_size and (warm
# start) transfer_checkpoint.

[BaseConfig]
task = "regression"
workdir = ""

[DatasetConfig]
dataset_path = ""
smiles_column = "smiles"
target_column = []
split_type = "scaffold_balanced"
val_fraction = 0.1
# No test split: in the loop the NEXT round's batch is an unbiased test set — it was
# scored before the answers existed — so holding compounds back only costs docking.
test_fraction = 0.0

[ChempropConfig]
message_hidden_dim = 300
depth = 3
dropout = 0.35
ffn_hidden_dim = 300
ffn_num_layers = 2
batch_norm = true
molecule_featurizers = []

[TrainingConfig]
seed = 0
pytorch_seed = 0
# auto: a GPU when the node has one, CPU otherwise. Hard-coding "gpu" made
# Lightning raise "No supported gpu backend found!" on a CPU-only driver.
accelerator = "auto"
devices = "1"
batch_size = 50
num_workers = 4
num_epochs = 150
early_stopping_patience = 15
warmup_epochs = 5
init_lr = 5e-5
max_lr = 5e-4
final_lr = 5e-5
metrics = ["rmse", "mae", "r2"]
tracking_metric = "val_loss"
ensemble_size = 1
"""


def _toml_value(value) -> str:
    """Render a Python value as TOML. Strings are quoted unless already quoted."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    text = str(value)
    if text.startswith(("[", '"')) or text in ("true", "false"):
        return text
    return f'"{text}"'


def _render_train_config(template: Path | None, out: Path, *, labels: Path,
                         targets: list[str], workdir: Path, seed: int, models: int,
                         transfer: Path | None, keep_head: bool,
                         overrides: dict | None = None) -> Path:
    """Write this round's chemprop TOML: the template plus the loop's own settings.

    The loop owns five things the user should not have to keep in sync by hand —
    where the labels are, which targets exist this round, where the model goes, the
    seed, and how many models to train — plus the warm-start checkpoint. Everything
    else comes from ``template`` untouched, except the ``overrides`` the caller asks
    for ("Section.key": value), which is how the desktop exposes epochs, dropout and
    friends without anyone writing a TOML.
    """
    text = template.read_text(encoding="utf-8") if template else _TRAIN_TOML
    for dotted, value in (overrides or {}).items():
        section, _, key = str(dotted).partition(".")
        if not key:
            raise ValueError(f"train_overrides key must be 'Section.key'; got {dotted!r}")
        text = _toml_set(text, section, key, _toml_value(value))
    text = _toml_set(text, "BaseConfig", "workdir", f'"{workdir}"')
    text = _toml_set(text, "DatasetConfig", "dataset_path", f'"{labels}"')
    text = _toml_set(text, "DatasetConfig", "target_column",
                     "[" + ", ".join(f'"{t}"' for t in targets) + "]")
    text = _toml_set(text, "TrainingConfig", "seed", str(seed))
    text = _toml_set(text, "TrainingConfig", "pytorch_seed", str(seed))
    text = _toml_set(text, "TrainingConfig", "ensemble_size", str(models))
    if transfer is not None:
        # transfer_keep_head=true -> chemprop --checkpoint (whole model, FFN head and
        # all); false -> --from-foundation (encoder only, fresh head). Keeping the head
        # is right here: it is the same targets on more data, round after round.
        text = _toml_set(text, "ChempropConfig", "transfer_checkpoint", f'"{transfer}"')
        text = _toml_set(text, "ChempropConfig", "transfer_keep_head",
                         "true" if keep_head else "false")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out


def _warm_start_checkpoint(outdir: Path, rnd: int) -> Path | None:
    """The newest previous round's best model, or None if there isn't one.

    ChemFlow's trainer writes ``<workdir>/model_<i>/best.pt`` per ensemble member;
    every member of the new round warm-starts from member 0 of the old one.
    """
    for prev in range(rnd - 1, -1, -1):
        ckpt = outdir / f"round_{prev:02d}" / "model" / "model_0" / "best.pt"
        if ckpt.is_file():
            return ckpt
    return None
