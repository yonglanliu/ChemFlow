"""AI docking & virtual screening (Boltz-2 / Chai-1 / DiffDock-L) via the ``alchemfold`` CLI.

Two modes on one page:

* **Docking** — a single ligand against the receptor. Provide the ligand as a
  SMILES string, or upload a file (SDF / .smi / CSV / .cxsmiles). Drives
  ``alchemfold dock {generate,validate,stage,run}``.
* **Virtual screening** — a ligand library sharded across a SLURM array, then
  ranked. Pick the source catalog (ZINC20 / Enamine REAL). Drives
  ``alchemfold screen {generate,validate,stage,rank}``.

A 3Dmol.js panel renders the predicted complex / binding pose. The AlchemFold
CLI runs in this (chemflow) env; each ENGINE runs in its own conda env —
``boltz``, ``chai``, ``diffdock`` — resolved per run from the config.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QButtonGroup,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from chemflow.desktop import pose_scene
from chemflow.desktop.cofold_constraints_dialog import ConstraintsDialog
from chemflow.desktop.widgets.forms import (
    NoScrollComboBox,
    NoScrollDoubleSpinBox,
    NoScrollSpinBox,
    PageHeader,
    PathField,
    action_button,
)


_MODE_DOCK = "Docking"
_MODE_SCREEN = "Virtual screening (library)"

_BUILTIN_PRESETS = {
    "docking-quick": "01:00:00",
    "docking-standard": "04:00:00",
    "docking-long": "1-00:00:00",
    "docking-xlong": "2-00:00:00",
}
_BUILTIN_GPUS = ["", "a100", "v100x", "p100", "v100", "l40", "gpuh200"]
_BUILTIN_DEFAULT_PRESET = "docking-standard"


# Human-readable labels for the binding/confidence scores Boltz-2 (and Chai-1)
# write next to each predicted complex.
_POSE_SCORE_LABELS = {
    "affinity_pred_value": "Predicted affinity (Boltz-2; lower = stronger binder)",
    "affinity_probability_binary": "Binder probability (0-1)",
    "confidence_score": "Confidence score (0-1)",
    "ptm": "pTM",
    "iptm": "ipTM (interface)",
    "plddt": "pLDDT",
    "complex_plddt": "Complex pLDDT",
    "aggregate_score": "Aggregate score (Chai-1)",
}


def _scrape_pose_scores(structure_path) -> dict[str, float]:
    """Collect numeric binding/confidence scores from JSONs beside a pose file.

    Boltz-2 writes affinity_*.json and confidence_*.json into the same
    predictions/<id>/ folder as the structure; Chai writes score files too. Scan
    that folder (and its parent) for the known numeric keys.
    """
    import json
    from pathlib import Path as _P

    start = _P(structure_path).expanduser()
    scores: dict[str, float] = {}
    seen: set = set()
    for d in (start.parent, start.parent.parent):
        if not d or d in seen or not d.is_dir():
            continue
        seen.add(d)
        for jf in sorted(d.glob("*.json")):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            for key, value in data.items():
                k = str(key).lower()
                if k in _POSE_SCORE_LABELS and isinstance(value, (int, float)) and k not in scores:
                    scores[k] = float(value)
    return scores


def _usable_gpus(values: list[str]) -> list[str]:
    """GPU types the AI engines can actually run on.

    The Boltz-2 env's PyTorch ships kernels only for compute capability >= 7.5, so "any"
    (which can land on a P100) and the old cards (p100 / v100 / v100x / ...) are left
    out. A100 comes first. Falls back to ["a100"] if the config lists nothing usable.
    """
    old = {"p100", "v100", "v100x", "v100s", "p40", "k80", "k40", "m40"}
    keep = [g for g in values if g and g.strip().lower() not in old]
    keep = ([g for g in keep if g.lower() == "a100"]
            + [g for g in keep if g.lower() != "a100"])    # A100 first, rest keep their order
    return keep or ["a100"]


def _hpc_settings() -> tuple[list[str], list[str], str]:
    """Return (preset_names, gpu_types, default_preset) for AlchemFold docking.

    Uses ``alchemfold.hpc_config`` so the desktop dropdowns match the CLI exactly,
    including the docking-tuned presets from the ``docking:`` section of
    env/hpc.yaml. Falls back to the built-ins if alchemfold isn't importable.
    """
    try:
        from alchemfold import hpc_config

        names = list(hpc_config.presets().keys())
        gpus = list(hpc_config.gpu_types())
        default = hpc_config.default_preset()
        if names:
            return names, _usable_gpus(gpus), default
    except Exception:
        pass
    return (list(_BUILTIN_PRESETS.keys()), _usable_gpus(list(_BUILTIN_GPUS)),
            _BUILTIN_DEFAULT_PRESET)


def _screening_hpc_settings() -> tuple[list[str], list[str], str]:
    """Return (preset_names, gpu_types, default_preset) for AlchemFold screening."""
    try:
        from alchemfold import hpc_config

        names = list(hpc_config.presets("screening").keys())
        if names:
            return (names, _usable_gpus(list(hpc_config.gpu_types("screening"))),
                    hpc_config.default_preset("screening"))
    except Exception:
        pass
    return ["screen-1gpu-x20"], _usable_gpus(list(_BUILTIN_GPUS)), "screen-1gpu-x20"


def _default_cache_dir() -> str:
    """A non-HOME default for the model-cache field (/data or scratch)."""
    import getpass
    import os

    for var in ("CHEMFLOW_MODEL_CACHE", "CHEMFLOW_BOLTZ_CACHE", "BOLTZ_CACHE"):
        value = os.environ.get(var)
        if value:
            return os.path.expanduser(value)
    try:
        user = os.environ.get("USER") or getpass.getuser()
    except Exception:
        user = ""
    if user:
        for base in ("/data", "/scratch", "/gpfs/data", "/vf/users"):
            candidate = os.path.join(base, user)
            if os.path.isdir(candidate):
                return os.path.join(candidate, ".alchemfold_cache")
    return ""


class CofoldScreeningPage(QWidget):
    """Docking and virtual screening with an AI engine (Boltz-2 / Chai-1 / DiffDock-L)."""

    def __init__(self, console=None, parent=None):
        super().__init__(parent)
        self._console = console
        # Put all content inside a scroll area so a short window scrolls instead of
        # squeezing every row (the page is tall: inputs + params + run + viewer).
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        content = QWidget()
        scroll.setWidget(content)
        outer.addWidget(scroll)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(34, 28, 34, 34)
        layout.setSpacing(14)
        layout.addWidget(PageHeader(
            "AI docking & screening",
            "Docking & virtual screening (Boltz-2 / Chai-1 / DiffDock-L / GNINA)",
            "Dock a single ligand, or screen a whole library on a SLURM array, with an AI "
            "engine: Boltz-2 / Chai-1 (co-folding from a sequence), DiffDock-L (fast blind "
            "docking into a receptor PDB) or GNINA (CNN-scored docking into a defined box, "
            "the fastest per ligand and the one that reports a predicted affinity). View "
            "the predicted binding pose below. Each engine runs in its own environment "
            "('boltz', 'chai', 'diffdock', 'gnina') — install them from the Environments "
            "page."))

        # Two columns: form controls on the left, results + PyMOL controls on the right,
        # so the page uses the width instead of growing very tall.
        cols = QHBoxLayout()
        cols.setSpacing(24)
        left_w = QWidget()
        left = QVBoxLayout(left_w)
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(12)
        left_w.setMinimumWidth(480)
        right_w = QWidget()
        right = QVBoxLayout(right_w)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(10)
        right_w.setMinimumWidth(420)
        cols.addWidget(left_w, 5)
        cols.addWidget(right_w, 4)
        layout.addLayout(cols, 1)

        # --- Mode + engine, then config on its own row -------------------
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(QLabel("Mode:"))
        self.mode = NoScrollComboBox()
        self.mode.addItems([_MODE_DOCK, _MODE_SCREEN])
        self.mode.setToolTip("Docking: one ligand. Virtual screening: a sharded library.")
        row.addWidget(self.mode, 1)
        row.addWidget(QLabel("Engine:"))
        self.engine = NoScrollComboBox()
        # Display the model names; the CLI still gets boltz / chai / diffdock / gnina.
        for label, value in (("Boltz-2", "boltz"), ("Chai-1", "chai"),
                             ("DiffDock-L", "diffdock"), ("GNINA", "gnina")):
            self.engine.addItem(label, value)
        self.engine.setToolTip(
            "Boltz-2 / Chai-1: co-folding from sequence (slower, Boltz-2 can predict affinity). "
            "DiffDock-L: fast blind docking into a receptor PDB (own env — install it on the "
            "Environments page; gives a pose confidence, no affinity). "
            "GNINA: CNN-scored docking into a BOX in a receptor PDB — much faster per ligand "
            "and reports a predicted affinity (CNNaffinity), but you must define the site "
            "(pocket residues, or a reference ligand).")
        self.engine.setMinimumWidth(110)
        row.addWidget(self.engine)
        left.addLayout(row)

        # Docking: pick the config file. Screening: pick a base working directory; the
        # config is generated INSIDE the job folder: <workdir>/<job name>/screen.yaml.
        self._cfg_box = QWidget()
        cfg_row = QHBoxLayout(self._cfg_box)
        cfg_row.setContentsMargins(0, 0, 0, 0)
        cfg_row.addWidget(QLabel("Config:"))
        self.config = PathField("docking.yaml",
                                mode="save", save_filter="YAML (*.yaml *.yml)")
        self.config.setText("docking.yaml")
        cfg_row.addWidget(self.config, 1)
        left.addWidget(self._cfg_box)

        self._workdir_box = QWidget()
        wd_col = QVBoxLayout(self._workdir_box)
        wd_col.setContentsMargins(0, 0, 0, 0)
        wd_col.setSpacing(3)
        wd_row = QHBoxLayout()
        wd_row.addWidget(QLabel("Working dir:"))
        self.workdir_field = PathField(
            "base folder — the job folder <working dir>/<job name>/ is created inside it",
            mode="directory")
        self.workdir_field.setText(str(Path.cwd()))
        wd_row.addWidget(self.workdir_field, 1)
        wd_col.addLayout(wd_row)
        self._cfg_hint = QLabel()
        self._cfg_hint.setObjectName("Muted")
        self._cfg_hint.setWordWrap(True)
        wd_col.addWidget(self._cfg_hint)
        left.addWidget(self._workdir_box)

        # Job name → output directory: predictions land in <workdir>/<jobname>/.
        # Docking: predictions in <workdir>/<jobname>/. Screening: EVERYTHING (split
        # library shards, SLURM scripts, poses, results, ranking) in <workdir>/<jobname>/.
        self._job_box = QWidget()
        job_row = QHBoxLayout(self._job_box)
        job_row.setContentsMargins(0, 0, 0, 0)
        job_row.addWidget(QLabel("Job name:"))
        self.jobname = QLineEdit("dock_run")
        self.jobname.setPlaceholderText("job name, e.g. trpv1_cap1")
        self.jobname.setToolTip(
            "EVERYTHING for this run is written to <working dir>/<job name>/: the config, engine "
            "inputs, SLURM scripts, logs and predictions (for a screen also the split library "
            "shards, poses/, results and ranking.csv). Use a distinct name per run.")
        job_row.addWidget(self.jobname, 1)
        left.addWidget(self._job_box)

        # Separator between the job name and the receptor sequence source.
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setFrameShadow(QFrame.Sunken)
        left.addWidget(sep)

        # --- Receptor sequence (shared) ---------------------------------
        # One source of truth, three numbered ways to supply it. Pick one (radio);
        # only that row's input is enabled. Option 1 reads the sequence from a protein
        # PDB and can pass the same file on as the receptor template (so input and
        # template are the same construct).
        self._seq_box = QWidget()
        self._seq_label = self._seq_box     # engine switch hides/shows the whole block
        seq_v = QVBoxLayout(self._seq_box)
        seq_v.setContentsMargins(0, 0, 0, 0)
        seq_v.setSpacing(6)
        seq_v.addWidget(QLabel("Receptor source (choose one):"))
        self._seq_group = QButtonGroup(self)
        self._seq_radios = []
        for n, title in enumerate(["1. Protein PDB", "2. Paste sequence", "3. FASTA file"]):
            radio = QRadioButton(title)
            self._seq_group.addButton(radio, n)
            self._seq_radios.append(radio)
        self._seq_radios[0].setChecked(True)

        seq_v.addWidget(self._seq_radios[0])
        self._seqpdb_box = QWidget()
        seqpdb_col = QVBoxLayout(self._seqpdb_box)
        seqpdb_col.setContentsMargins(0, 0, 0, 0)
        seqpdb_col.setSpacing(4)
        seqpdb_row = QHBoxLayout()
        self.seq_pdb = PathField(
            "protein structure (.pdb / .cif) — the sequence is read from it", mode="file")
        seqpdb_row.addWidget(self.seq_pdb, 1)
        seqpdb_row.addWidget(QLabel("Chains:"))
        self.seq_pdb_chains = QLineEdit()
        self.seq_pdb_chains.setFixedWidth(80)
        self.seq_pdb_chains.setPlaceholderText("all")
        self.seq_pdb_chains.setToolTip(
            "Protein chain(s) of the file to use, comma-separated. Blank = all.")
        seqpdb_row.addWidget(self.seq_pdb_chains)
        seqpdb_col.addLayout(seqpdb_row)
        self.seq_pdb_as_template = QCheckBox(
            "Also use this PDB as the receptor template (Boltz-2; force/threshold in "
            "Constraints…)")
        self.seq_pdb_as_template.setToolTip(
            "Passes this same structure to the receptor template so input and template are "
            "the same construct. A longer input would leave the extra residues free to adopt "
            "Boltz's preferred state.")
        self.seq_pdb_as_template.setChecked(True)   # default: input and template = same construct
        seqpdb_col.addWidget(self.seq_pdb_as_template)
        seq_v.addWidget(self._seqpdb_box)

        seq_v.addWidget(self._seq_radios[1])
        self.sequence = QPlainTextEdit()
        self.sequence.setPlaceholderText(
            "MKT… (one-letter sequence). For multiple chains, paste FASTA (>chainA … "
            ">chainB …) or separate sequences with a blank line.")
        self.sequence.setFixedHeight(70)
        seq_v.addWidget(self.sequence)

        seq_v.addWidget(self._seq_radios[2])
        self.sequence_file = PathField(
            "FASTA / .fa / .fasta (each record is a chain A, B, …)", mode="file")
        self.sequence_file.setToolTip(
            "Read the receptor sequence(s) from a FASTA file. Multiple records become "
            "separate protein chains (A, B, C, …) for multi-chain / complex prediction.")
        seq_v.addWidget(self.sequence_file)
        left.addWidget(self._seq_box)
        self._seq_group.idToggled.connect(lambda *_: self._refresh_seq_source())
        # All three inputs stay usable; touching one selects its option (so a click,
        # typing or Browse never silently does nothing).
        self.seq_pdb.edit.textChanged.connect(lambda *_: self._select_seq_source(0))
        self.sequence.textChanged.connect(lambda: self._select_seq_source(1))
        self.sequence_file.edit.textChanged.connect(lambda *_: self._select_seq_source(2))
        self.sequence.installEventFilter(self)
        self.sequence_file.edit.installEventFilter(self)
        self.seq_pdb.edit.installEventFilter(self)
        for index, widget in enumerate((self.seq_pdb, self.sequence, self.sequence_file)):
            for button in widget.findChildren(QPushButton):   # Browse buttons
                button.pressed.connect(lambda i=index: self._select_seq_source(i))
        self._refresh_seq_source()

        # --- Constraints (own window — the page is dense enough) ----------
        # Binding pocket, receptor template, contact restraints and covalent
        # bonds all live in ConstraintsDialog; the page shows only a button and
        # a one-line summary of what is switched on. Part of the receptor section;
        # docking mode only (hidden for screening and for DiffDock).
        self._constraints_box = QWidget()
        cons_row = QHBoxLayout(self._constraints_box)
        cons_row.setContentsMargins(0, 0, 0, 0)
        self._constraints = ConstraintsDialog(self)
        self.constraints_button = action_button("Constraints")
        self.constraints_button.setToolTip(
            "Optional ways to steer the prediction: binding pocket, receptor template, "
            "pairwise contact restraints and covalent bonds.")
        self.constraints_button.clicked.connect(self._open_constraints)
        cons_row.addWidget(self.constraints_button)
        self.constraints_summary = QLabel("")
        self.constraints_summary.setObjectName("Muted")
        self.constraints_summary.setWordWrap(True)
        cons_row.addWidget(self.constraints_summary, 1)
        left.addWidget(self._constraints_box)

        # Separator between the receptor section and what follows (ligand input).
        # Hidden together with the sequence block for DiffDock.
        self._seq_sep = QFrame()
        self._seq_sep.setFrameShape(QFrame.HLine)
        self._seq_sep.setFrameShadow(QFrame.Sunken)
        left.addWidget(self._seq_sep)

        # --- DiffDock receptor structure (engine: diffdock) --------------
        self._receptor_box = QWidget()
        rec_row = QHBoxLayout(self._receptor_box)
        rec_row.setContentsMargins(0, 0, 0, 0)
        rec_row.addWidget(QLabel("Receptor PDB:"))
        self.receptor_pdb = PathField(
            "receptor structure (.pdb) — DiffDock docks every ligand into this one structure",
            mode="file")
        rec_row.addWidget(self.receptor_pdb, 1)
        left.addWidget(self._receptor_box)
        self._dd_status = QLabel()
        self._dd_status.setObjectName("Muted")
        self._dd_status.setWordWrap(True)
        left.addWidget(self._dd_status)

        # --- Docking-only inputs ----------------------------------------
        self._dock_box = QWidget()
        dock_layout = QVBoxLayout(self._dock_box)
        dock_layout.setContentsMargins(0, 0, 0, 0)
        dock_layout.setSpacing(8)
        # Ligand source lives in its own container so it can be hidden wholesale when
        # GNINA is rescoring existing poses (then the pose file is the ligand input).
        self._lig_source_box = QWidget()
        lig_layout = QVBoxLayout(self._lig_source_box)
        lig_layout.setContentsMargins(0, 0, 0, 0)
        lig_layout.setSpacing(8)
        lig_layout.addWidget(QLabel("Ligand source (choose one):"))
        self._lig_group = QButtonGroup(self)
        self._lig_radios = []
        for n, title in enumerate(["1. SMILES", "2. Ligand file"]):
            radio = QRadioButton(title)
            self._lig_group.addButton(radio, n)
            self._lig_radios.append(radio)
        self._lig_radios[0].setChecked(True)

        lig_layout.addWidget(self._lig_radios[0])
        self.smiles = QLineEdit()
        self.smiles.setPlaceholderText("e.g. CC(=O)Oc1ccccc1C(=O)O")
        lig_layout.addWidget(self.smiles)

        lig_layout.addWidget(self._lig_radios[1])
        self.ligand_file = PathField("SDF / .smi / .csv / .cxsmiles (multiple ligands allowed)",
                                     mode="file")
        lig_layout.addWidget(self.ligand_file)
        dock_layout.addWidget(self._lig_source_box)

        # Touching an input selects its option (same behaviour as the receptor source).
        self.smiles.textChanged.connect(lambda *_: self._select_lig_source(0))
        self.ligand_file.edit.textChanged.connect(lambda *_: self._select_lig_source(1))
        self.smiles.installEventFilter(self)
        self.ligand_file.edit.installEventFilter(self)
        for button in self.ligand_file.findChildren(QPushButton):
            button.pressed.connect(lambda: self._select_lig_source(1))
        self._lig_group.idToggled.connect(lambda *_: self._refresh_lig_source())
        self._refresh_lig_source()

        # Separator after the ligand section (inside the docking-only block).
        lig_sep = QFrame()
        lig_sep.setFrameShape(QFrame.HLine)
        lig_sep.setFrameShadow(QFrame.Sunken)
        dock_layout.addWidget(lig_sep)

        # Engine parameters (Boltz-2 / Chai-1).
        dock_layout.addWidget(QLabel("Model settings:"))
        self._param_box = QWidget()   # Boltz / Chai: poses, recycles, sampling steps
        param_row = QHBoxLayout(self._param_box)
        param_row.setContentsMargins(0, 0, 0, 0)
        param_row.addWidget(QLabel("Poses:"))
        self.diffusion_samples = NoScrollSpinBox()
        self.diffusion_samples.setRange(1, 100)
        self.diffusion_samples.setValue(1)
        self.diffusion_samples.setToolTip("diffusion_samples (Chai: --num-diffn-samples)")
        self.diffusion_samples.setMinimumWidth(70)
        param_row.addWidget(self.diffusion_samples)
        self._lbl_recycles = QLabel("Recycles:")
        param_row.addWidget(self._lbl_recycles)
        self.recycling_steps = NoScrollSpinBox()
        self.recycling_steps.setRange(1, 50)
        self.recycling_steps.setValue(3)
        self.recycling_steps.setToolTip("recycling_steps (Chai: --num-trunk-recycles)")
        self.recycling_steps.setMinimumWidth(70)
        param_row.addWidget(self.recycling_steps)
        self._lbl_sampling = QLabel("Sampling:")
        param_row.addWidget(self._lbl_sampling)
        self.sampling_steps = NoScrollSpinBox()
        self.sampling_steps.setRange(1, 2000)
        self.sampling_steps.setValue(200)
        self.sampling_steps.setToolTip("sampling_steps (Boltz-2 only)")
        self.sampling_steps.setMinimumWidth(80)
        param_row.addWidget(self.sampling_steps)
        param_row.addStretch()
        dock_layout.addWidget(self._param_box)

        # DiffDock-L parameters (shown only for engine diffdock).
        self._dd_params_box = QWidget()
        ddp = QHBoxLayout(self._dd_params_box)
        ddp.setContentsMargins(0, 0, 0, 0)
        ddp.addWidget(QLabel("DiffDock poses per ligand:"))
        self.dd_poses = NoScrollSpinBox()
        self.dd_poses.setRange(1, 100)
        self.dd_poses.setValue(10)
        self.dd_poses.setMinimumWidth(70)
        self.dd_poses.setToolTip(
            "Poses DiffDock samples for the ligand; the best by confidence is kept (default 10). "
            "More poses = slower but a better top pose.")
        ddp.addWidget(self.dd_poses)
        ddp.addWidget(QLabel("Denoising steps:"))
        self.dd_steps = NoScrollSpinBox()
        self.dd_steps.setRange(1, 200)
        self.dd_steps.setValue(20)
        self.dd_steps.setMinimumWidth(70)
        self.dd_steps.setToolTip(
            "Reverse-diffusion (denoising) steps per pose (default 20; DiffDock performs one fewer, "
            "the last is noise-free). Fewer = faster, roughly linearly, with a small accuracy cost.")
        ddp.addWidget(self.dd_steps)
        ddp.addWidget(QLabel("Batch size:"))
        self.dd_batch = NoScrollSpinBox()
        self.dd_batch.setRange(1, 512)
        self.dd_batch.setValue(10)
        self.dd_batch.setMinimumWidth(70)
        self.dd_batch.setToolTip("GPU batch over the poses of ONE ligand (DiffDock default 10). DiffDock always docks ligands one after another, so this does NOT speed up a library; it only matters when poses per ligand exceed it (e.g. 40 poses at batch 10 = 4 GPU passes; batch 40 = 1 pass, more GPU memory).")
        ddp.addWidget(self.dd_batch)
        self.dd_traj = QCheckBox("Save diffusion trajectory")
        self.dd_traj.setToolTip(
            "Also save how each pose was built: rank<k>_reverseprocess.pdb in the predictions "
            "folder — a multi-frame PDB (one frame per denoising step, ligand only). Open it "
            "together with the receptor PDB in PyMOL / VMD / ChimeraX to watch the docking.")
        ddp.addWidget(self.dd_traj)
        ddp.addStretch()
        dock_layout.addWidget(self._dd_params_box)

        # GNINA parameters (shown only for engine gnina). Two rows: the BOX, then the
        # search/CNN settings — the box is the part a run cannot start without.
        self._gnina_params_box = QWidget()
        gnina_layout = QVBoxLayout(self._gnina_params_box)
        gnina_layout.setContentsMargins(0, 0, 0, 0)
        gnina_layout.setSpacing(6)

        # Mode first: it decides whether this is a docking run (box + search) or a
        # rescoring run (existing poses, no box, no search).
        self._gnina_mode_row = QWidget()
        mode_row = QHBoxLayout(self._gnina_mode_row)
        mode_row.setContentsMargins(0, 0, 0, 0)
        mode_row.addWidget(QLabel("GNINA mode:"))
        self.gnina_mode = NoScrollComboBox()
        for label, value in (("Dock (search in a box)", "dock"),
                             ("Rescore: minimize then score", "minimize"),
                             ("Rescore: score pose as-is", "score")):
            self.gnina_mode.addItem(label, value)
        self.gnina_mode.setToolTip(
            "Dock: full Monte-Carlo search inside a box — needs a site.\n"
            "Rescore (minimize): briefly relaxes each pose, then scores it. Use this for "
            "poses from Boltz-2 / Chai-1 / DiffDock — they come from a neural network, not "
            "a force field, so small clashes make a raw score look far worse than the "
            "binding mode deserves.\n"
            "Rescore (score as-is): no atom moves at all. Use for crystal poses or output "
            "from another force-field docking run. Seconds per pose; no box needed.")
        self.gnina_mode.setMinimumWidth(210)
        mode_row.addWidget(self.gnina_mode)
        mode_row.addStretch()
        gnina_layout.addWidget(self._gnina_mode_row)

        # Pose input — only for the two rescoring modes. Two accepted shapes.
        self._gnina_poses_box = QWidget()
        poses_outer = QVBoxLayout(self._gnina_poses_box)
        poses_outer.setContentsMargins(0, 0, 0, 0)
        poses_outer.setSpacing(6)

        src_row = QHBoxLayout()
        src_row.addWidget(QLabel("Rescore input:"))
        self.gnina_input_mode = NoScrollComboBox()
        for label, value in (("Receptor + ligand/pose file", "pv"),
                             ("Complex PDB (split by ligand resname)", "complex")):
            self.gnina_input_mode.addItem(label, value)
        self.gnina_input_mode.setToolTip(
            "Receptor + pose file: the usual shape — the receptor above, plus an .sdf of "
            "one or many poses.\n"
            "Complex PDB: one file holding receptor AND ligand together. Name the ligand "
            "residue and ChemFlow splits it into a receptor and a ligand for you.")
        self.gnina_input_mode.setMinimumWidth(250)
        src_row.addWidget(self.gnina_input_mode)
        src_row.addStretch()
        poses_outer.addLayout(src_row)

        # (1) pv shape: a separate pose file.
        self._gnina_pv_row = QWidget()
        pv_row = QHBoxLayout(self._gnina_pv_row)
        pv_row.setContentsMargins(0, 0, 0, 0)
        pv_row.addWidget(QLabel("Poses to rescore:"))
        self.gnina_poses = PathField(
            "3D pose file (.sdf/.mol2/.pdb/.pdbqt) — e.g. poses/ from a Boltz, Chai or "
            "DiffDock run", mode="file")
        self.gnina_poses.setToolTip(
            "The poses GNINA will score, with the receptor taken from the Receptor PDB "
            "field above. SMILES cannot be used — they carry no coordinates.")
        pv_row.addWidget(self.gnina_poses, 1)
        poses_outer.addWidget(self._gnina_pv_row)

        # (2) complex shape: one PDB + the ligand's residue name.
        self._gnina_complex_box = QWidget()
        cx = QVBoxLayout(self._gnina_complex_box)
        cx.setContentsMargins(0, 0, 0, 0)
        cx.setSpacing(6)
        cx_row = QHBoxLayout()
        cx_row.addWidget(QLabel("Complex PDB:"))
        self.gnina_complex = PathField(
            "one PDB holding receptor + ligand (e.g. a crystal or docked complex)",
            mode="file")
        self.gnina_complex.setToolTip(
            "A single structure with both partners. ChemFlow writes receptor.pdb and "
            "ligand.sdf next to the run and hands those to GNINA. Waters are dropped "
            "from the receptor; other hetero groups (ions, cofactors) are kept.")
        cx_row.addWidget(self.gnina_complex, 1)
        cx_row.addWidget(QLabel("Ligand resname:"))
        self.gnina_resname = QLineEdit()
        self.gnina_resname.setPlaceholderText("LIG")
        self.gnina_resname.setMaximumWidth(90)
        self.gnina_resname.setToolTip(
            "Residue name of the ligand inside that PDB (column 18-20), e.g. LIG or 8HW. "
            "If it is wrong, the error lists the hetero residues the file actually "
            "contains.")
        cx_row.addWidget(self.gnina_resname)
        self.gnina_chain = QLineEdit()
        self.gnina_chain.setPlaceholderText("chain")
        self.gnina_chain.setMaximumWidth(70)
        self.gnina_chain.setToolTip(
            "Optional: only needed when that resname appears in more than one chain.")
        cx_row.addWidget(self.gnina_chain)
        cx.addLayout(cx_row)
        tpl_row = QHBoxLayout()
        tpl_row.addWidget(QLabel("Ligand SMILES (bond orders):"))
        self.gnina_template = QLineEdit()
        self.gnina_template.setPlaceholderText(
            "recommended — a PDB stores no bond orders, e.g. CC(=O)Oc1ccccc1C(=O)O")
        self.gnina_template.setToolTip(
            "A PDB has no bond orders, so they have to be guessed from geometry — and "
            "aromaticity and formal charges feed GNINA's atom typing and its CNN. Giving "
            "the ligand's SMILES restores them exactly. It must match the ligand's heavy "
            "atoms.")
        tpl_row.addWidget(self.gnina_template, 1)
        self.gnina_keep_waters = QCheckBox("Keep waters")
        self.gnina_keep_waters.setToolTip(
            "Keep HOH in the receptor half. Off by default — GNINA treats them as "
            "receptor atoms, which is rarely what you want when rescoring.")
        tpl_row.addWidget(self.gnina_keep_waters)
        cx.addLayout(tpl_row)
        poses_outer.addWidget(self._gnina_complex_box)
        gnina_layout.addWidget(self._gnina_poses_box)

        self._gnina_box_row = QWidget()
        box_row = QHBoxLayout(self._gnina_box_row)
        box_row.setContentsMargins(0, 0, 0, 0)
        box_row.addWidget(QLabel("Box from reference ligand:"))
        self.gnina_autobox = PathField(
            "crystal/reference ligand (.sdf/.mol2/.pdb) marking the site — or leave empty "
            "and set pocket residues under 'Constraints'", mode="file")
        self.gnina_autobox.setToolTip(
            "GNINA searches inside a box, not the whole protein. The easiest way to define "
            "it is a ligand already bound in the site: the box is its bounding box plus the "
            "padding below. Alternatives: pocket residues (Constraints window) or "
            "'Dock whole receptor'.")
        box_row.addWidget(self.gnina_autobox, 1)
        box_row.addWidget(QLabel("Padding A:"))
        self.gnina_autobox_add = NoScrollDoubleSpinBox()
        self.gnina_autobox_add.setRange(0.0, 50.0)
        self.gnina_autobox_add.setSingleStep(1.0)
        self.gnina_autobox_add.setValue(4.0)
        self.gnina_autobox_add.setMaximumWidth(80)
        self.gnina_autobox_add.setToolTip(
            "Angstrom added on every side of the reference ligand's bounding box "
            "(GNINA default 4). A bigger box costs little speed but loosens the search.")
        box_row.addWidget(self.gnina_autobox_add)
        self.gnina_whole = QCheckBox("Dock whole receptor")
        self.gnina_whole.setToolTip(
            "Blind docking over the entire protein. Much slower and markedly less accurate "
            "than a defined site — use it only when you do not know where the ligand binds.")
        box_row.addWidget(self.gnina_whole)
        gnina_layout.addWidget(self._gnina_box_row)

        self._gnina_search_row = QWidget()
        search_row = QHBoxLayout(self._gnina_search_row)
        search_row.setContentsMargins(0, 0, 0, 0)
        search_row.addWidget(QLabel("Exhaustiveness:"))
        self.gnina_exhaustiveness = NoScrollSpinBox()
        self.gnina_exhaustiveness.setRange(1, 512)
        self.gnina_exhaustiveness.setValue(8)
        self.gnina_exhaustiveness.setMaximumWidth(80)
        self.gnina_exhaustiveness.setToolTip(
            "Independent Monte-Carlo chains (GNINA default 8). 16-32 searches harder at "
            "roughly linear cost; for a whole-receptor box, 64 is more realistic.")
        search_row.addWidget(self.gnina_exhaustiveness)
        search_row.addWidget(QLabel("Poses:"))
        self.gnina_num_modes = NoScrollSpinBox()
        self.gnina_num_modes.setRange(1, 100)
        self.gnina_num_modes.setValue(9)
        self.gnina_num_modes.setMaximumWidth(70)
        self.gnina_num_modes.setToolTip("Poses reported per ligand (GNINA default 9).")
        search_row.addWidget(self.gnina_num_modes)
        search_row.addWidget(QLabel("Scoring:"))
        self.gnina_scoring = NoScrollComboBox()
        self.gnina_scoring.addItems(["default", "vina", "vinardo", "ad4_scoring",
                                     "dkoes_scoring"])
        self.gnina_scoring.setToolTip(
            "The empirical function driving the search, before any CNN step. "
            "'default' is the Vina function; Vinardo is a re-tuned alternative.")
        search_row.addWidget(self.gnina_scoring)
        search_row.addStretch()
        gnina_layout.addWidget(self._gnina_search_row)

        cnn_row = QHBoxLayout()
        cnn_row.addWidget(QLabel("CNN scoring:"))
        self.gnina_cnn_scoring = NoScrollComboBox()
        self.gnina_cnn_scoring.addItems(["none", "rescore", "refinement", "metrorescore",
                                         "metrorefine", "all"])
        self.gnina_cnn_scoring.setCurrentText("rescore")
        self.gnina_cnn_scoring.setToolTip(
            "Where the neural network enters the pipeline — this is GNINA's whole point, "
            "and the main speed dial:\n"
            "  none       empirical only (fastest; effectively smina/Vina)\n"
            "  rescore    CNN re-ranks the final poses (default; best speed/accuracy)\n"
            "  refinement CNN also minimises poses after the search (~10x slower)\n"
            "  metrorescore / metrorefine  the above plus Metropolis sampling\n"
            "  all        CNN throughout the search (~1000x slower; not recommended)")
        cnn_row.addWidget(self.gnina_cnn_scoring)
        cnn_row.addWidget(QLabel("CNN model:"))
        self.gnina_cnn = NoScrollComboBox()
        self.gnina_cnn.setEditable(True)
        self.gnina_cnn.addItems(["", "fast", "default1.0", "dense", "dense_ensemble",
                                 "crossdock_default2018", "crossdock_default2018_ensemble",
                                 "general_default2018", "redock_default2018"])
        self.gnina_cnn.setToolTip(
            "Blank = the GNINA 1.3 default ensemble (3 models, balanced). 'fast' trades "
            "accuracy for throughput on very large libraries; 'default1.0' is the GNINA 1.0 "
            "ensemble. You can also type the name of any built-in model.")
        self.gnina_cnn.setMinimumWidth(170)
        cnn_row.addWidget(self.gnina_cnn)
        cnn_row.addWidget(QLabel("Rank poses by:"))
        self.gnina_sort = NoScrollComboBox()
        self.gnina_sort.addItems(["CNNscore", "CNNaffinity", "Energy"])
        self.gnina_sort.setToolTip(
            "Orders the pose pool BEFORE the redundancy filter and the pose cutoff, so it "
            "changes which poses survive, not just their order.\n"
            "  CNNscore    is this pose geometrically right? (GNINA default)\n"
            "  CNNaffinity how tightly does it bind? — better for ranking COMPOUNDS\n"
            "  Energy      the empirical score")
        cnn_row.addWidget(self.gnina_sort)
        cnn_row.addStretch()
        gnina_layout.addLayout(cnn_row)

        hw_row = QHBoxLayout()
        self.gnina_no_gpu = QCheckBox("CPU only")
        self.gnina_no_gpu.setToolTip(
            "Force the CPU. GNINA's search runs fine on CPU; it is the CNN scoring that is "
            "slow there, so pair this with CNN scoring 'none' for large CPU runs.")
        hw_row.addWidget(self.gnina_no_gpu)
        hw_row.addWidget(QLabel("CPU threads:"))
        self.gnina_cpu = NoScrollSpinBox()
        self.gnina_cpu.setRange(0, 256)
        self.gnina_cpu.setValue(0)
        self.gnina_cpu.setSpecialValueText("auto")
        self.gnina_cpu.setMaximumWidth(80)
        self.gnina_cpu.setToolTip("Threads for the search (0 = let GNINA decide).")
        hw_row.addWidget(self.gnina_cpu)
        hw_row.addWidget(QLabel("Extra flags:"))
        self.gnina_extra = QLineEdit()
        self.gnina_extra.setPlaceholderText("e.g. --flexdist 3.5  (appended verbatim)")
        self.gnina_extra.setToolTip(
            "Passed straight to gnina. GNINA has ~150 options; anything not exposed here "
            "(flexible residues, covalent docking, custom models) can go in this box.")
        hw_row.addWidget(self.gnina_extra, 1)
        gnina_layout.addLayout(hw_row)
        dock_layout.addWidget(self._gnina_params_box)

        # Toggles on their own row so they don't get clipped in a narrow column.
        self._opts_box = QWidget()   # MSA server / kernels / affinity — Boltz-Chai options
        opts_row = QHBoxLayout(self._opts_box)
        opts_row.setContentsMargins(0, 0, 0, 0)
        self.use_msa_server = QCheckBox("Use MSA server")
        self.use_msa_server.setChecked(True)
        self.use_msa_server.setToolTip("Compute MSAs via the model's server (needs internet; "
                                       "uncheck on offline compute nodes).")
        opts_row.addWidget(self.use_msa_server)
        self.use_kernels = QCheckBox("Use Boltz-2 GPU kernels")
        self.use_kernels.setChecked(True)
        self.use_kernels.setToolTip(
            "Boltz-2 only: use the optimized cuequivariance/trifast triangle kernels. "
            "Faster and lighter on memory for big complexes (triangle attention is the "
            "bottleneck). OFF by default (pure-PyTorch path — works everywhere). They "
            "conflict with chai's torch<2.7 pin, so Boltz-2 has its OWN env: "
            "install it from Environments -> 'Boltz-2 — co-folding / docking' "
            "(chemflow boltz-env install).")
        opts_row.addWidget(self.use_kernels)
        self._boltz_env_label = QLabel("engine env:")
        self.boltz_env = QLineEdit("boltz")
        self.boltz_env.setMaximumWidth(110)
        self.boltz_env.setToolTip(
            "Conda env holding the selected engine — one env per engine now: "
            "'boltz' (Environments -> Boltz-2), 'chai' (-> Chai-1), 'diffdock' "
            "(-> DiffDock-L). The generated config gets that env's executable as "
            "boltz_command / chai_command, so nothing needs activating. Leave as "
            "the default unless you named the env differently.")
        opts_row.addWidget(self._boltz_env_label)
        opts_row.addWidget(self.boltz_env)
        self.use_kernels.toggled.connect(self._on_kernels_toggled)
        self.predict_affinity = QCheckBox("Predict affinity")
        self.predict_affinity.setToolTip(
            "Boltz-2 only: predict binding affinity. The pose panel then shows "
            "affinity_pred_value plus pIC50 (= 6 - value) and IC50. Chai-1 has no affinity head.")
        opts_row.addWidget(self.predict_affinity)
        opts_row.addStretch()
        dock_layout.addWidget(self._opts_box)

        # Model/CCD weights cache (avoids the HOME disk quota on HPC).
        self._cache_box = QWidget()  # Boltz/Chai weights cache (DiffDock keeps its own, in its repo)
        cache_row = QHBoxLayout(self._cache_box)
        cache_row.setContentsMargins(0, 0, 0, 0)
        cache_row.addWidget(QLabel("Model cache:"))
        self.cache_dir = PathField("weights/CCD cache dir, e.g. /data/<user>/.alchemfold_cache "
                                   "(optional; avoids HOME quota)", mode="directory")
        self.cache_dir.setText(_default_cache_dir())
        cache_row.addWidget(self.cache_dir, 1)
        dock_layout.addWidget(self._cache_box)

        # Separator after the model settings, then a title for the run section below.
        model_sep = QFrame()
        model_sep.setFrameShape(QFrame.HLine)
        model_sep.setFrameShadow(QFrame.Sunken)
        dock_layout.addWidget(model_sep)
        dock_layout.addWidget(QLabel("Run settings:"))

        # Run target: localhost (interactive) vs an HPC SLURM job with presets.
        preset_names, gpu_values, default_preset = _hpc_settings()
        self._gpu_values = gpu_values
        rt_row = QHBoxLayout()
        rt_row.addWidget(QLabel("Host:"))
        self.run_on = NoScrollComboBox()
        self.run_on.addItems(["localhost", "HPC (SLURM)"])
        self.run_on.setToolTip("localhost: run now (the engine runs in its own env). "
                               "HPC: write a SLURM submit script and sbatch it.")
        self.run_on.setMinimumWidth(130)
        rt_row.addWidget(self.run_on)
        rt_row.addWidget(QLabel("Preset:"))
        self.hpc_preset = NoScrollComboBox()
        self.hpc_preset.addItems(preset_names)
        if default_preset in preset_names:
            self.hpc_preset.setCurrentIndex(preset_names.index(default_preset))
        self.hpc_preset.setToolTip("Docking walltime preset (edit the docking section of env/hpc.yaml to customize).")
        self.hpc_preset.setMinimumWidth(180)
        rt_row.addWidget(self.hpc_preset, 1)
        rt_row.addWidget(QLabel("GPU:"))
        self.gpu_type = NoScrollComboBox()
        self.gpu_type.addItems(list(gpu_values))
        self.gpu_type.setToolTip("GPU type for --gres. Only cards the AI engines' PyTorch "
                                 "supports (compute capability >= 7.5): P100/V100 and "
                                 "\"any\" are left out on purpose.")
        self.gpu_type.setMinimumWidth(90)
        rt_row.addWidget(self.gpu_type)
        rt_row.addStretch()
        dock_layout.addLayout(rt_row)
        self._dock_preset_names = list(preset_names)
        self._dock_default_preset = default_preset

        self._cpu_warn = QLabel(
            "⚠ AI docking (Boltz-2 / Chai-1 / DiffDock) is GPU-bound. On localhost without a GPU "
            "it is only practical for tiny smoke tests — use HPC for real jobs.")
        self._cpu_warn.setObjectName("Muted")
        self._cpu_warn.setWordWrap(True)
        dock_layout.addWidget(self._cpu_warn)

        left.addWidget(self._dock_box)

        # --- Screening-only inputs --------------------------------------
        self._screen_box = QWidget()
        screen_layout = QVBoxLayout(self._screen_box)
        screen_layout.setContentsMargins(0, 0, 0, 0)
        screen_layout.setSpacing(10)

        def _heading(text: str) -> QLabel:
            lab = QLabel(text)
            lab.setObjectName("Muted")
            return lab

        def _field(label: str, widget) -> QVBoxLayout:
            """A label stacked above its widget (compact, no side-by-side crowding)."""
            col = QVBoxLayout()
            col.setSpacing(3)
            col.addWidget(QLabel(label))
            col.addWidget(widget)
            return col

        # ---- Library ----
        screen_layout.addWidget(_heading("LIBRARY"))
        self.library = NoScrollComboBox()
        self.library.addItems(["enamine_real", "zinc20", "custom"])
        self.library.setToolTip(
            "enamine_real / zinc20: the established catalogs under ChemFlow/screen_db/ "
            "(selected automatically). custom: browse your own .smi / .csv / .cxsmiles files.")
        self.library_info = QLabel()
        self.library_info.setObjectName("Muted")
        self.library_info.setWordWrap(True)
        lib_row = QHBoxLayout()
        lib_row.setSpacing(12)
        lib_row.addLayout(_field("Catalog", self.library))
        info_col = QVBoxLayout()
        info_col.addStretch()
        info_col.addWidget(self.library_info)
        lib_row.addLayout(info_col, 1)
        screen_layout.addLayout(lib_row)

        self.ligand_files = QLineEdit()
        self.ligand_files.setPlaceholderText("optional — browse your own library files")
        self._btn_browse_lib = action_button("Browse…")
        self._btn_browse_lib.clicked.connect(self._browse_ligand_files)
        files_row = QHBoxLayout()
        files_row.addLayout(_field("Ligand files (.smi / .csv / .cxsmiles, .bz2/.gz ok)",
                                   self.ligand_files), 1)
        browse_col = QVBoxLayout()
        browse_col.addStretch()
        browse_col.addWidget(self._btn_browse_lib)
        files_row.addLayout(browse_col)
        screen_layout.addLayout(files_row)

        self.max_ligands = NoScrollSpinBox()
        self.max_ligands.setRange(0, 100_000_000)
        self.max_ligands.setValue(10000)
        self.max_ligands.setSingleStep(1000)
        self.max_ligands.setMinimumWidth(110)
        self.max_ligands.setToolTip(
            "Number of ligands to dock, sampled from the library (0 = all). Required for "
            "Enamine REAL, which has billions of compounds.")
        self.sample_mode = NoScrollComboBox()
        self.sample_mode.addItems(["random", "head"])
        self.sample_mode.setMinimumWidth(110)
        self.sample_mode.setToolTip(
            "random: uniform sample (reads the whole library — can take hours on Enamine "
            "REAL). head: first N ligands (instant, but not random).")
        sub_row = QHBoxLayout()
        sub_row.setSpacing(12)
        sub_row.addLayout(_field("Ligands to dock", self.max_ligands))
        sub_row.addLayout(_field("Sampling", self.sample_mode))
        sub_row.addStretch()
        screen_layout.addLayout(sub_row)

        # ---- Compute (SLURM): preset + custom shard / GPU counts ----
        screen_layout.addSpacing(4)
        screen_layout.addWidget(_heading("COMPUTE (SLURM)"))
        s_names, s_gpus, s_default = _screening_hpc_settings()
        self._screen_gpu_values = s_gpus
        self.screen_preset = NoScrollComboBox()
        self.screen_preset.addItems(s_names)
        self.screen_preset.setToolTip(
            "SLURM screening preset (edit the screening section of env/hpc.yaml). "
            "Choosing one fills Shards / GPUs per shard / GPU type, which you can then change.")
        screen_layout.addLayout(_field("Preset", self.screen_preset))

        self.screen_shards = NoScrollSpinBox()
        self.screen_shards.setRange(1, 5000)
        self.screen_shards.setValue(20)
        self.screen_shards.setMinimumWidth(90)
        self.screen_shards.setToolTip(
            "Number of shards = SLURM array tasks = GPUs running in parallel "
            "(each task docks its shard on its own GPU(s)).")
        self.screen_gpus = NoScrollSpinBox()
        self.screen_gpus.setRange(1, 16)
        self.screen_gpus.setValue(1)
        self.screen_gpus.setMinimumWidth(90)
        self.screen_gpus.setToolTip(
            "GPUs per shard task. 1 is simplest and most robust; >1 makes Boltz-2 use "
            "multi-GPU (DDP) inside each shard.")
        self.screen_gpu_type = NoScrollComboBox()
        self.screen_gpu_type.addItems(list(s_gpus))
        self.screen_gpu_type.setMinimumWidth(90)
        self.screen_gpu_type.setToolTip("GPU type for --gres. Only cards the AI engines' PyTorch "
                                        "supports (compute capability >= 7.5).")
        gpu_row = QHBoxLayout()
        gpu_row.setSpacing(12)
        gpu_row.addLayout(_field("Shards (parallel tasks)", self.screen_shards))
        gpu_row.addLayout(_field("GPUs per shard", self.screen_gpus))
        gpu_row.addLayout(_field("GPU type", self.screen_gpu_type))
        gpu_row.addStretch()
        screen_layout.addLayout(gpu_row)
        self._screen_total = QLabel()
        self._screen_total.setObjectName("Muted")
        self._screen_total.setWordWrap(True)
        screen_layout.addWidget(self._screen_total)
        dd_row = QHBoxLayout()
        self._dd_samples_label = QLabel("DiffDock poses per ligand:")
        dd_row.addWidget(self._dd_samples_label)
        self.dd_samples = NoScrollSpinBox()
        self.dd_samples.setRange(1, 100)
        self.dd_samples.setValue(10)
        self.dd_samples.setToolTip(
            "Poses DiffDock samples for each ligand; the best by confidence is kept. "
            "More poses = slower but a better top pose.")
        dd_row.addWidget(self.dd_samples)
        self._dd_steps_label_s = QLabel("Denoising steps:")
        dd_row.addWidget(self._dd_steps_label_s)
        self.dd_steps_s = NoScrollSpinBox()
        self.dd_steps_s.setRange(1, 200)
        self.dd_steps_s.setValue(20)
        self.dd_steps_s.setToolTip(
            "Reverse-diffusion (denoising) steps per pose (default 20). Fewer = faster, roughly "
            "linearly, with a small accuracy cost — try 10–15 for a fast first pass.")
        dd_row.addWidget(self.dd_steps_s)
        dd_row.addWidget(QLabel("Batch size:"))
        self.dd_batch_s = NoScrollSpinBox()
        self.dd_batch_s.setRange(1, 512)
        self.dd_batch_s.setValue(10)
        self.dd_batch_s.setToolTip("GPU batch over the poses of ONE ligand (DiffDock default 10). DiffDock always docks ligands one after another, so this does NOT speed up a library; it only matters when poses per ligand exceed it (e.g. 40 poses at batch 10 = 4 GPU passes; batch 40 = 1 pass, more GPU memory).")
        dd_row.addWidget(self.dd_batch_s)
        self.dd_traj_s = QCheckBox("Save diffusion trajectory")
        self.dd_traj_s.setToolTip(
            "Also save each ligand's BEST-pose diffusion trajectory (multi-frame PDB, ligand only) "
            "to <job folder>/trajectories/<ligand>.pdb, and list it in the results CSV. Small per "
            "ligand (tens of KB) but adds up over a big library — leave off for large screens.")
        dd_row.addWidget(self.dd_traj_s)
        dd_row.addStretch()
        self._dd_samples_box = QWidget()
        self._dd_samples_box.setLayout(dd_row)
        screen_layout.addWidget(self._dd_samples_box)
        self.screen_affinity = QCheckBox("Predict affinity (Boltz-2)")
        self.screen_affinity.setToolTip(
            "Boltz-2 only. For every ligand also predict binding affinity: "
            "affinity_probability_binary (binder vs non-binder, 0-1) and affinity_pred_value "
            "(log10 IC50 in uM; lower = stronger). Adds an extra model pass per ligand, so the "
            "screen is slower. Results go in the results CSV and ranking.csv.")
        screen_layout.addWidget(self.screen_affinity)
        rank_row = QHBoxLayout()
        rank_row.addWidget(QLabel("Rank hits by:"))
        self.rank_metric = NoScrollComboBox()
        self.rank_metric.addItems(["auto", "affinity_probability_binary", "affinity_pred_value",
                                   "confidence_score", "confidence", "iptm", "complex_plddt",
                                   "cnn_affinity", "cnn_score", "affinity"])
        self.rank_metric.setToolTip(
            "auto: affinity_pred_value when affinity is on, otherwise confidence_score "
            "(GNINA: cnn_affinity). affinity_probability_binary ranks by binder likelihood "
            "(best for hit finding); affinity_pred_value ranks by predicted potency "
            "(lower = stronger). GNINA metrics: cnn_affinity (predicted pK, higher = "
            "tighter — the one to rank a screen by), cnn_score (pose plausibility 0-1), "
            "affinity (empirical kcal/mol, lower = better).")
        rank_row.addWidget(self.rank_metric, 1)
        screen_layout.addLayout(rank_row)
        self.cleanup_check = QCheckBox("Delete intermediate files after ranking")
        self.cleanup_check.setChecked(True)
        self.cleanup_check.setToolTip(
            "After Rank, remove the split library and per-shard work folders (shards/) "
            "if every ligand finished OK. Keeps poses/, results/, ranking.csv and screen.yaml. "
            "If any ligand failed, nothing is deleted so you can re-run.")
        screen_layout.addWidget(self.cleanup_check)
        left.addWidget(self._screen_box)

        self.library.currentTextChanged.connect(self._on_library_changed)
        self.screen_preset.currentTextChanged.connect(self._apply_screen_preset)
        self.screen_shards.valueChanged.connect(self._update_screen_total)
        self.screen_gpus.valueChanged.connect(self._update_screen_total)
        if s_default in s_names:
            self.screen_preset.setCurrentIndex(s_names.index(s_default))
        self._apply_screen_preset(self.screen_preset.currentText())
        self._on_library_changed(self.library.currentText())

        # --- Action buttons ---------------------------------------------
        buttons = QGridLayout()
        buttons.setHorizontalSpacing(10)
        buttons.setVerticalSpacing(10)
        self._btn_generate = action_button("Generate")
        self._btn_validate = action_button("Validate")
        self._btn_stage = action_button("Stage")
        self._btn_submit = action_button("Submit to SLURM")   # screening only
        self._btn_queue = action_button("Check queue")        # screening only
        self._btn_action = action_button("Run docking")   # Run (dock) | Rank hits (screen)
        self._btn_submit.setToolTip(
            "Run the staged submit_screen.sh: submits the docking array job, then queues "
            "the ranking job to run after it. Stage first.")
        self._btn_queue.setToolTip("Show your SLURM jobs (squeue).")
        self._btn_grid = buttons
        for btn, slot in [(self._btn_generate, self._generate),
                          (self._btn_validate, self._validate),
                          (self._btn_stage, self._stage),
                          (self._btn_submit, self._submit_screen),
                          (self._btn_queue, self._check_queue),
                          (self._btn_action, self._final_action)]:
            btn.clicked.connect(slot)
        # Arrows drawn between consecutive steps in a row (re-placed by _update_buttons).
        self._btn_arrows = []
        for _ in range(4):
            arrow = QLabel("→")
            arrow.setAlignment(Qt.AlignCenter)
            arrow.setObjectName("Muted")
            self._btn_arrows.append(arrow)
        left.addLayout(buttons)
        self._update_buttons()   # numbered labels + docking/screening layout

        self.status = QLabel()
        self.status.setObjectName("Muted")
        self.status.setWordWrap(True)
        left.addWidget(self.status)
        left.addStretch()

        # --- Results + PyMOL -------------------------------------------
        # Engines return different objects: Boltz/Chai -> ONE complex file; DiffDock/GNINA
        # -> a ligand-only pose (.sdf) + the receptor PDB you docked into (+ an optional
        # diffusion trajectory). Whatever is set below is handed to PyMOL.
        res_row = QHBoxLayout()
        res_row.addWidget(QLabel("Result:"))
        self.result_combo = NoScrollComboBox()
        self.result_combo.setMinimumWidth(180)
        self.result_combo.setToolTip(
            "Poses found in this job folder (best first). Click Find results after a run, then pick one.")
        res_row.addWidget(self.result_combo, 1)
        self._btn_scan = action_button("Find results")
        self._btn_scan.setToolTip("Scan <working dir>/<job name>/ for predicted poses.")
        self._btn_scan.clicked.connect(lambda _=False: self._scan_results())
        res_row.addWidget(self._btn_scan)
        right.addLayout(res_row)
        self._results: list[dict] = []
        self.result_combo.activated.connect(self._on_result_selected)

        pose_row = QHBoxLayout()
        pose_row.addWidget(QLabel("Pose / complex:"))
        self.result_path = PathField(
            "complex (.pdb/.cif: Boltz-2, Chai-1) or docked ligand pose (.sdf: DiffDock-L)", mode="file")
        pose_row.addWidget(self.result_path, 1)
        right.addLayout(pose_row)

        rec_row = QHBoxLayout()
        rec_row.addWidget(QLabel("Receptor:"))
        self.pose_receptor = PathField(
            "receptor PDB — needed for ligand-only poses (DiffDock); filled in automatically", mode="file")
        rec_row.addWidget(self.pose_receptor, 1)
        right.addLayout(rec_row)

        traj_row = QHBoxLayout()
        traj_row.addWidget(QLabel("Trajectory:"))
        self.pose_traj = PathField(
            "optional multi-frame PDB (DiffDock diffusion trajectory)", mode="file")
        traj_row.addWidget(self.pose_traj, 1)
        right.addLayout(traj_row)

        show_row = QHBoxLayout()
        self._btn_pose = action_button("Open in PyMOL")
        self._btn_pose.setToolTip(
            "Load this pose (and its receptor) into a live PyMOL session. The session "
            "stays open, so each pose you open is ADDED to it — you can compare poses, "
            "align them, measure contacts and keep your orientation between clicks. "
            "PyMOL is started automatically the first time.")
        self._btn_pose.clicked.connect(lambda _=False: self._show_pose())
        show_row.addWidget(self._btn_pose)
        self._btn_pose_fresh = action_button("Open fresh")
        self._btn_pose_fresh.setToolTip(
            "Same, but clear the PyMOL session first — use it when previous poses have "
            "piled up and you want to start clean.")
        self._btn_pose_fresh.clicked.connect(lambda _=False: self._show_pose(reset=True))
        show_row.addWidget(self._btn_pose_fresh)
        show_row.addStretch()
        right.addLayout(show_row)

        self.pymol_status = QLabel()
        self.pymol_status.setObjectName("Muted")
        self.pymol_status.setWordWrap(True)
        right.addWidget(self.pymol_status)
        self._refresh_pymol_status()

        # Scores of the shown pose: Boltz/Chai affinity + confidence (JSON beside the structure),
        # or DiffDock's pose confidence (file name / results table).
        right.addWidget(QLabel("Binding data:"))
        self.pose_info = QTextEdit()
        self.pose_info.setReadOnly(True)
        self.pose_info.setMinimumHeight(160)
        self.pose_info.setPlaceholderText(
            "Load a result to show its scores (Boltz-2 / Chai-1 affinity & confidence, "
            "DiffDock-L pose confidence, or GNINA CNNaffinity / CNNscore).")
        right.addWidget(self.pose_info, 1)

        self.workdir_field.edit.textChanged.connect(lambda _t: self._update_cfg_hint())
        self.jobname.textChanged.connect(lambda _t: self._update_cfg_hint())
        self.mode.currentTextChanged.connect(self._on_mode_changed)
        self.run_on.currentTextChanged.connect(self._on_run_target_changed)
        self.engine.currentIndexChanged.connect(lambda _i: self._on_engine_changed(self._engine()))
        self.gnina_mode.currentIndexChanged.connect(lambda _i: self._refresh_gnina_mode())
        self.gnina_input_mode.currentIndexChanged.connect(lambda _i: self._refresh_gnina_mode())
        self._on_engine_changed(self._engine())
        self._on_mode_changed(self.mode.currentText())
        # Protein PDB -> receptor template stays in sync live (also on engine change).
        self._synced_template = None
        self.seq_pdb.edit.textChanged.connect(self._sync_template_from_pdb)
        self.seq_pdb_as_template.toggled.connect(self._sync_template_from_pdb)
        self._seq_group.idToggled.connect(self._sync_template_from_pdb)
        self.engine.currentIndexChanged.connect(self._sync_template_from_pdb)
        self._sync_template_from_pdb()

    # -- mode handling ----------------------------------------------------
    def _engine(self) -> str:
        """CLI value of the selected engine (boltz | chai | diffdock).

        The combo DISPLAYS model names (Boltz-2, Chai-1, DiffDock-L), so never
        compare against currentText() — the data role holds the CLI value.
        """
        return str(self.engine.currentData() or "boltz")

    def _is_dock(self) -> bool:
        return self.mode.currentText() == _MODE_DOCK

    def _is_hpc(self) -> bool:
        return self.run_on.currentText().startswith("HPC")

    def _gpu_value(self) -> str:
        idx = self.gpu_type.currentIndex()
        if 0 <= idx < len(self._gpu_values):
            return self._gpu_values[idx]
        return ""

    def _on_kernels_toggled(self, on: bool) -> None:
        """Kept for the checkbox signal; the env field follows the ENGINE now."""
        self._sync_engine_env()

    def _sync_engine_env(self) -> None:
        """Show the engine-env field for Boltz-2 / Chai-1 and default its name.

        DiffDock-L finds its own env (and repo) through the Environments page,
        so it has no field here.
        """
        engine = self._engine()
        show = engine in ("boltz", "chai")
        self._boltz_env_label.setVisible(show)
        self.boltz_env.setVisible(show)
        if show and self.boltz_env.text().strip() in ("", "boltz", "chai"):
            self.boltz_env.setText(engine)   # follow the engine unless renamed

    def _engine_env_argv(self) -> list[str]:
        """``--boltz-env NAME`` / ``--chai-env NAME`` for the selected engine."""
        engine = self._engine()
        name = self.boltz_env.text().strip()
        if engine in ("boltz", "chai") and name:
            return [f"--{engine}-env", name]
        return []

    def _on_engine_changed(self, _text: str) -> None:
        # Affinity prediction is a Boltz-2-only head; disable it for Chai-1.
        is_boltz = self._engine() == "boltz"
        # The kernels are a Boltz-2 feature too (Chai-1 has no such path).
        self.use_kernels.setEnabled(is_boltz)
        if not is_boltz:
            self.use_kernels.setChecked(False)
        self._sync_engine_env()
        self._apply_default_jobname()
        self.predict_affinity.setEnabled(is_boltz)
        if hasattr(self, "seq_pdb_as_template"):
            self.seq_pdb_as_template.setEnabled(is_boltz)   # templates are Boltz-2 only
        if not is_boltz:
            self.predict_affinity.setChecked(False)
        if hasattr(self, "screen_affinity"):
            self.screen_affinity.setEnabled(is_boltz)
            if not is_boltz:
                self.screen_affinity.setChecked(False)
        # Pocket / template / contact / bond settings live in their own window;
        # it knows which of them each engine supports.
        if hasattr(self, "_constraints"):
            self._constraints.set_engine(self._engine(), self.engine.currentText())
            self._refresh_constraints_summary()
        # Chai-1's CLI takes --num-diffn-samples and --num-trunk-recycles but has
        # no equivalent of Boltz's sampling_steps, so that box does nothing for it
        # (see alchemfold/chai/engine.py build_command).
        if hasattr(self, "sampling_steps"):
            self.sampling_steps.setEnabled(is_boltz)
            self.sampling_steps.setToolTip(
                "sampling_steps (Boltz-2 only)" if is_boltz else
                "Boltz-2 only — Chai-1 has no equivalent flag, so this is ignored.")
        # DiffDock-L: structure-based blind docking in its own env.
        dd = self._engine() == "diffdock"
        gn = self._engine() == "gnina"
        # Both dock into a receptor STRUCTURE rather than co-folding from sequence.
        structure_based = dd or gn
        if hasattr(self, "_dd_status"):
            self._dd_status.setVisible(structure_based)
            if dd:
                try:
                    from chemflow.desktop.diffdock_env import diffdock_status

                    self._dd_status.setText(diffdock_status()[1])
                except Exception as exc:  # never break the page over a status line
                    self._dd_status.setText(f"DiffDock status unavailable: {exc}")
            elif gn:
                try:
                    from chemflow.desktop.gnina_env import gnina_status

                    self._dd_status.setText(gnina_status()[1])
                except Exception as exc:
                    self._dd_status.setText(f"GNINA status unavailable: {exc}")
        if hasattr(self, "_receptor_box"):
            self._receptor_box.setVisible(structure_based)
            self._seq_label.setVisible(not structure_based)
            self._seq_sep.setVisible(not structure_based)
            # Boltz/Chai-only controls are HIDDEN (not just disabled) for the
            # structure-based engines: MSA server / kernels / affinity, recycles /
            # sampling steps, model cache.
            for w in (self._opts_box, self._cache_box, self._param_box):
                w.setVisible(not structure_based)
            # The Constraints window is Boltz-only for templates/bonds/contacts, but its
            # POCKET group is what gives GNINA its search box — so keep the row for GNINA.
            self._constraints_box.setVisible(not dd)
            self._dd_params_box.setVisible(dd)
            self._gnina_params_box.setVisible(gn)
            self._refresh_gnina_mode()
            self._refresh_constraints_button()
        if hasattr(self, "_dd_samples_box"):
            self._dd_samples_box.setVisible(dd)
            self.screen_affinity.setVisible(not structure_based)   # Boltz-2 affinity head
            # >1 GPU per shard only means something for Boltz (DDP). Chai-1 takes
            # a single --device, DiffDock-L is single-GPU and GNINA is one process,
            # so pin all of them to 1.
            multi_gpu_ok = is_boltz
            self.screen_gpus.setEnabled(multi_gpu_ok)
            if not multi_gpu_ok:
                self.screen_gpus.setValue(1)
            self.screen_gpus.setToolTip(
                "GPUs per shard task. >1 makes Boltz-2 use DDP inside a shard."
                if multi_gpu_ok else
                f"{self.engine.currentText()} runs on a single GPU per shard.")
            if dd:
                self.rank_metric.setCurrentText("confidence")
            elif gn:
                # CNNaffinity ranks compounds; CNNscore only judges pose plausibility.
                self.rank_metric.setCurrentText("cnn_affinity")
            elif self.rank_metric.currentText() in ("confidence", "cnn_affinity"):
                self.rank_metric.setCurrentText("auto")

    def _gnina_argv(self) -> list[str] | None:
        """``--gnina-*`` flags for `dock generate` / `screen generate`.

        Returns ``None`` (after setting the status line) when the run could not possibly
        work: no box for a docking run, or no pose file for a rescoring run. Those are the
        two GNINA mistakes that are both easy to make and fatal — unlike DiffDock, GNINA
        can neither infer a site nor invent coordinates.
        """
        mode = self._gnina_mode()
        argv: list[str] = ["--gnina-mode", mode]

        if mode in ("minimize", "score"):
            if self._gnina_input_mode() == "complex":
                complex_pdb = self.gnina_complex.text().strip()
                resname = self.gnina_resname.text().strip()
                if not complex_pdb:
                    self.status.setText(
                        "GNINA rescoring from a complex needs the receptor+ligand PDB — "
                        "browse for it.")
                    return None
                if not resname:
                    self.status.setText(
                        "Enter the ligand's residue name (e.g. LIG) so it can be split "
                        "out of the complex.")
                    return None
                argv += ["--gnina-complex", complex_pdb,
                         "--gnina-ligand-resname", resname]
                if self.gnina_chain.text().strip():
                    argv += ["--gnina-ligand-chain", self.gnina_chain.text().strip()]
                if self.gnina_template.text().strip():
                    argv += ["--gnina-ligand-template", self.gnina_template.text().strip()]
                if self.gnina_keep_waters.isChecked():
                    argv.append("--gnina-keep-waters")
            else:
                poses = self.gnina_poses.text().strip()
                if not poses:
                    self.status.setText(
                        "GNINA rescoring needs a pose file — browse for the .sdf/.mol2/.pdb "
                        "holding the poses to score.")
                    return None
                argv += ["--gnina-input-poses", poses]
            # No box and no search in these modes; GNINA ignores both. Only the CNN
            # settings and the hardware options below still apply.
            argv += ["--gnina-cnn-scoring", self.gnina_cnn_scoring.currentText()]
            cnn = self.gnina_cnn.currentText().strip()
            if cnn:
                argv += ["--gnina-cnn", cnn]
            argv += self._gnina_hardware_argv()
            return argv

        autobox = self.gnina_autobox.text().strip()
        whole = self.gnina_whole.isChecked()
        has_pocket = False
        try:
            has_pocket = bool(self._constraints.pocket_group.isChecked()
                              and self._constraints.pocket_contacts.text().strip())
        except Exception:
            has_pocket = False
        if not (autobox or whole or has_pocket):
            self.status.setText(
                "GNINA needs a binding box: pick a reference ligand, or set pocket "
                "residues under 'Constraints', or tick 'Dock whole receptor'.")
            return None

        if autobox:
            argv += ["--gnina-autobox-ligand", autobox]
        argv += ["--gnina-autobox-add", f"{self.gnina_autobox_add.value():g}"]
        if whole:
            argv.append("--gnina-whole-receptor")
        argv += ["--gnina-exhaustiveness", str(self.gnina_exhaustiveness.value()),
                 "--gnina-num-modes", str(self.gnina_num_modes.value()),
                 "--gnina-cnn-scoring", self.gnina_cnn_scoring.currentText(),
                 "--gnina-pose-sort-order", self.gnina_sort.currentText()]
        scoring = self.gnina_scoring.currentText().strip()
        if scoring and scoring != "default":
            argv += ["--gnina-scoring", scoring]
        cnn = self.gnina_cnn.currentText().strip()
        if cnn:
            argv += ["--gnina-cnn", cnn]
        argv += self._gnina_hardware_argv()
        return argv

    def _gnina_hardware_argv(self) -> list[str]:
        """CPU/GPU and pass-through flags — the same in every GNINA mode."""
        argv: list[str] = []
        if self.gnina_cpu.value():
            argv += ["--gnina-cpu", str(self.gnina_cpu.value())]
        if self.gnina_no_gpu.isChecked():
            argv.append("--gnina-no-gpu")
        extra = self.gnina_extra.text().strip()
        if extra:
            argv += ["--gnina-extra-args", extra]
        return argv

    def _gnina_mode(self) -> str:
        """Selected GNINA mode — always 'dock' outside single-ligand docking.

        A virtual screen docks a library, so there are no pre-existing poses to rescore;
        the mode selector is hidden there and this reports 'dock' regardless.
        """
        if not hasattr(self, "gnina_mode") or not self._is_dock():
            return "dock"
        return self.gnina_mode.currentData() or "dock"

    _CONSTRAINTS_BUTTON = {
        "boltz": ("Constraints",
                  "Optional ways to steer the prediction: binding pocket, receptor "
                  "template, pairwise contact restraints and covalent bonds."),
        "chai": ("Binding pocket",
                 "Chai-1 takes only a binding pocket, written as contact restraints. "
                 "The Boltz-2-only sections are hidden."),
        "gnina": ("Binding site (box)",
                  "GNINA docks inside a box. List the pocket residues here and the box "
                  "is built around them — an alternative to picking a reference ligand "
                  "on the page."),
    }

    def _refresh_constraints_button(self) -> None:
        """Label the button for what the current engine can actually set."""
        if not hasattr(self, "constraints_button"):
            return
        label, tip = self._CONSTRAINTS_BUTTON.get(
            self._engine(), self._CONSTRAINTS_BUTTON["boltz"])
        self.constraints_button.setText(label)
        self.constraints_button.setToolTip(tip)
        # Keep the dialog's own gating in step even if it is never opened, so the
        # summary line and argv() reflect the engine.
        self._constraints.set_engine(self._engine(), self.engine.currentText())
        self._refresh_constraints_summary()

    def _gnina_input_mode(self) -> str:
        """Which rescoring input shape is selected: 'pv' or 'complex'."""
        if not hasattr(self, "gnina_input_mode"):
            return "pv"
        return self.gnina_input_mode.currentData() or "pv"

    def _gnina_rescoring(self) -> bool:
        return self._engine() == "gnina" and self._gnina_mode() in ("minimize", "score")

    def _refresh_gnina_mode(self) -> None:
        """Show only the controls that the selected GNINA mode actually uses.

        Rescoring takes poses that already exist, so the box, the search settings and the
        ligand source (SMILES / ligand file) all drop away — leaving them on screen would
        imply they affect the result, which they do not.
        """
        # _gnina_search_row is the last of these built, so its presence means the whole
        # GNINA panel exists (this can be reached from a signal during construction).
        if not hasattr(self, "_gnina_search_row"):
            return
        gnina = self._engine() == "gnina"
        rescore = self._gnina_rescoring()
        # Rescoring only makes sense for a single-ligand run: a screen docks a library.
        self._gnina_mode_row.setVisible(gnina and self._is_dock())
        self._gnina_poses_box.setVisible(gnina and rescore)
        # Only one of the two rescoring input shapes at a time.
        pv = self._gnina_input_mode() == "pv"
        self._gnina_pv_row.setVisible(gnina and rescore and pv)
        self._gnina_complex_box.setVisible(gnina and rescore and not pv)
        # A complex PDB carries its own receptor, so the page's Receptor field is moot.
        if hasattr(self, "_receptor_box"):
            self._receptor_box.setVisible(
                self._engine() in ("diffdock", "gnina") and not (rescore and not pv))
        self._gnina_box_row.setVisible(gnina and not rescore)
        self._gnina_search_row.setVisible(gnina and not rescore)
        # Pose ordering only means something when there is a pool of poses to order.
        if hasattr(self, "gnina_sort"):
            self.gnina_sort.setEnabled(not rescore)
            self.gnina_sort.setToolTip(
                "Not used when rescoring — each input pose is scored on its own."
                if rescore else self.gnina_sort.toolTip())
        # In a rescoring run the poses ARE the ligands, so the ligand source is moot.
        if hasattr(self, "_lig_source_box"):
            self._lig_source_box.setVisible(not rescore)
        if rescore and hasattr(self, "status"):
            self.status.setText(
                "GNINA rescoring: pick the receptor and the pose file. No box, no ligand "
                "input, no search — each pose gets CNNscore, CNNaffinity and the empirical "
                "affinity. 'Minimize' is the right choice for Boltz / Chai / DiffDock poses.")

    def _apply_default_jobname(self) -> None:
        """Keep the job name in step with mode/engine while it is still a default.

        Docking: Boltz-2 -> "Boltz_dock", Chai-1 -> "Chai_dock", DiffDock-L -> "DiffDock",
        GNINA -> "GNINA_dock"; screening -> "screen_run". A name the user typed is never
        overwritten.
        """
        defaults = {"", "docking_output", "dock_run", "screen_run",
                    "Boltz_dock", "Chai_dock", "DiffDock", "GNINA_dock"}
        if self.jobname.text().strip() not in defaults:
            return
        if not self._is_dock():
            name = "screen_run"
        else:
            name = {"boltz": "Boltz_dock", "chai": "Chai_dock",
                    "diffdock": "DiffDock", "gnina": "GNINA_dock"}.get(
                        self._engine(), "dock_run")
        self.jobname.setText(name)

    def _on_mode_changed(self, _text: str) -> None:
        dock = self._is_dock()
        self._dock_box.setVisible(dock)
        self._constraints_box.setVisible(self._engine() != "diffdock")
        self._screen_box.setVisible(not dock)
        self._cfg_box.setVisible(False)      # the config path is derived from working dir + job name
        self._workdir_box.setVisible(True)
        self._apply_default_jobname()
        if self.config.text() in ("", "docking.yaml", "screen.yaml"):
            self.config.setText("docking.yaml")
        self._update_cfg_hint()
        if dock:
            self._on_run_target_changed(self.run_on.currentText())
        else:
            self._update_buttons()
            self.status.setText("Pick a library (Enamine REAL / ZINC20 / browse your own files), "
                                "set how many ligands, shards and GPUs, then Generate, Validate, "
                                "Stage (submits the SLURM array), and Rank once it finishes.")

    def _on_run_target_changed(self, _text: str) -> None:
        hpc = self._is_hpc()
        # localhost: the standard preset, no GPU choice, no array jobs — just run it.
        self._sync_preset_items()
        if not hpc:
            self.gpu_type.setCurrentIndex(0)    # first usable type (a100)
        self.hpc_preset.setEnabled(hpc)
        self.gpu_type.setEnabled(hpc)
        self._cpu_warn.setVisible(not hpc)
        self._update_buttons()
        if self._is_dock():
            if hpc:
                self.status.setText(f"HPC mode ({self.hpc_preset.currentText()}): Generate, "
                                    "Validate, Stage (.slurm), then Submit to SLURM.")
            else:
                self.status.setText("localhost: add a ligand (SMILES or file) + sequence, "
                                    "Generate, Validate, then Run docking.")

    def _use_screen(self) -> bool:
        """Screening pipeline (shards + SLURM array + ranking) instead of single docking."""
        return not self._is_dock()

    def _sync_preset_items(self) -> None:
        """On localhost the Preset combo is pinned to the standard docking preset."""
        if self._is_hpc():
            return
        names = [self.hpc_preset.itemText(i) for i in range(self.hpc_preset.count())]
        pick = "docking-standard" if "docking-standard" in names else self._dock_default_preset
        if pick in names:
            self.hpc_preset.blockSignals(True)
            self.hpc_preset.setCurrentIndex(names.index(pick))
            self.hpc_preset.blockSignals(False)

    def _update_buttons(self) -> None:
        screen = self._use_screen()
        if screen:
            stage, action = "Stage", "Rank hits"
            self._btn_stage.setToolTip("Shard the library and write the SLURM array + ranking jobs.")
        elif self._is_hpc():
            stage, action = "Stage (.slurm)", "Submit to SLURM"
        else:
            stage, action = "Stage (local)", "Run docking"
        # Numbered in the order you press them. Docking: 1 Generate, 2 Validate, 3 Stage,
        # 4 Run/Submit. Screening: 1-3 the same, then 4 Submit, 5 Check queue, 6 Rank hits.
        steps = [(self._btn_generate, "Generate"), (self._btn_validate, "Validate"),
                 (self._btn_stage, stage)]
        if screen:
            steps += [(self._btn_submit, "Submit to SLURM"), (self._btn_queue, "Check queue")]
        steps.append((self._btn_action, action))
        for btn in (self._btn_generate, self._btn_validate, self._btn_stage, self._btn_submit,
                    self._btn_queue, self._btn_action):
            self._btn_grid.removeWidget(btn)
            btn.setVisible(False)
        for arrow in self._btn_arrows:
            self._btn_grid.removeWidget(arrow)
            arrow.setVisible(False)
        for c in range(8):
            self._btn_grid.setColumnStretch(c, 0)
        # Docking: all four steps in ONE row. Screening: two rows of three. Arrows sit
        # between consecutive steps of a row (columns: btn, arrow, btn, arrow, ...).
        per_row = 3 if screen else 4
        arrow_i = 0
        for i, (btn, label) in enumerate(steps):
            row, pos = divmod(i, per_row)
            btn.setText(f"{i + 1}. {label}")
            btn.setMinimumWidth(130 if screen else 100)
            self._btn_grid.addWidget(btn, row, pos * 2)
            self._btn_grid.setColumnStretch(pos * 2, 1)
            btn.setVisible(True)
            if pos > 0:
                arrow = self._btn_arrows[arrow_i]
                arrow_i += 1
                self._btn_grid.addWidget(arrow, row, pos * 2 - 1)
                arrow.setVisible(True)

    # -- screening library / HPC helpers ------------------------------------
    def _browse_ligand_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select ligand library file(s)", "",
            "Ligand libraries (*.smi *.txt *.csv *.cxsmiles *.smi.bz2 *.smi.gz "
            "*.csv.gz *.csv.bz2 *.cxsmiles.bz2 *.cxsmiles.gz);;All files (*)")
        if paths:
            self.ligand_files.setText(";".join(paths))
            # Browsed files mean "my own library".
            self.library.setCurrentText("custom")
            self._on_library_changed("custom")

    def _ligand_file_list(self) -> list[str]:
        raw = self.ligand_files.text().strip()
        return [p.strip() for p in raw.split(";") if p.strip()]

    def _on_library_changed(self, name: str) -> None:
        catalog = name in ("enamine_real", "zinc20")
        self.ligand_files.setPlaceholderText(
            "browse .smi / .csv / .cxsmiles (.bz2/.gz ok), several allowed"
            + (" — leave empty to use the selected catalog" if catalog else ""))
        info = ""
        if catalog:
            try:
                from alchemfold.screen_config import find_library_files

                files = find_library_files(name)
                if files:
                    total = sum(Path(f).stat().st_size for f in files) / 1e9
                    info = f"{len(files)} file(s) in screen_db/{name} ({total:.0f} GB compressed)"
                else:
                    info = f"screen_db/{name} not found — browse files instead (custom)"
            except Exception:
                info = f"uses the established catalog under screen_db/{name}"
        else:
            info = "using the files you browse"
        self.library_info.setText(info)
        if name == "enamine_real" and self.max_ligands.value() == 0:
            self.max_ligands.setValue(10000)  # billions of ligands: never "all"

    def _screen_gpu_value(self) -> str:
        idx = self.screen_gpu_type.currentIndex()
        if 0 <= idx < len(self._screen_gpu_values):
            return self._screen_gpu_values[idx]
        return ""

    def _apply_screen_preset(self, name: str) -> None:
        try:
            from alchemfold import hpc_config

            res = hpc_config.preset_resources(name, "screening")
        except Exception:
            return
        if res.get("shards"):
            self.screen_shards.setValue(int(res["shards"]))
        self.screen_gpus.setValue(max(1, int(res["gpus_per_node"])))
        gt = res.get("gpu_type", "")
        if gt in self._screen_gpu_values:
            self.screen_gpu_type.setCurrentIndex(self._screen_gpu_values.index(gt))
        else:
            self.screen_gpu_type.setCurrentIndex(0)
        self._update_screen_total()

    def _update_screen_total(self) -> None:
        shards, gpus = self.screen_shards.value(), self.screen_gpus.value()
        self._screen_total.setText(
            f"{shards} shard(s) × {gpus} GPU(s) = up to {shards * gpus} GPU(s) at once.")

    # -- helpers ----------------------------------------------------------
    def _cfg(self) -> str:
        """The config always lives INSIDE the job folder: <working dir>/<job name>/<mode>.yaml."""
        base = Path(self.workdir_field.text().strip() or ".").expanduser()
        if not self._use_screen():
            job = self.jobname.text().strip() or "dock_run"
            return str(base / job / "docking.yaml")
        job = self.jobname.text().strip() or "screen_run"
        return str(base / job / "screen.yaml")

    def _update_cfg_hint(self) -> None:
        if hasattr(self, "_cfg_hint"):
            self._cfg_hint.setText(f"Job folder & config: {self._cfg()}")

    def _run(self, argv: list[str]) -> None:
        if self._console is not None:
            # Run in the config's directory so outputs (slurm script,
            # docking_output/, shards) land there, consistent with the sbatch cwd.
            cwd = Path(self._cfg()).expanduser().resolve().parent
            cwd.mkdir(parents=True, exist_ok=True)   # first Generate: the job folder is new
            self._console.run_alchemfold(argv, cwd=str(cwd))

    def _noun(self) -> str:
        return "screen" if self._use_screen() else "dock"

    def _open_constraints(self) -> None:
        """Show the constraints window, then refresh the one-line summary."""
        self._constraints.set_engine(self._engine(), self.engine.currentText())
        self._constraints.exec()
        self._refresh_constraints_summary()

    def _refresh_constraints_summary(self) -> None:
        if hasattr(self, "constraints_summary"):
            self.constraints_summary.setText(self._constraints.summary())

    # -- actions ----------------------------------------------------------
    def _refresh_seq_source(self, *_args) -> None:
        """Dim (but keep usable) the inputs of the options that are not selected."""
        idx = max(0, self._seq_group.checkedId())
        for i, widget in enumerate((self._seqpdb_box, self.sequence, self.sequence_file)):
            widget.setProperty("inactiveSource", i != idx)
            widget.setStyleSheet("" if i == idx else "color: palette(mid);")

    def _select_seq_source(self, index: int) -> None:
        """Select option ``index`` (0 PDB, 1 paste, 2 FASTA) when its input is used."""
        if self._seq_group.checkedId() != index:
            self._seq_radios[index].setChecked(True)

    def _sync_template_from_pdb(self, *_args) -> None:
        """Keep the Constraints window's receptor template in step with the Protein PDB.

        While source 1 is selected, "Also use this PDB as the receptor template" is ticked
        and the engine is Boltz-2, the PDB path is pushed into the template row right away
        (not only at Generate). Un-ticking, or leaving source 1, removes it again — but only
        if the template is still the one WE put there, never a template the user chose.
        """
        want = (self._seq_group.checkedId() == 0 and self.seq_pdb_as_template.isChecked()
                and self._engine() == "boltz" and bool(self.seq_pdb.text().strip()))
        dlg = self._constraints
        if want:
            path = self.seq_pdb.text().strip()
            dlg.template_file.setText(path)
            dlg.template_group.setChecked(True)
            self._synced_template = path
        elif getattr(self, "_synced_template", None) is not None:
            if dlg.template_file.text().strip() == self._synced_template:
                dlg.template_file.setText("")
                dlg.template_group.setChecked(False)
            self._synced_template = None
        self._refresh_constraints_summary()

    def _refresh_lig_source(self, *_args) -> None:
        """Dim (but keep usable) the input of the ligand option that is not selected."""
        idx = max(0, self._lig_group.checkedId())
        for i, widget in enumerate((self.smiles, self.ligand_file)):
            widget.setStyleSheet("" if i == idx else "color: palette(mid);")

    def _select_lig_source(self, index: int) -> None:
        if self._lig_group.checkedId() != index:
            self._lig_radios[index].setChecked(True)

    def showEvent(self, event):  # noqa: N802 - Qt API
        """Re-check PyMOL whenever the page is shown.

        The status line is built once at construction, so installing PyMOL from the
        Environments page would otherwise leave a stale "not found" here until the app
        restarts. Coming back to this page is exactly when the user expects it to be right.
        """
        super().showEvent(event)
        self._refresh_pymol_status()

    def eventFilter(self, obj, event):  # noqa: N802 - Qt API
        from PySide6.QtCore import QEvent

        if event.type() == QEvent.FocusIn:
            if obj is self.sequence:
                self._select_seq_source(1)
            elif obj is self.sequence_file.edit:
                self._select_seq_source(2)
            elif obj is self.seq_pdb.edit:
                self._select_seq_source(0)
            elif obj is self.smiles:
                self._select_lig_source(0)
            elif obj is self.ligand_file.edit:
                self._select_lig_source(1)
        return super().eventFilter(obj, event)

    def _sequence_argv(self) -> list[str] | None:
        """Sequence-related CLI flags for the chosen source; None = invalid (status set)."""
        # The structure-based engines hide the whole sequence block, but the (hidden)
        # radio still reads "Protein PDB". Demanding that file here would abort Generate
        # over a field the user cannot even see. GNINA never uses a sequence; DiffDock
        # only needs one when there is no receptor PDB to dock into (the ESMFold path).
        engine = self._engine()
        if engine == "gnina":
            return []
        if engine == "diffdock" and self.receptor_pdb.text().strip():
            return []

        idx = max(0, self._seq_group.checkedId())
        if idx == 1:
            seq = self.sequence.toPlainText().strip()
            return ["--sequence", seq] if seq else []
        if idx == 2:
            path = self.sequence_file.text().strip()
            return ["--sequence-file", path] if path else []
        path = self.seq_pdb.text().strip()
        if not path:
            self.status.setText("Protein PDB source: browse for the protein structure first.")
            return None
        chains = self.seq_pdb_chains.text().strip()
        argv = ["--sequence-pdb", path]
        if chains:
            argv += ["--sequence-pdb-chains", chains]
        if self.seq_pdb_as_template.isChecked() and self._engine() == "boltz":
            # Templates are Boltz-2 only; for other engines the box is ignored (and greyed).
            # Pass the same file on as the receptor template; force/threshold still come
            # from the Constraints window.
            self._constraints.template_file.setText(path)
            self._constraints.template_group.setChecked(True)
            self._refresh_constraints_summary()
            if chains:
                argv += ["--template-keep-chains", chains]
        return argv

    def _generate(self) -> None:
        cfg = self._cfg()
        seq_args = self._sequence_argv()
        if seq_args is None:
            return
        if self._is_dock():
            argv = ["dock", "generate", "--engine", self._engine(), "-o", cfg, "--force"]
            jobname = self.jobname.text().strip()
            if jobname:
                argv += ["--jobname", jobname]
            if self._gnina_rescoring():
                # The poses are the ligand input; a SMILES/ligand file here would be
                # written into the config and then silently ignored by GNINA.
                lig_file = smiles = ""
            elif self._lig_group.checkedId() == 1:
                lig_file = self.ligand_file.text().strip()
                smiles = ""
            else:
                lig_file = ""
                smiles = self.smiles.text().strip()
            if lig_file:
                argv += ["--ligand-file", lig_file]
            elif smiles:
                argv += ["--smiles", smiles]
            argv += seq_args
            if self._engine() in ("diffdock", "gnina"):
                # A GNINA complex-rescoring run carries its receptor inside the complex.
                needs_receptor = not (self._gnina_rescoring()
                                      and self._gnina_input_mode() == "complex")
                rp = self.receptor_pdb.text().strip()
                if needs_receptor and not rp:
                    label = self.engine.currentText()
                    self.status.setText(
                        f"{label} needs a receptor PDB — browse for one first.")
                    return
                if rp and needs_receptor:
                    argv += ["--receptor-pdb", rp]
            if self._engine() == "diffdock":
                argv += ["--diffdock-samples", str(self.dd_poses.value()),
                         "--diffdock-steps", str(self.dd_steps.value()),
                         "--diffdock-batch-size", str(self.dd_batch.value())]
                if self.dd_traj.isChecked():
                    argv.append("--diffdock-trajectory")
            elif self._engine() == "gnina":
                gnina_argv = self._gnina_argv()
                if gnina_argv is None:
                    return          # _gnina_argv already explained what is missing
                argv += gnina_argv
            else:
                argv += ["--diffusion-samples", str(self.diffusion_samples.value()),
                     "--recycling-steps", str(self.recycling_steps.value()),
                     "--sampling-steps", str(self.sampling_steps.value())]
            argv.append("--use-msa-server" if self.use_msa_server.isChecked()
                        else "--no-use-msa-server")
            argv.append("--kernels" if self.use_kernels.isChecked() else "--no-kernels")
            argv += self._engine_env_argv()
            if self.predict_affinity.isChecked() and self._engine() == "boltz":
                argv.append("--predict-affinity")
            try:
                argv += self._constraints.argv(self._engine())
            except ValueError as exc:   # incomplete row / missing template file
                self.status.setText(str(exc))
                return
            cache = self.cache_dir.text().strip()
            if cache:
                argv += ["--cache-dir", cache]
            self._run(argv)
            src = (f"file {lig_file}" if lig_file else
                   (f"SMILES {smiles}" if smiles else "placeholder ligand"))
            self.status.setText(f"Writing {cfg} (engine: {self.engine.currentText()}, "
                                f"ligand: {src}). Review it, then Validate.")
        else:
            library = self.library.currentText()
            argv = ["screen", "generate", "--engine", self._engine(),
                    "--library", library, "-o", cfg, "--force"]
            argv += seq_args    # includes --sequence-pdb[...] (read by `screen generate` itself)
            if self._engine() == "diffdock":
                rp = self.receptor_pdb.text().strip()
                if not rp:
                    self.status.setText("DiffDock needs a receptor PDB — browse for one first.")
                    return
                argv += ["--receptor-pdb", rp, "--diffdock-samples", str(self.dd_samples.value()),
                         "--diffdock-steps", str(self.dd_steps_s.value()),
                         "--diffdock-batch-size", str(self.dd_batch_s.value())]
                if self.dd_traj_s.isChecked():
                    argv.append("--diffdock-trajectory")
            elif self._engine() == "gnina":
                rp = self.receptor_pdb.text().strip()
                if not rp:
                    self.status.setText("GNINA needs a receptor PDB — browse for one first.")
                    return
                gnina_argv = self._gnina_argv()
                if gnina_argv is None:
                    return
                argv += ["--receptor-pdb", rp, *gnina_argv]
            files = self._ligand_file_list()
            if files:
                argv += ["--ligand-files", *files]
            elif library == "custom":
                self.status.setText("Custom library: browse at least one ligand file.")
                return
            job = self.jobname.text().strip()
            if job:
                argv += ["--jobname", job]
            argv.append("--cleanup" if self.cleanup_check.isChecked() else "--no-cleanup")
            if self.screen_affinity.isChecked() and self._engine() == "boltz":
                argv.append("--predict-affinity")
            if self._engine() == "boltz":
                argv.append("--kernels" if self.use_kernels.isChecked() else "--no-kernels")
            argv += self._engine_env_argv()
            try:
                argv += self._constraints.argv(self._engine())
            except ValueError as exc:   # incomplete row / missing template file
                self.status.setText(str(exc))
                return
            argv += ["--rank-metric", self.rank_metric.currentText()]
            argv += ["--max-ligands", str(self.max_ligands.value()),
                     "--sample", self.sample_mode.currentText(),
                     "--hpc-preset", self.screen_preset.currentText(),
                     "--n-shards", str(self.screen_shards.value()),
                     "--gpus-per-task", str(self.screen_gpus.value()),
                     "--gpu-type", self._screen_gpu_value()]
            self._run(argv)
            self.status.setText(
                f"Writing {cfg} (engine: {self.engine.currentText()}, library: "
                f"{library}, {self.screen_shards.value()} array job(s) x "
                f"{self.screen_gpus.value()} GPU(s)). Validate, then Stage.")

    def _validate(self) -> None:
        self._run([self._noun(), "validate", self._cfg()])

    def _screen_workdir(self) -> Path:
        """Where `screen stage` wrote its files (the config's `workdir`, default = config dir)."""
        cfg = Path(self._cfg()).expanduser().resolve()
        workdir = cfg.parent
        try:
            import yaml

            data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
            wd = str(data.get("workdir") or ".").strip()
            if wd and wd != ".":
                p = Path(wd).expanduser()
                workdir = p if p.is_absolute() else (cfg.parent / p).resolve()
            job = str(data.get("jobname") or "").strip()
            if job and not (cfg.parent.name == job and wd in ("", ".")):
                workdir = workdir / job
        except Exception:
            pass
        return workdir

    def _submit_screen(self) -> None:
        script = self._screen_workdir() / "submit_screen.sh"
        if not script.is_file():
            self.status.setText(f"{script.name} not found in {script.parent} — run Stage first.")
            return
        if self._console is not None:
            self._console.run_program("bash", [str(script)], cwd=str(script.parent))
        self.status.setText(
            "Submitting the docking array and the dependent ranking job (sbatch). "
            "Use Check queue to monitor; results appear in poses/ and ranking.csv.")

    def _check_queue(self) -> None:
        import getpass

        try:
            user = getpass.getuser()
        except Exception:
            user = ""
        if self._console is not None:
            self._console.run_program(
                "squeue", (["-u", user] if user else []), cwd=str(self._screen_workdir()))

    def _stage(self) -> None:
        if self._use_screen():
            self._run(["screen", "stage", self._cfg()])
            return
        if self._is_hpc():
            argv = ["dock", "stage", "--target", "hpc",
                    "--hpc-preset", self.hpc_preset.currentText()]
            gpu = self._gpu_value()
            if gpu:
                argv += ["--gpu-type", gpu]
            argv.append(self._cfg())
            self._run(argv)
            self.status.setText(f"Writing run_docking.slurm ({self.hpc_preset.currentText()}"
                                + (f", gpu:{gpu}" if gpu else "") + "). Then Submit to SLURM.")
        else:
            self._run(["dock", "stage", self._cfg()])

    def _final_action(self) -> None:
        if self._use_screen():
            self._run(["screen", "rank", self._cfg()])
            return
        if self._is_hpc():
            job_dir = Path(self._cfg()).expanduser().resolve().parent
            slurm = job_dir / "run_docking.slurm"
            if self._console is not None:
                self._console.run_program("sbatch", [str(slurm)], cwd=str(job_dir))
            self.status.setText(f"Submitting {slurm.name} with sbatch. Load the predicted "
                                "complex below once the job finishes.")
        else:
            self._run(["dock", "run", self._cfg()])
            self.status.setText("Running docking (engine in its own env). When it finishes, "
                                "click Find results below to view the pose.")

    # -- results + PyMOL --------------------------------------------------
    def _scan_results(self) -> None:
        job = Path(self._cfg()).expanduser().resolve().parent
        try:
            results = pose_scene.scan_results(job)
        except Exception as exc:  # never break the page over a scan
            self.status.setText(f"Could not scan {job}: {exc}")
            return
        self._results = results
        self.result_combo.blockSignals(True)
        self.result_combo.clear()
        for r in results:
            sc = r["scores"]
            bits = []
            if sc.get("confidence") is not None:
                bits.append(f"confidence {sc['confidence']:.2f}")
            if sc.get("affinity_probability_binary") is not None:
                bits.append(f"binder p {sc['affinity_probability_binary']:.2f}")
            if sc.get("affinity_pred_value") is not None:
                bits.append(f"affinity {sc['affinity_pred_value']:.2f}")
            elif sc.get("confidence_score") is not None:
                bits.append(f"conf {sc['confidence_score']:.2f}")
            self.result_combo.addItem(r["label"] + (f"   ({', '.join(bits)})" if bits else ""))
        self.result_combo.blockSignals(False)
        if results:
            self.status.setText(f"Found {len(results)} result(s) in {job}. Pick one to view it.")
            self.result_combo.setCurrentIndex(0)
            self._on_result_selected(0)
        else:
            self.status.setText(f"No results found in {job} yet — run docking first.")

    def _on_result_selected(self, index: int) -> None:
        """Fill the pose fields and show the scores — but do NOT open PyMOL.

        Browsing the results list should not keep launching a viewer; pushing to PyMOL is
        an explicit click, so you stay in control of what accumulates in the session.
        """
        if not (0 <= index < len(self._results)):
            return
        r = self._results[index]
        self.result_path.setText(r["pose"])
        self.pose_receptor.setText(r["receptor"] or self.receptor_pdb.text().strip())
        self.pose_traj.setText(r["trajectory"])
        self._show_pose_data(r["pose"] or r["trajectory"], r["scores"])
        self.status.setText(
            f"Selected {Path(r['pose'] or r['trajectory']).name}. "
            "Click 'Open in PyMOL' to view it.")

    def _show_pose(self, extra_scores: dict | None = None, reset: bool = False) -> None:
        """Push the selected pose (+ receptor, + trajectory) into the live PyMOL session."""
        pose = self.result_path.text().strip()
        traj = self.pose_traj.text().strip()
        receptor = self.pose_receptor.text().strip()
        if not pose and not traj:
            self.status.setText("Choose a pose / complex file (or use Find results) first.")
            return
        if not receptor:
            # DiffDock/GNINA poses are ligand-only: fall back to this page's receptor PDB.
            receptor = self.receptor_pdb.text().strip()
            if receptor:
                self.pose_receptor.setText(receptor)

        shown = Path(pose or traj).name
        # Always show the scores, even if PyMOL cannot start — they are read from disk and
        # are the part the user needs most.
        self._show_pose_data(pose or traj, extra_scores)
        try:
            from chemflow.viz import pymol_link

            notes = pymol_link.show_pose(pose or None, receptor=receptor or None,
                                         trajectory=traj or None, reset=reset)
        except Exception as exc:
            self.status.setText(
                f"Scores for {shown} are shown below, but PyMOL could not be opened: {exc}")
            self._refresh_pymol_status()
            return
        self.status.setText(f"{shown} -> PyMOL. " + " ".join(notes))
        self._refresh_pymol_status()

    def _refresh_pymol_status(self) -> None:
        """One-line note about the PyMOL session under the buttons."""
        if not hasattr(self, "pymol_status"):
            return
        try:
            from chemflow.viz import pymol_link

            _live, message = pymol_link.session_status()
        except Exception as exc:          # never break the page over a status line
            message = f"PyMOL status unavailable: {exc}"
        self.pymol_status.setText(message)

    def _show_pose_data(self, path: str, extra_scores: dict | None = None) -> None:
        """Show the scores of a pose: Boltz/Chai JSONs, DiffDock confidence, results-table values."""
        if not hasattr(self, "pose_info"):
            return
        extra = {k: v for k, v in (extra_scores or {}).items() if v is not None}
        lines: list[str] = []
        conf = extra.get("confidence")
        if conf is None:
            conf = pose_scene.confidence_from_name(path)   # rank1_confidence-0.41.sdf
        if conf is not None:
            lines.append(pose_scene.diffdock_confidence_text(conf))
        try:
            scores = _scrape_pose_scores(path)
        except Exception as exc:  # pragma: no cover - defensive
            self.pose_info.setPlainText(f"Could not read binding data: {exc}")
            return
        for k in _POSE_SCORE_LABELS:           # fill gaps from the results table (screens)
            if k not in scores and extra.get(k) is not None:
                scores[k] = float(extra[k])
        if not scores and not lines:
            self.pose_info.setPlainText(
                "No scores found for this pose (Boltz-2 / Chai-1: affinity_*.json / confidence_*.json "
                "beside the structure; DiffDock: the confidence in the file name or results table).")
            return
        # Show affinity first, then confidence metrics, each on its own line.
        for k in _POSE_SCORE_LABELS:
            if k not in scores:
                continue
            v = scores[k]
            lines.append(f"{_POSE_SCORE_LABELS[k]}: {v:.4g}")
            if k == "affinity_pred_value":
                # Boltz-2: affinity_pred_value = log10(IC50 in µM).
                #   pIC50 = 6 - value ;  IC50(µM) = 10**value
                pic50 = 6.0 - v
                ic50_uM = 10.0 ** v
                ic50_str = (f"{ic50_uM * 1000:.3g} nM" if ic50_uM < 1 else f"{ic50_uM:.3g} µM")
                lines.append(f"   → pIC50: {pic50:.2f}   (IC50 ≈ {ic50_str})")
        self.pose_info.setPlainText("\n".join(lines))
