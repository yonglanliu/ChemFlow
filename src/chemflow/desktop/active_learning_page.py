"""Active-learning virtual screening page for ChemFlow Studio.

A **workflow view**: the pipeline is drawn as a strip of clickable nodes
(Library → Acquire → Oracle → Train → Predict → Escalate), mirroring the
active-learning figure. Click a node to configure it in the panel below (database,
method, docking engine, commands); optional nodes carry an "Include this step"
toggle. The Oracle node is one engine plus an optional GNINA rescore of its poses;
what each engine scores comes from ``active_learning/workflows/oracles._ENGINES``,
so the page cannot promise a target the loop does not write. Global run settings
and the actions live at the bottom. Drives ``chemflow active-learn``.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from chemflow.active_learning.glide.grid import (
    describe_grid_constraints,
    read_grid_constraints,
)
from chemflow.active_learning.workflows.oracles import _ENGINES, metric_directions
from chemflow.active_learning.workflows.utils import score_columns
from chemflow.desktop.widgets.forms import (
    NoScrollComboBox,
    NoScrollSpinBox,
    PageHeader,
    PathField,
    action_button,
)

# Node accent colours (match the workflow figure: ML steps teal, oracle orange).
_ACCENTS = {
    "library": "#94a3b8",
    "seed": "#2bb79a",
    "acquire": "#2bb79a",
    "oracle": "#c2791f",
    "train": "#2bb79a",
    "predict": "#2bb79a",
    "final": "#6da8ff",
}

# One docking engine per run. What each one SCORES (target columns and their
# direction) is not a UI choice — it comes from the backend registry
# (active_learning/workflows/oracles._ENGINES), so the page can never promise a
# metric the loop does not write. Here we only add the presentation bits.
#   name -> (label, receptor hint, default `module load`, options hint, tooltip)
_ENGINE_UI = {
    "vsw": ("Schrödinger VSW (LigPrep → Glide SP)", "Glide grid .zip", "schrodinger", "",
            "Virtual Screening Workflow: LigPrep → SampleRings → PostLigPrep → Glide SP, "
            "keeping 100% of the batch so every selected compound comes back with a "
            "label. Needs vsw_dock.sh + vsw_template.inp — press 'Scaffold helpers' "
            "below. Any constraint the grid defines can be switched on here; the "
            "wrapper writes it into the .inp."),
    "glide": ("Glide SP (LigPrep + dock)", "Glide grid .zip", "schrodinger", "",
              "LigPrep then Glide SP, run directly — no VSW driver, so two jobs and "
              "two logs instead of a staged funnel, and nothing in between can drop a "
              "compound the loop wants a label for. Needs glide_dock.sh + "
              "glide_template.in — press 'Scaffold helpers' below. Any constraint the "
              "grid defines can be switched on here; the wrapper writes the "
              "CONSTRAINT_GROUP into the .in file."),
    "vina": ("AutoDock Vina", "receptor .pdbqt", "autodock-vina openbabel", "",
             "Meeko/OpenBabel prep + Vina, through your own vina_dock.sh. ChemFlow never "
             "sees its poses, so GNINA rescoring is not available with this engine."),
    "gnina": ("GNINA (CNN docking)", "receptor .pdb", "",
              "--gnina-autobox-ligand crystal_ligand.sdf --gnina-exhaustiveness 8",
              "CNN-scored docking in its own env (chemflow gnina-env install) — no wrapper "
              "script, ChemFlow drives it directly. It REQUIRES a box: give "
              "--gnina-autobox-ligand (a crystal ligand marking the site) or an explicit "
              "--gnina-center/--gnina-size in options. Reports CNNaffinity (higher = better) "
              "plus CNNscore and the Vina-style affinity in kcal/mol."),
    "diffdock": ("DiffDock-L (pose confidence)", "receptor .pdb", "", "--samples 10 --steps 20",
                 "Blind docking in its own env (chemflow diffdock-env install) — no box. Its "
                 "score rates whether the POSE looks right, not how tightly the compound "
                 "binds, so it is a weak objective on its own: keep GNINA rescoring on, or "
                 "use DiffDock as the cheap gate on the Acquire step instead."),
    "boltz2": ("Boltz-2 co-fold (affinity)", "protein FASTA / sequence", "", "",
               "ML co-folding + affinity (AlchemFold / Boltz-2): GPU, no grid, its input is "
               "the protein SEQUENCE. affinity_pred_value is dG-like, so LOWER is better. "
               "No poses are exposed, so GNINA rescoring is not available with this engine."),
}

# Engines whose poses the GNINA rescore pass can read.
_RESCORABLE = ("vsw", "glide", "diffdock")


def _hpc_preset_names() -> list[str]:
    """SLURM presets for the loop, from the shared hpc package (never raises)."""
    try:
        from hpc import presets

        names = presets.names("active_learning")
        default = presets.default_name("active_learning")
    except Exception:
        return ["al-gpu-cpu32"]
    # the default first, so an untouched page offers the sane allocation
    return ([default] + [n for n in names if n != default]) if default else names


def _hpc_gpu_types() -> list[str]:
    """Selectable --gres GPU types — the one list the whole repo reads."""
    try:
        from hpc import presets

        return presets.gpu_types("active_learning")
    except Exception:
        return ["", "a100", "v100x", "p100"]

# What the GNINA rescore pass adds to the training targets.
# What the GNINA rescore pass adds. cnn_vs is CNNscore x CNNaffinity — GNINA's
# own virtual-screening composite, derived by the loop and trained like any
# other target, which is what lets acquisition RANK on it.
_RESCORE_TARGETS = ("cnn_affinity", "cnn_score", "cnn_vs")


# --- Pure rules, kept out of the widget so they can be tested without Qt -----

def rescore_possible(engine: str) -> bool:
    """Can a GNINA rescore pass follow this engine?

    No for GNINA itself (it already reports both CNN columns) and no for engines
    whose poses ChemFlow never sees (Vina, Boltz-2).
    """
    return engine in _RESCORABLE


def targets_for(engine: str, rescore: bool) -> list[str]:
    """The label columns a configuration produces, primary first."""
    targets = list(_ENGINES[engine]["columns"])
    if rescore and rescore_possible(engine):
        targets += [m for m in _RESCORE_TARGETS if m not in targets]
    return targets


def target_directions(engine: str) -> dict[str, bool]:
    """{target: lower_is_better} for everything ``targets_for`` can return."""
    lower = metric_directions(engine)            # per-column, from the backend registry
    lower.update({m: False for m in _RESCORE_TARGETS})   # CNN scores: higher = better
    return lower


class ActiveLearningPage(QWidget):
    """Workflow-style configuration + launch for an active-learning docking screen."""

    def __init__(self, console=None, parent=None):
        super().__init__(parent)
        self._console = console
        self._node_buttons: dict[str, QPushButton] = {}
        self._node_enabled: dict[str, QCheckBox] = {}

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
        layout.setSpacing(12)

        layout.addWidget(PageHeader(
            "AI screening", "Active learning virtual screening",
            "Click a node to configure that step. A Chemprop surrogate scores the "
            "whole library each round; one docking engine (plus an optional GNINA "
            "rescore) only docks the batch active learning selects. "
            "Runs `chemflow active-learn`."))

        cfg_row = QHBoxLayout()
        cfg_row.addWidget(QLabel("Config:"))
        self.config = PathField("al.yaml", mode="save", save_filter="YAML (*.yaml *.yml)")
        self.config.setText("al.yaml")
        cfg_row.addWidget(self.config, 1)
        layout.addLayout(cfg_row)

        # --- Build the per-node widgets (reused by the config panel) ----------
        self._build_library_widgets()
        self._build_acquire_widgets()
        self._build_oracle_widgets()
        self._build_train_widgets()
        self._build_predict_widgets()
        self._build_final_widgets()

        # --- Workflow node strip ---------------------------------------------
        self._nodes = [
            ("library", "Chemical\nlibrary", False),
            ("seed", "① Seed\ngeneration", False),
            ("oracle", "② Docking\n+ rescore", False),
            ("train", "③ ML —\ntrain", True),
            ("acquire", "④ ML —\nlibrary slice", False),
            ("predict", "⑤ ML —\npredict", True),
            ("final", "Final\nscreening", True),
        ]
        strip = QHBoxLayout()
        strip.setSpacing(4)
        self._btn_group = QButtonGroup(self)
        self._btn_group.setExclusive(True)
        self._stack = QStackedWidget()
        page_builders = {
            "library": self._library_page,
            "seed": self._seed_page,
            "oracle": self._oracle_page,
            "train": self._train_page,
            "acquire": self._acquire_page,
            "predict": self._predict_page,
            "final": self._final_page,
        }
        loop_keys = {"oracle", "train", "acquire", "predict"}

        # The dock→train→acquire→predict steps repeat each round, so draw them
        # inside a dashed "loop box" carrying the Rounds control.
        loop_frame = QFrame()
        loop_frame.setObjectName("LoopBox")
        loop_frame.setStyleSheet("#LoopBox{border:2px dashed #2bb79a;border-radius:12px;}")
        loop_frame.setMinimumHeight(190)
        lf = QVBoxLayout(loop_frame)
        lf.setContentsMargins(18, 12, 18, 18)
        lf.setSpacing(12)
        loop_head = QHBoxLayout()
        loop_title = QLabel("⟳ Active-learning loop   ×")
        loop_title.setStyleSheet("color:#0f766e;font-weight:700;")
        loop_head.addWidget(loop_title)
        loop_head.addWidget(self.rounds)
        loop_head.addWidget(QLabel("rounds"))
        loop_head.addStretch()
        # Batch acquisition governs every round rather than one step of it, so it
        # leads the box; the round count and the steps follow underneath.
        self._btn_acquisition = QPushButton("⚙ Batch\nacquisition")
        self._btn_acquisition.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_acquisition.setToolTip(
            "How each round picks its batch out of the library predictions: how many "
            "compounds, by which rule (ucb / greedy / thompson / random), the "
            "exploration weight, the per-cluster cap, and the per-metric funnel.")
        self._btn_acquisition.setStyleSheet(
            "QPushButton{border:1px solid #2bb79a;border-radius:8px;background:#ffffff;"
            "color:#0f766e;font-weight:700;padding:4px 12px;}"
            "QPushButton:hover{background:#e6fffa;}"
            "QPushButton:checked{background:#2bb79a;color:#ffffff;}")
        self._btn_acquisition.setCheckable(True)
        self._btn_acquisition.setMinimumSize(132, 60)
        # Its own row inside the box, with room for the sentence: the rule governs
        # every round, so it should read like a banner over the steps, not like one
        # more control crammed next to the round count.
        acq_row = QHBoxLayout()
        acq_row.setSpacing(14)
        self.acquisition_summary = QLabel()
        self.acquisition_summary.setWordWrap(True)
        self.acquisition_summary.setStyleSheet("color:#0f766e;")
        acq_label = QLabel("⚙ Batch acquisition:")
        acq_label.setStyleSheet("color:#0f766e;font-weight:700;")
        acq_row.addWidget(acq_label)
        acq_row.addWidget(self.acquisition_summary, 1)
        lf.addLayout(acq_row)
        lf.addLayout(loop_head)
        loop_strip = QHBoxLayout()
        loop_strip.setSpacing(10)
        loop_strip.setContentsMargins(0, 6, 0, 0)
        loop_strip.setSpacing(4)
        lf.addLayout(loop_strip)

        main_count = 0
        loop_frame_added = False

        def _add_main(widget):
            nonlocal main_count
            if main_count:
                a = QLabel("→")
                a.setStyleSheet("color:#94a3b8;font-size:18px;")
                strip.addWidget(a)
            strip.addWidget(widget)
            main_count += 1

        for i, (key, label, optional) in enumerate(self._nodes):
            btn = self._make_node_button(key, label)
            self._btn_group.addButton(btn, i)
            self._node_buttons[key] = btn
            self._stack.addWidget(page_builders[key](key, optional))
            if key in loop_keys:
                if not loop_frame_added:
                    _add_main(loop_frame)
                    loop_frame_added = True
                if loop_strip.count():
                    a = QLabel("→")
                    a.setStyleSheet("color:#2bb79a;font-size:16px;")
                    loop_strip.addWidget(a)
                loop_strip.addWidget(btn)
                if key == "oracle":
                    a = QLabel("→")
                    a.setStyleSheet("color:#2bb79a;font-size:16px;")
                    loop_strip.addWidget(a)
                    loop_strip.addWidget(self._btn_acquisition)
            else:
                _add_main(btn)
        back = QLabel("↺")
        back.setStyleSheet("color:#2bb79a;font-size:20px;font-weight:700;")
        back.setToolTip("Repeats back to ① Oracle each round until budget/convergence.")
        loop_strip.addWidget(back)
        strip.addStretch()
        layout.addLayout(strip)
        # Batch acquisition is not a step of the round — it is the rule the round
        # obeys — so it gets its own panel reached from the loop header, sharing the
        # button group so only one panel is ever highlighted.
        acq_index = self._stack.count()
        self._stack.addWidget(self._acquisition_page())
        self._btn_group.addButton(self._btn_acquisition, acq_index)
        self._node_buttons["acquisition"] = self._btn_acquisition
        self._btn_group.idClicked.connect(self._stack.setCurrentIndex)
        self._node_buttons["library"].setChecked(True)

        panel = QFrame()
        panel.setObjectName("Card")
        panel.setStyleSheet("#Card{border:1px solid #e2e8f0;border-radius:10px;}")
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(16, 12, 16, 16)
        pl.addWidget(self._stack)
        layout.addWidget(panel)

        # --- Global run settings ---------------------------------------------
        layout.addWidget(self._section("Run settings"))
        s0 = QHBoxLayout()
        s0.addWidget(QLabel("Output dir:"))
        self.workdir = PathField("output directory (Browse to choose where outputs go)",
                                 mode="directory")
        self.workdir.setText(str(Path.cwd()))
        self.workdir.edit.setToolTip("All prepared files and results go into <Output dir>/<Job name>/. "
                                     "Defaults to where the app launched — Browse to change it.")
        s0.addWidget(self.workdir, 1)
        s0.addWidget(QLabel("Job name:"))
        self.job_name = QLineEdit("al_run")
        self.job_name.setMaximumWidth(150)
        self.job_name.setToolTip("Folder created under the Output dir; all files for this job go there.")
        s0.addWidget(self.job_name)
        layout.addLayout(s0)
        s1 = QHBoxLayout()
        s1.addWidget(QLabel("Random seed:"))
        self.rng_seed = self._spin(0, 0, 2_147_483_647)
        self.rng_seed.setMaximumWidth(110)
        self.rng_seed.setToolTip(
            "Seeds everything random in the run: the round-0 draw, thompson/random "
            "acquisition, the gate's audit sample, and the per-round library sample. "
            "Change it to repeat the campaign independently; keep it to reproduce "
            "one. (Model seeds are separate — one per ensemble member, from the "
            "Train node.)")
        s1.addWidget(self.rng_seed)
        s1.addWidget(QLabel("Clean up each round:"))
        self.cleanup = NoScrollComboBox()
        for label, value in (("keep everything", "none"),
                             ("old predictions", "preds"),
                             ("poses / work dirs", "work"),
                             ("predictions + poses", "all")):
            self.cleanup.addItem(label, value)
        self.cleanup.setToolTip(
            "A round leaves two kinds of bulk behind.\n"
            "  • old predictions — preds.csv has one row per LIBRARY compound (tens of GB "
            "at 10^8-10^9) and is dead once the next batch is chosen. Regenerating one is a "
            "predict run; no docking is repeated. A cleaned round leaves a marker so a "
            "resumed job does not retrain it.\n"
            "  • poses / work dirs — round_NN/oracle_*/ and gate/. Cheap to delete, "
            "expensive to recreate, and you need them for MM-GBSA, clustering or PyMOL.\n"
            "Scores, batches, labels.csv and model checkpoints are never deleted.")
        s1.addWidget(self.cleanup)
        s1.addWidget(QLabel("keep last"))
        self.cleanup_keep = self._spin(1, 1, 20)
        self.cleanup_keep.setMaximumWidth(70)
        self.cleanup_keep.setToolTip("How many recent rounds keep their preds.csv.")
        s1.addWidget(self.cleanup_keep)
        s1.addStretch()
        layout.addLayout(s1)

        layout.addLayout(self._run_target_row())

        # --- Actions ----------------------------------------------------------
        btns = QHBoxLayout()
        self._btn_scaffold = action_button("Scaffold helpers")
        self._btn_generate = action_button("Write config")
        self._btn_dry = action_button("Dry run")
        self._btn_run = action_button("Run")
        self._btn_scaffold.clicked.connect(lambda: self._scaffold())
        self._btn_generate.clicked.connect(lambda: self._write_config())
        self._btn_dry.clicked.connect(lambda: self._run(dry=True))
        self._btn_run.clicked.connect(lambda: self._run(dry=False))
        for b in (self._btn_scaffold, self._btn_generate,
                  self._btn_dry, self._btn_run):
            btns.addWidget(b)
        btns.addStretch()
        layout.addLayout(btns)

        self.status = QLabel("Click a node to configure it, then Write config → Dry run → Run.")
        self.status.setObjectName("Muted")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addStretch()

        self._on_library_preset(self.library_preset.currentText())

    def _run_target_row(self) -> QVBoxLayout:
        """Where Run sends the loop: this machine, or a SLURM job.

        The loop driver BLOCKS — it docks, waits, trains, predicts, repeats — so
        "HPC" is not a fan-out: it is one allocation that holds the cores the
        oracle's subjobs run on (``-HOST localhost:N``) and, optionally, a GPU for
        the surrogate. Pressing Run locally on a login node would do the docking
        on the login node, which is the mistake this row exists to prevent.
        """
        box = QVBoxLayout()
        row = QHBoxLayout()
        row.addWidget(QLabel("Run on:"))
        self.run_on = NoScrollComboBox()
        self.run_on.addItem("this machine (Activity console)", "local")
        self.run_on.addItem("HPC — one SLURM job (sbatch)", "hpc")
        self.run_on.setToolTip(
            "this machine: the loop runs as a child of the app and stops if you "
            "close it — fine for a dry run or a smoke test, wrong for a campaign "
            "(and on a login node it would dock there).\n"
            "HPC: write the loop's sbatch script next to the config and submit it. "
            "One job holds the whole campaign; `sjobs` shows one line.")
        row.addWidget(self.run_on)

        self.hpc_row = QWidget()
        hl = QHBoxLayout(self.hpc_row)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.addWidget(QLabel("Stages:"))
        self.stage_jobs = NoScrollComboBox()
        self.stage_jobs.addItem("one job for everything", "inline")
        self.stage_jobs.addItem("a job per stage (dock / rescore / train)", "submit")
        self.stage_jobs.setToolTip(
            "one job: the driver's allocation has to be sized for the greediest "
            "stage — 32 cores AND a GPU, held for the whole campaign, with the GPU "
            "idle while Glide runs.\n"
            "a job per stage: docking, rescoring and training are each submitted "
            "with sbatch --wait, so each asks for what it needs and this job only "
            "orchestrates (the al-cpu-driver preset). Costs a queue wait per stage "
            "per round. The cheap stages — seed, acquire, fetch, select — always "
            "run in the driver.")
        self.stage_jobs.setCurrentIndex(1)        # per stage: the cheaper shape,
                                                  # and what al-cpu-driver assumes
        self.stage_jobs.currentIndexChanged.connect(
            lambda _i: self._on_stage_jobs())
        hl.addWidget(self.stage_jobs)
        hl.addWidget(QLabel("Preset:"))
        self.hpc_preset = NoScrollComboBox()
        self.hpc_preset.addItems(_hpc_preset_names())
        self.hpc_preset.setToolTip(
            "Allocations from src/hpc/presets/active_learning.yaml (override them "
            "for this cluster in env/hpc.yaml under `active_learning:`). Choosing "
            "one fills the fields; edit any of them afterwards.")
        hl.addWidget(self.hpc_preset)
        hl.addWidget(QLabel("partition:"))
        self.hpc_partition = QLineEdit()
        self.hpc_partition.setMaximumWidth(80)
        hl.addWidget(self.hpc_partition)
        hl.addWidget(QLabel("cpus:"))
        self.hpc_cpus = self._spin(32, 1, 256)
        self.hpc_cpus.setMaximumWidth(70)
        self.hpc_cpus.setToolTip(
            "--cpus-per-task. This is what the Glide/LigPrep subjobs get, so it "
            "should be at least the CPU number on the ⚁ Oracle node.")
        hl.addWidget(self.hpc_cpus)
        hl.addWidget(QLabel("mem:"))
        self.hpc_mem = QLineEdit()
        self.hpc_mem.setMaximumWidth(70)
        hl.addWidget(self.hpc_mem)
        hl.addWidget(QLabel("time:"))
        self.hpc_time = QLineEdit()
        self.hpc_time.setMaximumWidth(100)
        self.hpc_time.setToolTip("Walltime for the WHOLE campaign, not one round. "
                                 "The loop resumes from its last finished round, so "
                                 "a job that runs out of time can be resubmitted.")
        hl.addWidget(self.hpc_time)
        hl.addWidget(QLabel("gpus:"))
        self.hpc_gpus = self._spin(1, 0, 8)
        self.hpc_gpus.setMaximumWidth(60)
        self.hpc_gpus.setToolTip(
            "For Chemprop and a GNINA rescore. It idles while docking runs — that "
            "is the cost of one allocation. 0 trains on CPU.")
        hl.addWidget(self.hpc_gpus)
        self.hpc_gpu_type = NoScrollComboBox()
        self.hpc_gpu_type.setEditable(True)
        self.hpc_gpu_type.addItems(_hpc_gpu_types())
        self.hpc_gpu_type.setMaximumWidth(110)
        self.hpc_gpu_type.setToolTip("--gres GPU type; empty = any GPU.")
        hl.addWidget(self.hpc_gpu_type)
        hl.addWidget(QLabel("lscratch:"))
        self.hpc_lscratch = self._spin(400, 0, 3200)
        self.hpc_lscratch.setMaximumWidth(80)
        self.hpc_lscratch.setToolTip(
            "GB of node-local scratch ($SCHRODINGER_TMPDIR). Wiped with the job.")
        hl.addWidget(self.hpc_lscratch)
        hl.addStretch()
        row.addWidget(self.hpc_row, 1)
        row.addStretch()
        box.addLayout(row)

        # Per-stage resources. Only shown when the stages are submitted, because
        # otherwise they describe jobs that will never exist.
        self.stage_row = QWidget()
        sl = QHBoxLayout(self.stage_row)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(QLabel("Stage jobs — dock:"))
        self.stage_dock_mem = QLineEdit("120g")
        self.stage_dock_mem.setMaximumWidth(70)
        sl.addWidget(self.stage_dock_mem)
        self.stage_dock_time = QLineEdit("2-00:00:00")
        self.stage_dock_time.setMaximumWidth(100)
        sl.addWidget(self.stage_dock_time)
        sl.addWidget(QLabel("lscratch:"))
        self.stage_dock_lscratch = self._spin(400, 0, 3200)
        self.stage_dock_lscratch.setMaximumWidth(80)
        self.stage_dock_lscratch.setToolTip(
            "Node-local scratch for the DOCKING job ($SCHRODINGER_TMPDIR). The "
            "driver itself needs none.")
        sl.addWidget(self.stage_dock_lscratch)
        sl.addWidget(QLabel("   train/rescore:"))
        self.stage_gpu_type = NoScrollComboBox()
        self.stage_gpu_type.setEditable(True)
        self.stage_gpu_type.addItems(_hpc_gpu_types())
        self.stage_gpu_type.setMaximumWidth(110)
        self.stage_gpu_type.setToolTip(
            "GPU for the two model stages, e.g. a100. Empty = any GPU.")
        sl.addWidget(self.stage_gpu_type)
        self.stage_gpu_mem = QLineEdit("64g")
        self.stage_gpu_mem.setMaximumWidth(70)
        sl.addWidget(self.stage_gpu_mem)
        self.stage_gpu_time = QLineEdit("12:00:00")
        self.stage_gpu_time.setMaximumWidth(100)
        self.stage_gpu_time.setToolTip(
            "Walltime per training / rescore job — one round's worth, not the "
            "campaign's.")
        sl.addWidget(self.stage_gpu_time)
        sl.addWidget(self._hint("the docking job takes its CPU count from the "
                                "⚁ Oracle node"))
        sl.addStretch()
        box.addWidget(self.stage_row)

        self.hpc_note = QLabel()
        self.hpc_note.setObjectName("Muted")
        self.hpc_note.setWordWrap(True)
        box.addWidget(self.hpc_note)

        for field in (self.stage_dock_mem, self.stage_dock_time, self.stage_gpu_mem,
                      self.stage_gpu_time):
            field.textChanged.connect(lambda _t: self._refresh_run_target())
        self.stage_gpu_type.currentTextChanged.connect(
            lambda _t: self._refresh_run_target())
        self.stage_dock_lscratch.valueChanged.connect(
            lambda _v: self._refresh_run_target())
        self.hpc_preset.currentTextChanged.connect(self._apply_hpc_preset)
        self.run_on.currentTextChanged.connect(lambda _t: self._refresh_run_target())
        for w, sig in ((self.hpc_cpus, "valueChanged"), (self.hpc_gpus, "valueChanged"),
                       (self.hpc_time, "textChanged")):
            getattr(w, sig).connect(lambda _v: self._refresh_run_target())
        self._apply_hpc_preset(self.hpc_preset.currentText())
        return box

    def _on_stage_jobs(self) -> None:
        """Submitting every heavy stage means the driver wants a different size."""
        if self.stage_jobs.currentData() == "submit":
            idx = self.hpc_preset.findText("al-cpu-driver")
            if idx >= 0 and self.hpc_preset.currentText() != "al-cpu-driver":
                self.hpc_preset.setCurrentIndex(idx)   # fires _apply_hpc_preset
                return
        self._refresh_run_target()

    def _apply_hpc_preset(self, name: str) -> None:
        """Fill the allocation fields from the chosen preset."""
        try:
            from hpc import presets

            res = presets.resources("active_learning", name or None)
        except Exception:
            return
        self.hpc_partition.setText(res.partition)
        self.hpc_cpus.setValue(int(res.cpus_per_task or 1))
        self.hpc_mem.setText(str(res.mem or ""))
        self.hpc_time.setText(str(res.time or ""))
        self.hpc_gpus.setValue(int(res.gpus or 0))
        self.hpc_gpu_type.setCurrentText(str(res.gpu_type or ""))
        try:
            self.hpc_lscratch.setValue(int(str(res.extra.get("lscratch", 0)) or 0))
        except (TypeError, ValueError):
            pass
        self._refresh_run_target()

    def run_target(self) -> str:
        return self.run_on.currentData() or "local"

    def _refresh_run_target(self) -> None:
        """Show the allocation only for HPC, and say what Run will do."""
        hpc = self.run_target() == "hpc"
        per_stage = hpc and self.stage_jobs.currentData() == "submit"
        if getattr(self, "hpc_row", None) is not None:
            self.hpc_row.setVisible(hpc)
        if getattr(self, "stage_row", None) is not None:
            self.stage_row.setVisible(per_stage)
        if getattr(self, "_btn_run", None) is not None:
            self._btn_run.setText("Submit (sbatch)" if hpc else "Run")
        if getattr(self, "hpc_note", None) is None:
            return
        if not hpc:
            self.hpc_note.setText(
                "→ Run executes `chemflow active-learn run` in the Activity console, "
                "on this machine, for as long as the campaign takes. Closing the app "
                "kills it.")
            return
        asked = (self.vsw_cpus.value()
                 if getattr(self, "vsw_cpus", None) is not None
                 and self.current_engine() in ("vsw", "glide") else 0)
        per_stage = self.stage_jobs.currentData() == "submit"
        warn = ""
        if asked and asked > self.hpc_cpus.value() and not per_stage:
            warn = (f"  ⚠ the Oracle node asks Schrodinger for {asked} processes but "
                    f"this job holds {self.hpc_cpus.value()} — they would "
                    "oversubscribe the node.")
        if self.hpc_gpus.value() == 0 and not per_stage \
                and getattr(self, "rescore_on", None) is not None \
                and self.rescore_enabled():
            warn += "  ⚠ the GNINA rescore needs a GPU but this allocation asks for none."
        if per_stage:
            warn += (f"  Docking ({asked or self.hpc_cpus.value()} cpu), rescoring and "
                     f"training ({self.stage_gpu_type.currentText().strip() or 'any'} "
                     "GPU) are submitted separately, so this job only orchestrates "
                     f"({self.hpc_cpus.value()} cpu is plenty).")
        elif self.hpc_gpus.value() == 0:
            warn += ("  ⚠ no GPU in this allocation, so Chemprop would train on CPU — "
                     "switch Stages to 'a job per stage'.")
        self.hpc_note.setText(
            f"→ Writes {self.job_name.text().strip() or 'al_run'}.sh next to the config "
            f"and submits it: one {self.hpc_time.text().strip() or 'walltime'} job with "
            f"{self.hpc_cpus.value()} cpu(s) running every round. Dry run prints the "
            f"script without queueing it.{warn}")

    def _stage_resources(self) -> dict:
        """What each submitted stage asks SLURM for.

        Docking inherits the Oracle node's CPU count — those are the same
        processes, and letting the two disagree is how a job ends up
        oversubscribed. The two model stages share one GPU spec, since they run
        the same kind of work for a few minutes a round.
        """
        if self.stage_jobs.currentData() != "submit":
            return {}
        gpu_type = self.stage_gpu_type.currentText().strip()
        gpu = {"cpus": 8,
               "mem": self.stage_gpu_mem.text().strip() or "64g",
               "time": self.stage_gpu_time.text().strip() or "12:00:00",
               "gres": f"gpu:{gpu_type}:1" if gpu_type else "gpu:1"}
        dock = {"cpus": (self.vsw_cpus.value()
                         if self.current_engine() in ("vsw", "glide")
                         else self.hpc_cpus.value()),
                "mem": self.stage_dock_mem.text().strip() or "120g",
                "time": self.stage_dock_time.text().strip() or "2-00:00:00"}
        scratch = self.stage_dock_lscratch.value()
        if scratch:
            dock["gres"] = f"lscratch:{scratch}"
        if self.current_engine() in ("gnina", "diffdock", "boltz2"):
            # These engines ARE the GPU work; docking is not a CPU stage for them.
            dock = dict(gpu, cpus=dock["cpus"], time=dock["time"])
        out = {"dock": dock, "train": gpu}
        if self.rescore_enabled():
            out["rescore"] = gpu
        return out

    def _hpc_flags(self) -> list[str]:
        """The allocation as `active-learn submit` flags."""
        return [
            "--preset", self.hpc_preset.currentText(),
            "--job-name", (self.job_name.text().strip() or "al_run"),
            "--partition", self.hpc_partition.text().strip(),
            "--cpus", str(self.hpc_cpus.value()),
            "--mem", self.hpc_mem.text().strip(),
            "--time", self.hpc_time.text().strip(),
            "--gpus", str(self.hpc_gpus.value()),
            "--gpu-type", self.hpc_gpu_type.currentText().strip(),
            "--lscratch", str(self.hpc_lscratch.value()),
        ]


    # ======================================================================
    # Node strip
    # ======================================================================
    def _select_node(self, key: str) -> None:
        """Show one node's page, as if its button in the strip had been clicked."""
        button = self._node_buttons.get(key)
        if button is None:
            return
        button.setChecked(True)
        index = self._btn_group.id(button)
        if index >= 0:
            self._stack.setCurrentIndex(index)

    def _make_node_button(self, key: str, label: str) -> QPushButton:
        accent = _ACCENTS.get(key, "#94a3b8")
        btn = QPushButton(label)
        btn.setCheckable(True)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setMinimumSize(104, 60)
        btn.setStyleSheet(
            f"QPushButton{{border:2px solid {accent};border-radius:10px;"
            f"background:#ffffff;color:#0f172a;font-weight:600;padding:4px;}}"
            f"QPushButton:checked{{background:{accent};color:#ffffff;}}"
            f"QPushButton:disabled{{border-color:#cbd5e1;color:#cbd5e1;}}")
        return btn

    def _refresh_node_style(self, key: str) -> None:
        """Dim a node button when its step is excluded."""
        btn = self._node_buttons.get(key)
        cb = self._node_enabled.get(key)
        if btn is None or cb is None:
            return
        on = cb.isChecked()
        btn.setText(btn.text())  # no-op keep
        f = btn.font()
        f.setStrikeOut(not on)
        btn.setFont(f)

    # ======================================================================
    # Per-node widgets
    # ======================================================================
    def _build_library_widgets(self) -> None:
        self.library_preset = NoScrollComboBox()
        self.library_preset.addItems(["enamine_real", "zinc20", "custom"])
        self.library_preset.setToolTip(
            "Vendor preset fills the shard glob + SMILES/id columns:\n"
            "  enamine_real = screen_db/enamine_real/*.cxsmiles.bz2\n"
            "  zinc20       = screen_db/zinc20/*.smi\n"
            "  custom       = type your own glob / Browse")
        self.library = QLineEdit("screen_db/enamine_real/*.cxsmiles.bz2")
        self.library.setToolTip("Sharded library files (SMILES + id per line; .bz2/.gz ok).")
        # Only meaningful for a custom library: the presets carry their own column
        # positions, and writing these unconditionally would override them.
        self.library_smiles_col = self._spin(0, 0, 50)
        self.library_smiles_col.setMaximumWidth(60)
        self.library_smiles_col.setToolTip(
            "0-based column holding the SMILES in a custom SMILES table. The vendor "
            "presets set this themselves, and a converted SDF/CSV is always "
            "'SMILES<TAB>id', so you only need it for a hand-made table whose "
            "columns sit elsewhere.")
        self.library_id_col = self._spin(1, 0, 50)
        self.library_id_col.setMaximumWidth(60)
        self.library_id_col.setToolTip(
            "0-based column holding the compound id. Get these two the wrong way "
            "round and the screen will happily dock the ids.")
        self._lib_browse = QPushButton("Browse…")
        self._lib_browse.setToolTip("Custom library: locate a folder of shards or pick files.")
        _menu = QMenu(self._lib_browse)
        _menu.addAction("Choose folder…", self._browse_library_folder)
        _menu.addAction("Choose files…", self._browse_library_files)
        self._lib_browse.setMenu(_menu)
        self._PRESET_GLOBS = {
            "enamine_real": "screen_db/enamine_real/*.cxsmiles.bz2",
            "zinc20": "screen_db/zinc20/*.smi",
        }
        self._PRESET_EXTS = {
            "enamine_real": ["cxsmiles.bz2", "cxsmiles.gz", "cxsmiles"],
            "zinc20": ["smi", "smi.gz", "smi.bz2"],
        }
        self.library_preset.currentTextChanged.connect(self._on_library_preset)

    def _build_acquire_widgets(self) -> None:
        self.strategy = NoScrollComboBox()
        self.strategy.addItems(["ucb", "greedy", "thompson", "random"])
        self.strategy.setToolTip("ucb/thompson use surrogate uncertainty (explore); greedy = exploit.")
        self.seed_method = NoScrollComboBox()
        self.seed_method.addItems(["diverse", "random", "scaffold"])
        self.seed_method.setToolTip(
            "Round-0 selection: diverse = MaxMin fingerprint pick (default), "
            "random = fast offset sample, scaffold = Butina cluster representatives.")
        self.seed_pool = self._spin(0, 0, 50_000_000)
        self.seed_pool.setToolTip("Oversample the diverse/scaffold pick draws from (0 = ~20x seed size).")
        self.seed_size = self._spin(10000, 1, 10_000_000)
        self.seed_size.setToolTip(
            "How many compounds round 0 DOCKS, before any model exists. Compounds "
            "from your file that already carry scores do not count against it — they "
            "cost no docking, so the draw still fetches this many fresh ones.")
        self.rounds = self._spin(5, 1, 100)
        self.rounds.setToolTip("Active-learning iterations: how many times the loop "
                               "(acquire → dock → train → predict) repeats.")
        # --- Round-0 source: the library, or a file of your own -------------
        # Two file pickers used to sit here unlabelled ("Force-include", "Their
        # scores") with no indication of which was needed when. They are now a
        # mode choice, with each field named after the thing it holds and a live
        # sentence underneath saying what round 0 will actually do.
        self.seed_source = QButtonGroup(self)
        self.seed_src_library = QRadioButton(
            "Sample the chemical library (+ my compounds, if I give a file)")
        self.seed_src_file = QRadioButton("Use ONLY the compounds in my file")
        self.seed_src_library.setChecked(True)
        self.seed_source.addButton(self.seed_src_library, 0)
        self.seed_source.addButton(self.seed_src_file, 1)
        self.seed_src_library.setToolTip(
            "Round 0 is drawn from the library with the method on the right, and the "
            "compounds in the file below — if you give one — are COMBINED with that "
            "draw. Tick 'I already docked them' and the ones that carry scores are "
            "not docked again; the sampled compounds still are.")
        self.seed_src_file.setToolTip(
            "Round 0 is exactly the compounds in your file — the library is not read "
            "at all (config key: seed_from_include).")
        self.seed_source.idToggled.connect(lambda _i, _b: self._refresh_seed())

        self.seed_include = PathField(
            "your compounds: a .csv with a 'smiles' column — score columns in the "
            "same file are used automatically", mode="file")
        self.seed_include.setToolTip(
            "A reference series, in-house compounds, literature hits, or the output of "
            "an earlier campaign — whatever you want round 0 to contain.\n"
            "ONE file does everything: a .csv (or .tsv) with a smiles column "
            "(smiles / smi / canonical_smiles / isomeric_smiles / cxsmiles), an id "
            "column when you have one, and — if these compounds were already docked — "
            "a column per score (docking_score, cnn_affinity, …). The score columns "
            "are detected automatically; there is no second file to give.\n"
            "These are NOT labelled as actives: they are docked like any other compound "
            "unless you tick the box below.")
        self.seed_include_docked = QCheckBox("I already docked them — reuse those scores")
        self.seed_include_docked.setToolTip(
            "Tick only if the scores come from the SAME oracle and receptor you "
            "configured on the Oracle node.\n"
            "Those compounds are then TRAINING DATA, not candidates: every row goes "
            "into labels.csv whatever the funnel says, they are removed from the "
            "docking batch, and they do not count against the seed size. Rows in the "
            "file with no score are still docked.")
        self.seed_include_docked.toggled.connect(lambda _b: self._refresh_seed())
        # Sits under the checkbox and says what the file does or does not carry:
        # with one file doing both jobs, this is where "where are the scores?" is
        # answered.
        self.seed_scores_hint = QLabel()
        self.seed_scores_hint.setObjectName("Muted")
        self.seed_scores_hint.setStyleSheet("font-size:11px;")
        self.seed_scores_hint.setWordWrap(True)
        self.seed_summary = QLabel()
        self.seed_summary.setWordWrap(True)
        self.seed_summary.setStyleSheet("color:#2bb79a;font-weight:600;")


    def _refresh_seed(self) -> None:
        """Grey out what the chosen round-0 source does not use, and say what will run."""
        from_file = self.seed_src_file.isChecked()
        docked = self.seed_include_docked.isChecked()
        for w in (self.seed_method, self.seed_pool, self.seed_size):
            w.setEnabled(not from_file)
        # A CSV that already has the score columns IS the scores table — don't make
        # the user hand over the same path twice.
        own = self.seed_include.text().strip()
        self._own_scores = score_columns(own, self.training_targets()) if own else []
        if getattr(self, "seed_scores_hint", None) is not None:
            if self._own_scores and docked:
                self.seed_scores_hint.setText(
                    f"reusing the {', '.join(self._own_scores)} column(s) in "
                    f"{Path(own).name} — those compounds are not docked again")
            elif self._own_scores:
                self.seed_scores_hint.setText(
                    f"{Path(own).name} already has {', '.join(self._own_scores)} — tick "
                    "the box to reuse those scores instead of docking these again")
            elif docked:
                self.seed_scores_hint.setText(
                    f"but {Path(own).name or 'the file'} has no score column, so there "
                    "is nothing to reuse — add one per target, or untick")
            else:
                self.seed_scores_hint.setText("")
        if getattr(self, "seed_note", None) is not None:
            self.seed_note.setVisible(not from_file)
        if getattr(self, "seed_summary", None) is not None:
            self.seed_summary.setText(self._seed_summary())

    def _seed_summary(self) -> str:
        """One sentence: what round 0 will contain, and what will be docked."""
        own = Path(self.seed_include.text().strip()).name
        docked = self.seed_include_docked.isChecked()
        # One file: it is the score table too, when it has the columns.
        scores = own if (docked and getattr(self, "_own_scores", None)) else ""
        if self.seed_src_file.isChecked():
            if not own:
                return "→ Pick your compound file below — round 0 has nothing to dock yet."
            if docked and scores:
                return (f"→ Round 0 = the compounds in {own}, scored by the "
                        f"{', '.join(self._own_scores)} column(s) it already carries. "
                        "Nothing is docked this round — any row missing a score still is — "
                        "so the first docking run is round 1.")
            if docked:
                return (f"→ Round 0 = the compounds in {own}, but it has no score "
                        "column to reuse — add one per target (docking_score, …), or "
                        "untick 'I already docked them'.")
            return f"→ Round 0 = every compound in {own}, all of them docked."
        base = (f"→ Round 0 = {self.seed_size.value():,} compounds sampled from the library "
                f"({self.seed_method.currentText()})")
        if not own:
            return base + "."
        if docked and scores:
            return (base + f", plus the compounds in {own} — which carry their own "
                    f"{', '.join(self._own_scores)}, so those are not re-docked.")
        if docked:
            return base + f", plus {own} — but it has no score column to reuse."
        return base + f", plus the compounds in {own} (docked like the rest)."

    def _build_oracle_widgets(self) -> None:
        # ONE docking engine, then an optional GNINA rescore of its poses. The engine
        # decides the target columns and their direction, so there is nothing to type.
        self.engine = NoScrollComboBox()
        for name, (label, *_rest) in _ENGINE_UI.items():
            self.engine.addItem(label, name)
        self.engine.setMinimumWidth(260)
        self.engine.setToolTip("The docking oracle for every round. Its scores become the "
                               "surrogate's training targets.")

        self.oracle_receptor = PathField("Glide grid .zip", mode="file")
        self.oracle_receptor.edit.textChanged.connect(
            lambda _t: self._refresh_constraints())
        self.oracle_modules = QLineEdit("schrodinger")
        self.oracle_modules.setPlaceholderText("module load … (optional)")
        self.oracle_command = QLineEdit()
        self.oracle_command.setPlaceholderText("override the built-in command (optional)")
        self.oracle_options = QLineEdit()
        self.oracle_options.setToolTip(
            "Extra flags spliced into the built-in command's {options}. REQUIRED for "
            "GNINA, which needs a binding box on top of the receptor.")
        # Schrodinger subjob sizing. VSW/Glide run their subjobs as processes on the
        # node the loop already holds, so these are the numbers that decide how much
        # of the allocation each stage uses.
        # Glide constraints are not free text: a grid carries a .cons file naming
        # every constraint it was built with, and only those are legal in USE_CONS.
        # So the page reads the grid and offers what is in it.
        self.cons_box = QWidget()
        self._cons_layout = QHBoxLayout(self.cons_box)
        self._cons_layout.setContentsMargins(0, 0, 0, 0)
        self.cons_checks: dict = {}
        self.cons_required = NoScrollComboBox()
        self.cons_required.setToolTip(
            "How many of the ticked constraints a pose must satisfy. ALL is the "
            "usual choice; a number turns the group into 'any N of these'.")
        self.cons_note = QLabel()
        self.cons_note.setObjectName("Muted")
        self.cons_note.setStyleSheet("font-size:11px;")
        self.cons_note.setWordWrap(True)
        self.vsw_cpus = self._spin(32, 1, 512)
        self.vsw_cpus.valueChanged.connect(
            lambda _v: (self._refresh_run_target()
                        if getattr(self, "hpc_note", None) is not None else None))
        self.vsw_cpus.setMaximumWidth(80)
        self.vsw_cpus.setToolTip(
            "Glide processes to run at once → -host_glide localhost:N.\n"
            "Request at least this many in the sbatch that runs the loop "
            "(#SBATCH --cpus-per-task=N): Schrodinger will happily start more "
            "subjobs than you hold cores for, and then everything crawls. The run "
            "warns if N exceeds $SLURM_CPUS_PER_TASK.")
        self.vsw_cpus_ligprep = self._spin(8, 1, 512)
        self.vsw_cpus_ligprep.setMaximumWidth(80)
        self.vsw_cpus_ligprep.setToolTip(
            "LigPrep processes → -host_ligprep localhost:N (and -host_mmod).\n"
            "Ligand prep is quick and IO-bound next to docking, so a smaller number "
            "here leaves the cores for Glide without starving the prep stage. "
            "0 or equal to the Glide count = use the same for both.")
        for w in (self.vsw_cpus, self.vsw_cpus_ligprep):
            w.valueChanged.connect(lambda _v: self._on_engine_changed())
        self.oracle_pass = QLineEdit("100%")
        self.oracle_pass.setMaximumWidth(90)
        self.oracle_pass.setToolTip(
            "Funnel: how many of the docked batch's top-scoring compounds go on to the "
            "GNINA rescore pass — '100%' (default, rescore everything), '25%', or a count "
            "like 500. Only matters when rescoring is on.")

        self.rescore_on = QCheckBox("Rescore the docked poses with GNINA's CNN")
        self.rescore_on.setChecked(True)
        self.rescore_on.setToolTip(
            "A second, cheap pass over the poses the docking engine just produced: GNINA "
            "scores them without re-searching. It adds cnn_affinity and cnn_score as extra "
            "training targets, which is what makes the surrogate MULTITASK — two views of "
            "the same pose, one physics-based and one learned.\n"
            "Switched off automatically for engines that expose no poses (Vina, Boltz-2) "
            "and for GNINA itself, which already reports both columns.")
        self.rescore_receptor = PathField("receptor .pdb with hydrogens "
                                          "(blank for Glide/VSW: split from the pose file)",
                                          mode="file")
        self.rescore_options = QLineEdit()
        self.rescore_options.setPlaceholderText('e.g. --gnina-cnn crossdock_default2018 (optional)')
        self.rescore_modules = QLineEdit()
        self.rescore_modules.setPlaceholderText("module load … (optional)")

        # --- what a round leaves behind, and what it refuses to learn from ----
        self.keep_positive = QCheckBox("Keep compounds whose docking score is ≥ 0")
        self.keep_positive.setChecked(False)
        self.keep_positive.setToolTip(
            "A score at or above zero means the compound did not fit the site — the "
            "number is an artefact of the scoring function, not a measurement. "
            "Unticked (the default) those values are dropped from the training "
            "table; the compounds stay on the docked list, so acquisition never "
            "offers them again.")
        self.extract_poses = QCheckBox("poses SDF")
        self.extract_poses.setChecked(True)
        self.extract_poses.setToolTip(
            "One SDF per round carrying every pose with its ligand_id, smiles and "
            "scores as properties — what you open in PyMOL or feed to MM-GBSA. "
            "Schrodinger pose-viewer files are split into receptor + ligands first.")
        self.extract_receptor = QCheckBox("receptor PDB")
        self.extract_receptor.setChecked(True)
        self.extract_receptor.setToolTip(
            "The receptor as it came out of the pose file, once per round.")
        self.poses_name = QLineEdit("poses_round{number}.sdf")
        self.receptor_pdb_name = QLineEdit("receptor_round{number}.pdb")
        self.docking_csv_name = QLineEdit("docking_round{number}.csv")
        for w, tip in ((self.poses_name, "SDF name"),
                       (self.receptor_pdb_name, "PDB name"),
                       (self.docking_csv_name,
                        "flat table of this round's numbers: ligand_id, smiles, "
                        "every metric")):
            w.setMaximumWidth(220)
            w.setToolTip(f"{tip}. {{number}} becomes the round index.")

        self.primary_metric = NoScrollComboBox()
        self.primary_metric.setToolTip(
            "Which predicted target the final ordering uses. The others still train "
            "the surrogate as auxiliary (multitask) targets, and the funnel above can "
            "narrow by several in turn before this ordering applies.")
        self.engine.currentIndexChanged.connect(lambda _i: self._on_engine_changed())
        self.rescore_on.toggled.connect(lambda _b: self._refresh_oracle())

    def _build_train_widgets(self) -> None:
        self.train_config = PathField(
            "optional: your own chemprop .toml — leave empty to use ChemFlow's defaults",
            mode="file")
        self.train_config.setToolTip(
            "Leave this EMPTY and the loop writes a complete chemprop config itself, using "
            "the settings on this page. Point it at a TOML only when you need something "
            "those settings do not cover (a custom split, featurizers, loss). Either way "
            "the file that actually ran is saved as <round>/model/conf_chemprop.toml.")
        # The handful of hyperparameters worth touching per project. They are written
        # into the TOML as train_overrides, so nobody has to edit TOML to change an
        # epoch count. Defaults match the built-in template.
        self.train_epochs = self._spin(150, 1, 10_000)
        self.train_epochs.setMaximumWidth(90)
        self.train_epochs.setToolTip("Maximum epochs; early stopping usually ends it sooner.")
        # How much of labels.csv a round actually trains on.
        self.train_sample = self._spin(0, 0, 100_000_000)
        self.train_sample.setMaximumWidth(120)
        self.train_sample.setToolTip(
            "Cap the training table at this many compounds per round. 0 = train on "
            "everything docked so far. A cap is worth it once the labels run to "
            "10^5: each round's batch is biased towards one region by construction, "
            "and near-duplicates buy the model nothing.")
        self.train_sample_method = NoScrollComboBox()
        self.train_sample_method.addItem("random", "random")
        self.train_sample_method.addItem("diverse (by scaffold)", "diverse")
        self.train_sample_method.setToolTip(
            "diverse spreads the rows over Bemis-Murcko scaffolds, round-robin — "
            "O(N), unlike MaxMin or Butina, which at 10^5 labels would cost more "
            "than the training run itself.")
        self.train_sample_cluster = self._spin(0, 0, 1000)
        self.train_sample_cluster.setMaximumWidth(80)
        self.train_sample_cluster.setToolTip(
            "At most this many compounds from any one scaffold (0 = no cap). "
            "Only applies to the diverse method.")
        self.train_patience = self._spin(15, 1, 500)
        self.train_patience.setMaximumWidth(80)
        self.train_patience.setToolTip(
            "Stop after this many epochs with no validation improvement.")
        self.train_hidden = self._spin(300, 50, 4000)
        self.train_hidden.setMaximumWidth(90)
        self.train_hidden.setToolTip(
            "Message-passing and FFN width. 300 suits a few tens of thousands of "
            "compounds; 600 overfits fast unless you have far more data.")
        self.train_depth = self._spin(3, 1, 10)
        self.train_depth.setMaximumWidth(70)
        self.train_depth.setToolTip("Message-passing steps (how far information travels).")
        self.train_dropout = self._dspin(0.35, 0.0, 0.9, 0.05)
        self.train_dropout.setToolTip(
            "Regularisation. Raise it when training R² runs far ahead of validation.")
        self.train_batch = self._spin(50, 1, 2048)
        self.train_batch.setMaximumWidth(80)
        self.train_batch.setToolTip("Mini-batch size for SGD — unrelated to the docking batch.")
        self.train_command = QLineEdit("chemflow train chemprop {config}")
        self.train_command.setToolTip("Surrogate training command. Placeholders: "
                                      "{config} (your conf.toml), {labels}, {model}.")
        self.train_models = self._spin(1, 1, 20)
        self.train_models.setMaximumWidth(80)
        self.train_models.setToolTip(
            "Models trained per round → the TOML's ensemble_size. One is enough to rank "
            "compounds; several cost N× GPU time and buy an uncertainty estimate from the "
            "spread between them, which is what UCB and Thompson sampling spend on "
            "exploration. Each lands in <round>/model/model_<i>/best.pt.")
        self.train_restart = NoScrollComboBox()
        self.train_restart.addItem("retrain from scratch", "scratch")
        self.train_restart.addItem("warm start from last round", "warm")
        self.train_restart.setToolTip(
            "From scratch: fresh weights every round. Reproducible, and the model cannot "
            "inherit the blind spots of the round-1 sample — the safer default, and at a "
            "few tens of thousands of compounds training is minutes, not hours.\n"
            "Warm start: initialise from the previous round's model_0/best.pt "
            "(chemprop --checkpoint). Converges in fewer epochs, but each round carries "
            "the last one's bias, and a round is no longer reproducible on its own.")
        self.train_render = QCheckBox("let the loop fill in the TOML")
        self.train_render.setChecked(True)
        self.train_render.setToolTip(
            "On: each round gets a copy of your TOML with dataset_path (labels.csv), "
            "target_column, workdir, seed, ensemble_size and the warm-start checkpoint "
            "filled in — written to <round>/model/conf_chemprop.toml so you can read "
            "exactly what ran. Off: your TOML is passed through untouched and the three "
            "settings here stop applying.")
        self.train_render.toggled.connect(lambda _b: self._refresh_train())
        # Which targets to train on — rebuilt whenever the engine/rescore choice changes.
        self.train_targets_box = QWidget()
        self._train_targets_layout = QHBoxLayout(self.train_targets_box)
        self._train_targets_layout.setContentsMargins(0, 0, 0, 0)
        self.train_target_checks: dict = {}

    def _refresh_train(self) -> None:
        """Enable the loop-owned settings only when the loop writes the TOML."""
        on = self.train_render.isChecked()
        for w in (self.train_models, self.train_restart, self.train_targets_box):
            w.setEnabled(on)

    def _refresh_train_targets(self) -> None:
        """Re-offer one checkbox per target the current oracle setup produces."""
        if not hasattr(self, "_train_targets_layout"):
            return
        wanted = self.training_targets()
        keep = {m: cb.isChecked() for m, cb in self.train_target_checks.items()}
        while self._train_targets_layout.count():
            item = self._train_targets_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.train_target_checks = {}
        for m in wanted:
            cb = QCheckBox(m)
            cb.setChecked(keep.get(m, True))      # new targets default to ON
            cb.setToolTip(f"Train a task on {m}. Unticked, it is still DOCKED and "
                          "recorded in labels.csv — just not learned this run.")
            self._train_targets_layout.addWidget(cb)
            self.train_target_checks[m] = cb
        self._train_targets_layout.addStretch()


    _PREDICT_SHARDED = ('bash predict_shards.sh "{model}" "{library}" "{out}" '
                        '{metric} {chunk} {direction} {top} {part} {sseed}')
    _PREDICT_SINGLE = "chemflow predict --model {model} --library {library} --out {out}"

    def _build_predict_widgets(self) -> None:
        # How the library gets scored. Sharded is the default: a million compounds is
        # ~10-30 min in one process, which is fine until the node hiccups at minute 25
        # or the scheduler parks a long job behind short ones.
        self.predict_mode = NoScrollComboBox()
        self.predict_mode.addItem("sharded (SLURM array, one chemprop call per shard)",
                                  "sharded")
        self.predict_mode.addItem("single command", "single")
        self.predict_mode.setToolTip(
            "sharded — splits the library into tasks of the size below and runs the "
            "scaffolded predict_shards.sh: one chemprop call per task with the whole "
            "ensemble passed together (--model-paths), submitted as an array, waited "
            "on, then merged. Finished shards are skipped on a re-run, so a failed "
            "task costs one shard instead of the round. Press 'Scaffold helpers' once "
            "to write the script into the job folder.\n"
            "single — your own one-shot command. Fine for a small library, and the "
            "only option if you score the library somewhere else."
        )
        self.predict_mode.currentIndexChanged.connect(lambda _i: self._on_predict_mode())
        self.predict_chunk = self._spin(250000, 1000, 50_000_000)
        self.predict_chunk.setMaximumWidth(120)
        self.predict_chunk.setToolTip(
            "Compounds per task. Aim for 10-30 minutes of work: at roughly 1-3k "
            "molecules/s that is ~250k. Smaller tasks backfill sooner but every one "
            "pays ~30-60 s for imports, CUDA init and loading the model, so going "
            "below ~50k mostly buys overhead.")
        self.predict_chunk.valueChanged.connect(lambda _v: self._on_predict_mode())
        self.predict_top = self._spin(0, 0, 1_000_000_000)
        self.predict_top.setMaximumWidth(120)
        self.predict_top.setToolTip(
            "After merging, keep only the best N predictions (0 = keep all).\n"
            "At 10^8 compounds the merged file is tens of GB and acquisition only ever "
            "looks at the good end, so capping it saves real disk. Keep N well above "
            "the batch size, though: compounds already docked are dropped from this "
            "list afterwards, and if the cap is tight the batch comes up short.")
        self.predict_top.valueChanged.connect(lambda _v: self._on_predict_mode())
        # How much of the library each round scores. Three honest choices, because
        # "all of it" and "a million of it" are different jobs.
        self.predict_scope = NoScrollComboBox()
        self.predict_scope.addItem("the whole library", "all")
        self.predict_scope.addItem("a random sample", "sample")
        self.predict_scope.addItem("1/k of it, a different part each round", "parts")
        self.predict_scope.setToolTip(
            "a random sample (the default) — N compounds per round, drawn with a "
            "different seed each round so the model keeps meeting new chemistry. "
            "Successive draws OVERLAP by chance: 1M out of 10M repeats ~10% of its "
            "compounds.\n"
            "the whole library — every compound, every round. The right answer up to "
            "~10^7, where an improving model re-ranking the SAME pool is exactly what "
            "active learning is for; above that it stops being worth the GPU.\n"
            "1/k of it — part (round mod k), split by a hash of the compound id: the "
            "parts are disjoint and together cover the library, so nothing is ever "
            "read twice. Keep k well below the round count or the model never sees "
            "the parts it skipped.")
        # Default to the sample: a full pass over a 10^8-10^9 library every round is
        # the expensive surprise, and the number beside it makes the cost explicit.
        self.predict_scope.setCurrentIndex(1)          # before connecting: no signal
        self.predict_scope.currentIndexChanged.connect(lambda _i: self._on_predict_scope())
        self.predict_scope_n = self._spin(1_000_000, 1, 1_000_000_000)
        self.predict_scope_n.setMaximumWidth(130)
        self.predict_scope_n.valueChanged.connect(lambda _v: self._on_predict_mode())
        self.predict_scope_hint = self._hint("")
        # Funnel over the PREDICTED metrics, one row per target, applied in order
        # before acquisition sees the library. Rebuilt whenever the engine or the
        # rescore choice changes the target list.
        self.predict_filter_box = QWidget()
        self._predict_filter_layout = QHBoxLayout(self.predict_filter_box)
        self._predict_filter_layout.setContentsMargins(0, 0, 0, 0)
        self.predict_filter_rows: dict = {}
        self.predict_command = QLineEdit()
        self.predict_command.setToolTip(
            "Scores EVERY compound in the library. Placeholders: {model} {library} {out}.\n"
            "It must write {out} as a CSV with id,pred — plus sigma (or std/uncertainty) for "
            "UCB/Thompson, smiles to save a library rescan, and cluster if you want the "
            "per-cluster cap below to work.\n"
            "At 10^8+ compounds make this an array job that BLOCKS until every shard is done "
            "(sbatch --wait).")
        # Selection: these decide which compounds the NEXT round docks. They live
        # here, not in Run settings, because they act on what this step predicts.
        self.kappa = self._dspin(1.0, 0.0, 20.0, 0.1)
        self.kappa.setToolTip(
            "UCB exploration weight: rank by pred ± kappa × sigma.\n"
            "0 = pure exploitation (identical to greedy). 1 = balanced. 2+ chases the "
            "model's blind spots — useful in early rounds, wasteful once it has calibrated. "
            "Ignored by greedy and random.")
        self.max_per_cluster = self._spin(0, 0, 10_000)
        self.max_per_cluster.setMaximumWidth(90)
        self.max_per_cluster.setToolTip(
            "Diversity cap: at most N compounds per cluster in a batch, so one "
            "over-represented chemotype cannot eat the round. 0 = off.\n"
            "Requires a 'cluster' column in the prediction CSV — the run says so if it is "
            "missing rather than silently ignoring the cap.")

    def _build_final_widgets(self) -> None:
        """After the loop: score the whole library, dock the best of it for real."""
        self.final_top_n = self._spin(1_000_000, 1, 100_000_000)
        self.final_top_n.setMaximumWidth(130)
        self.final_top_n.setToolTip(
            "How many compounds the final shortlist holds. They are the best "
            "PREDICTED compounds the loop never docked — one million is the usual "
            "ask, which at Glide SP is the big spend of the whole campaign.")
        self.final_dock = QCheckBox("dock + rescore the shortlist")
        self.final_dock.setChecked(True)
        self.final_dock.setToolTip(
            "Runs the same oracle chain as every round — the engine on the \u2461 Oracle "
            "node, and the GNINA rescore if it is on — over the shortlist, so the "
            "campaign ends on measured scores instead of predictions.\n"
            "Unticked, the shortlist is written to final/batch.smi and nothing is docked.")
        self.final_predict = QCheckBox("re-score the library here")
        self.final_predict.setToolTip(
            "Off (default): reuse the predictions the last round already made over the "
            "whole library — same model, no reason to pay twice.\n"
            "On: run the predict step again into final/preds.csv. Needed if the last "
            "round's preds.csv was capped by 'keep best' or removed by cleanup.")
        self.final_same_funnel = QCheckBox("same funnel as the loop")
        self.final_same_funnel.setChecked(True)
        self.final_same_funnel.setToolTip(
            "The shortlist is cut from the same predictions the loop ranks, so by "
            "default it uses the same funnel (set under \u2699 Batch acquisition).\n"
            "Untick to give the shortlist its own: the loop wants a funnel wide "
            "enough to keep exploring, while the final million can afford to be "
            "strict — e.g. 5% by docking score, then 20% of those by CNNscore.")
        self.final_same_funnel.toggled.connect(lambda _b: self._refresh_final())
        self.final_filter_box = QWidget()
        self._final_filter_layout = QHBoxLayout(self.final_filter_box)
        self._final_filter_layout.setContentsMargins(0, 0, 0, 0)
        self.final_filter_rows: dict = {}
        self.final_note = QLabel()
        self.final_note.setWordWrap(True)
        self.final_note.setStyleSheet("color:#6da8ff;font-weight:600;")
        # The final prediction is the one pass over the WHOLE library, so it is
        # the only stage sized in array tasks rather than ratios.
        # The end of the run decides twice on MEASURED numbers: a gate, then an
        # order. Keeping them separate is the point — a composite like CNN_VS
        # ranks well and gates badly.
        self.final_gate_metric = NoScrollComboBox()
        self.final_gate_metric.setToolTip(
            "Drop compounds whose MEASURED value fails this test. CNNscore is a "
            "0..1 probability that the pose is right, so '>= 0.5' removes poses "
            "GNINA does not believe — however good their affinity looks.")
        self.final_gate_rule = QLineEdit(">= 0.5")
        self.final_gate_rule.setMaximumWidth(80)
        self.final_gate_rule.setToolTip(
            "A comparison (>= 0.5, > 0.7, < 0) or a bare number, which means a "
            "minimum. A compound with no value at all fails: not measured is "
            "not the same as passed.")
        self.final_gate_on = QCheckBox("Require")
        self.final_gate_on.setToolTip("Apply the gate to top_hits.csv.")
        self.final_rank_by = NoScrollComboBox()
        self.final_rank_by.setToolTip(
            "What orders the survivors in top_hits.csv. CNN_VS "
            "(CNNscore x CNNaffinity) is GNINA's own virtual-screening score and "
            "the usual answer here; it is a ranking, not a filter.")
        self.final_tasks = self._spin(40, 1, 2000)
        self.final_tasks.setMaximumWidth(80)
        self.final_tasks.setToolTip(
            "SLURM array tasks for the final prediction — one chemprop call each, "
            "the whole ensemble per call. The array is plain 0-N: the scheduler "
            "decides how many run at once.")
        self.final_subsets = self._spin(0, 0, 10_000)
        self.final_subsets.setMaximumWidth(80)
        self.final_subsets.setToolTip(
            "Shards to split the library into (0 = one per task). More, smaller "
            "shards resume better after a preempted task.")
        for w in (self.final_top_n, self.final_dock, self.final_predict,
                  self.final_tasks, self.final_subsets):
            sig = "valueChanged" if hasattr(w, "value") else "toggled"
            getattr(w, sig).connect(lambda _v: self._refresh_final())

    def _refresh_final(self) -> None:
        if getattr(self, "final_note", None) is None:
            return      # the Final node has not been built yet
        n = self.final_top_n.value()
        metric = (self.primary_metric.currentText()
                  if getattr(self, "primary_metric", None) is not None else "the score")
        own = self.final_filter_spec()
        shared = self.predict_filter_spec() if hasattr(self, "predict_filter_rows") else []
        stages = own or shared
        funnel = "".join(f"keep top {s['keep']} by {s['metric']}, " for s in stages)
        if stages and not own:
            funnel = funnel[:-2] + " (the loop's funnel), "
        for w in getattr(self, "final_filter_rows", {}).values():
            w["use"].setEnabled(not self.final_same_funnel.isChecked())
            w["keep"].setEnabled(not self.final_same_funnel.isChecked()
                                 and w["use"].isChecked())
        if self.final_dock.isChecked():
            engine = self.current_engine()
            chain = f"{engine} + GNINA rescoring" if self.rescore_enabled() else engine
            self.final_note.setText(
                f"\u2192 After the last round: rank the whole library by predicted "
                f"{metric}, {funnel}take the best {n:,} never-docked compounds, and run "
                f"{chain} on them. top_hits.csv is then built from measured scores.")
        else:
            self.final_note.setText(
                f"\u2192 After the last round: {funnel}write the best {n:,} predicted "
                "compounds to final/batch.smi and stop. Nothing is docked.")

    # ======================================================================
    # Per-node config pages
    # ======================================================================
    #: node -> the section of al.yaml it writes. Shown under each panel title so
    #: the page and the config can be read against each other without guessing.
    _NODE_SECTION = {
        "library": "top level: library, library_shards, smiles_column, id_column",
        "seed": "stages.seed_generation",
        "oracle": "stages.stage_loop.docking (+ .rescore)",
        "train": "stages.stage_loop.ml",
        "acquire": "stages.stage_loop.ml: predict_size_per_round, fetch_method_from_db",
        "predict": "stages.stage_loop.ml: predict_command",
        "acquisition": "stages.stage_loop.docking: dock_top_n, rank_by",
        "final": "stages.final_screening",
    }

    def _node_page(self, key: str, optional: bool, title: str, rows: list) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(10)
        head = QHBoxLayout()
        lbl = QLabel(title)
        lbl.setStyleSheet(f"font-weight:700;color:{_ACCENTS.get(key, '#0f172a')};font-size:15px;")
        head.addWidget(lbl)
        section = self._NODE_SECTION.get(key)
        if section:
            path = QLabel(f"  → {section}")
            path.setObjectName("Muted")
            path.setStyleSheet("font-family:monospace;")
            head.addWidget(path)
        head.addStretch()
        cb = QCheckBox("Include this step")
        cb.setChecked(True)
        if optional:
            cb.toggled.connect(lambda _=None, k=key: self._refresh_node_style(k))
        else:
            cb.setEnabled(False)
            cb.setToolTip("Required step — always run.")
        self._node_enabled[key] = cb
        head.addWidget(cb)
        v.addLayout(head)
        for row in rows:
            if isinstance(row, QWidget):
                v.addWidget(row)
            else:
                v.addLayout(row)
        v.addStretch()
        return page

    def _labeled(self, text: str, widget: QWidget, stretch: int = 1) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addWidget(QLabel(text))
        row.addWidget(widget, stretch)
        return row

    def _library_page(self, key, optional) -> QWidget:
        lib_row = QHBoxLayout()
        lib_row.addWidget(QLabel("Database:"))
        lib_row.addWidget(self.library_preset)
        lib_row.addWidget(QLabel("Shards (glob):"))
        lib_row.addWidget(self.library, 1)
        lib_row.addWidget(self._lib_browse)
        col_row = QHBoxLayout()
        col_row.addWidget(QLabel("Columns — SMILES:"))
        col_row.addWidget(self.library_smiles_col)
        col_row.addWidget(QLabel("id:"))
        col_row.addWidget(self.library_id_col)
        col_row.addWidget(self._hint("0-based, custom libraries only — the presets "
                                     "and converted SDF/CSV set their own"))
        col_row.addStretch()
        fmt = QHBoxLayout()
        self.library_format = QLabel()
        self.library_format.setWordWrap(True)
        self.library_format.setStyleSheet("color:#94a3b8;font-weight:600;")
        fmt.addWidget(self.library_format, 1)
        self._btn_convert = action_button("Convert now")
        self._btn_convert.setToolTip(
            "Write the SMILES table ahead of the run, next to the source files, so the first "
            "round does not spend a pass on it. The run does this by itself "
            "otherwise, into <job folder>/library/.")
        self._btn_convert.clicked.connect(lambda: self._convert_library())
        self._btn_convert.setVisible(False)
        fmt.addWidget(self._btn_convert)
        note = QLabel(
            "Enamine REAL / ZINC20 auto-find their folder; Custom → type a glob or "
            "Browse.\n"
            "The native format is a SMILES table read line by line: SMILES and id in "
            "columns (.smi / .cxsmiles / .txt), optionally .bz2 or .gz.\n"
            "SDF and CSV work too — both are converted ONCE to that table "
            "(<job folder>/library/*.smi), and every later step reads the table, which "
            "is far faster than re-parsing molfiles or headers each round. A CSV is "
            "read BY HEADER, so column order does not matter, but it MUST name its "
            "SMILES column: smiles / SMILES / smi / canonical_smiles / isomeric_smiles "
            "/ cxsmiles. An id column (id / name / catalog_id / …) is used when "
            "present, otherwise ids are generated from the file name and row number.\n"
            "Formats that carry no SMILES at all (.maegz, .mol2, .pdbqt) are refused.")
        note.setObjectName("Muted"); note.setWordWrap(True)
        self.library.textChanged.connect(lambda _t: self._refresh_library_format())
        self._refresh_library_format()
        self._refresh_library_columns()
        return self._node_page(key, optional, "Chemical library",
                               [lib_row, col_row, fmt, note])

    def _refresh_library_format(self) -> None:
        """Name the format behind the glob, and offer the conversion when it is SDF."""
        if getattr(self, "library_format", None) is None:
            return
        from chemflow.active_learning.workflows.seed import (
            _UNREADABLE_SUFFIXES, is_csv, is_sdf)

        import glob as _glob

        pattern = self.library.text().strip()
        hits = sorted(_glob.glob(str(Path(pattern).expanduser()))) if pattern else []
        if not pattern:
            self.library_format.setText("")
            self._btn_convert.setVisible(False)
            return
        if not hits:
            self.library_format.setText(
                "no files match this glob yet — Browse, or check the path")
            self._btn_convert.setVisible(False)
            return
        sdfs = [h for h in hits if is_sdf(h)]
        csvs = [h for h in hits if is_csv(h)]
        bad = [h for h in hits
               if Path(h.replace(".gz", "").replace(".bz2", "")).suffix.lower()
               in _UNREADABLE_SUFFIXES]
        self._btn_convert.setVisible(bool(sdfs or csvs))
        kinds = ", ".join(p for p in (f"{len(sdfs)} SDF" if sdfs else "",
                                      f"{len(csvs)} CSV" if csvs else "") if p)
        if bad:
            self.library_format.setText(
                f"{len(bad)} file(s) are a format with no SMILES in them "
                f"({Path(bad[0]).name}) — the run will refuse these")
            self.library_format.setStyleSheet("color:#f0a500;font-weight:600;")
        elif sdfs or csvs:
            self.library_format.setText(
                f"{len(hits)} shard(s), {kinds} — converted once to a SMILES table in "
                "the job folder on the first run"
                + (". A CSV must name its SMILES column (smiles / SMILES / "
                   "canonical_smiles …)" if csvs else ""))
            self.library_format.setStyleSheet("color:#6da8ff;font-weight:600;")
        else:
            self.library_format.setText(f"{len(hits)} SMILES shard(s)")
            self.library_format.setStyleSheet("color:#2bb79a;font-weight:600;")

    def _convert_library(self) -> None:
        """Run the conversion now, through the console, so it is visible."""
        pattern = self.library.text().strip()
        if not pattern:
            self._set_status("Set the library glob first.")
            return
        if self._console is None:
            self._set_status("No console attached; run: chemflow active-learn "
                             f"convert-library '{pattern}'")
            return
        self._console.run(["active-learn", "convert-library", pattern])
        self._set_status(
            "Converting the SDF library to a SMILES table beside it. When it finishes, "
            "point the glob at the *.smi it reports (or leave the SDF glob — the run "
            "converts into its own job folder).")

    def _seed_page(self, key, optional) -> QWidget:
        """Round 0, as a choice between two sources rather than four loose fields."""
        # Source A: sample the library.
        a_head = QHBoxLayout()
        a_head.addWidget(self.seed_src_library)
        a_head.addStretch()
        a_row = QHBoxLayout()
        a_row.addSpacing(22)
        a_row.addWidget(QLabel("How many:")); a_row.addWidget(self.seed_size)
        a_row.addWidget(QLabel("Chosen by:")); a_row.addWidget(self.seed_method)
        a_row.addWidget(QLabel("from a pool of:")); a_row.addWidget(self.seed_pool)
        a_row.addWidget(self._hint("0 = ~20x"))
        a_row.addStretch()

        # Source B: only your own compounds.
        b_head = QHBoxLayout()
        b_head.addWidget(self.seed_src_file)
        b_head.addWidget(self._hint("the library is not read at all"))
        b_head.addStretch()

        # The file block belongs to NEITHER option exclusively — it is added to the
        # draw under the first and IS round 0 under the second — so it sits level
        # with the radios rather than indented under one of them.
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color:#334155;")
        b_file = QHBoxLayout()
        b_file.addWidget(QLabel("My compounds (CSV):"))
        b_file.addWidget(self.seed_include, 1)
        b_hint = QHBoxLayout()
        b_hint.addWidget(self._hint(
            "used by BOTH options — with “Sample the chemical library” these are "
            "COMBINED with the sampled draw; with the second they are the whole of "
            "round 0. Leave it empty to sample only."))
        b_hint.addStretch()
        b_docked = QHBoxLayout()
        b_docked.addWidget(self.seed_include_docked)
        b_docked.addStretch()
        b_scores_hint = QHBoxLayout()
        b_scores_hint.addSpacing(22)
        b_scores_hint.addWidget(self.seed_scores_hint, 1)

        note = QLabel(
            "Round 0 has no model yet, so a library seed is chosen for COVERAGE, not score:\n"
            "  \u2022 diverse  (default) \u2014 MaxMin on Morgan fingerprints: the N most mutually "
            "dissimilar molecules, so the seed spans chemical space as widely as possible. Needs "
            "RDKit, and it is QUADRATIC \u2014 practical up to ~10,000 compounds. Past that the "
            "run falls back to random and says so.\n"
            "  \u2022 scaffold \u2014 Butina clustering, one representative per cluster. Also "
            "RDKit, heavier still: up to ~5,000.\n"
            "  \u2022 random  \u2014 uniform sample over the shards. No RDKit, no size limit. At "
            "a seed of 10^5+ this is the right answer anyway: a large random draw already spans "
            "the library.\n"
            "Pool = how many compounds the diverse/scaffold pick chooses from (0 = ~20x the seed; "
            "bigger = more diverse, slower).\n"
            "Nothing to press: the selection runs as part of the workflow. Round 0 "
            "writes its batch to <job folder>/round_00/batch.smi, and a re-run reuses "
            "that file rather than drawing a different one.")
        note.setObjectName("Muted"); note.setWordWrap(True)
        self.seed_note = note
        self._refresh_seed()
        self.seed_include.edit.textChanged.connect(lambda _t: self._refresh_seed())
        self.seed_size.valueChanged.connect(lambda _v: self._refresh_seed())
        self.seed_method.currentTextChanged.connect(lambda _t: self._refresh_seed())
        return self._node_page(key, optional, "\u2460 Seed generation (round 0)",
                               [a_head, a_row, b_head, sep, b_file, b_hint, b_docked,
                                b_scores_hint, self.seed_summary, note])

    @staticmethod
    def _hint(text: str) -> QLabel:
        """Small grey inline note that sits next to the control it explains."""
        label = QLabel(text)
        label.setObjectName("Muted")
        label.setStyleSheet("font-size:11px;")
        label.setWordWrap(True)
        return label

    def _acquire_page(self, key, optional) -> QWidget:
        """What each round pulls OUT of the database — not which of it gets docked.

        Which compounds are then chosen from those predictions is the acquisition
        rule, on its own panel (⚙ Batch acquisition in the loop header).
        """
        scope = QHBoxLayout()
        scope.addWidget(QLabel("Fetch method:"))
        scope.addWidget(self.predict_scope)
        scope.addWidget(QLabel("Fetch size:"))
        scope.addWidget(self.predict_scope_n)
        scope.addWidget(self.predict_scope_hint)
        scope.addStretch()
        note = QLabel(
            "Round 0 comes from the Seed node. Every round after that fetches out of "
            "the library: the surrogate scores compounds, the acquisition rule picks "
            "the batch, and the SMILES are pulled from the database — straight out of "
            "preds.csv when the predict step carried them, otherwise by one scan for "
            "the selected ids.\n"
            "How much of the database a round reads is the choice above:\n"
            "  \u2022 the whole library — the default, and the right answer up to ~10^7. "
            "An improving model re-ranking the SAME pool is what active learning is "
            "for.\n"
            "  \u2022 a sample of N — a random N per round, a different draw each time "
            "(the round number seeds it). Successive samples OVERLAP by chance: 1M out "
            "of 10M repeats ~10% of its compounds.\n"
            "  \u2022 1/k of it — part (round mod k), split by a hash of the compound "
            "id. The parts are disjoint and together cover the library, so nothing is "
            "read twice; keep k well below the round count or the model never sees the "
            "parts it skipped.\n"
            "SDF and CSV libraries are converted to a SMILES table first — see the "
            "Chemical library node.")
        note.setObjectName("Muted"); note.setWordWrap(True)
        return self._node_page(key, optional,
                               "\u2463 ML \u2014 the library slice this round scores",
                               [scope, note])

    def _acquisition_page(self) -> QWidget:
        """The rule that turns a round's predictions into the batch to dock."""
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(10)
        head = QLabel("⚙ Batch acquisition")
        head.setStyleSheet("font-weight:700;color:#0f766e;font-size:15px;")
        v.addWidget(head)

        sel = QHBoxLayout()
        sel.addWidget(QLabel("Order the survivors by"))
        sel.addWidget(self.strategy)
        sel.addWidget(QLabel("on"))
        sel.addWidget(self.primary_metric)
        sel.addWidget(QLabel("kappa:"))
        sel.addWidget(self.kappa)
        sel.addWidget(QLabel("max per cluster:"))
        sel.addWidget(self.max_per_cluster)
        sel.addStretch()
        v.addLayout(sel)

        fun = QHBoxLayout()
        fun.addWidget(QLabel("Rank and cut by, in order:"))
        fun.addWidget(self.predict_filter_box, 1)
        v.addLayout(fun)
        hint = QHBoxLayout()
        hint.addWidget(self._hint(
            "each ratio applies to what the PREVIOUS stage kept: 20% by docking score, "
            "then 10% by CNNscore, leaves 10% of that 20%. It runs on the predicted "
            "values, so it costs nothing — only the survivors reach the rule above."))
        hint.addStretch()
        v.addLayout(hint)

        self.acquisition_note = QLabel()
        self.acquisition_note.setWordWrap(True)
        self.acquisition_note.setStyleSheet("color:#0f766e;font-weight:600;")
        v.addWidget(self.acquisition_note)

        note = QLabel(
            "Applies to every round. The funnel decides WHICH compounds and HOW MANY: "
            "its survivors are the batch, so 20% by docking score then 10% of those "
            "by CNNscore sends 2% of what was fetched to the oracle. Widen or tighten "
            "a ratio to change the batch — that is the oracle's bill.\n"
            "The rule below then only decides the ORDER they are taken in (and, with "
            "a cluster cap, which of a crowded chemotype survives):\n"
            "  \u2022 ucb \u2014 pred \u00b1 kappa\u00d7sigma. Explores where the model "
            "is unsure, which is how the next round teaches it something. Needs a "
            "sigma column in the predictions.\n"
            "  \u2022 thompson \u2014 samples from each compound's predicted "
            "distribution; noisier exploration, also needs sigma.\n"
            "  \u2022 greedy \u2014 the best predicted scores, nothing else. Converges "
            "fast onto one region and stops learning.\n"
            "  \u2022 random \u2014 a control. Worth one round if you want to know "
            "whether the surrogate is helping at all.\n"
            "Ordering matters when the cluster cap is on, or when you set batch_size "
            "to a number in the YAML to cap the batch. kappa is the exploration "
            "weight and only ucb uses it; max per cluster caps "
            "how many compounds a batch may take from one chemotype and needs a "
            "'cluster' column in the predictions. Compounds docked in an earlier round "
            "are never re-picked, and with several targets the one named on the "
            "\u2461 Oracle node is the one ranked.")
        note.setObjectName("Muted"); note.setWordWrap(True)
        v.addWidget(note)
        v.addStretch()

        for w, sig in ((self.strategy, "currentTextChanged"),
                       (self.kappa, "valueChanged"),
                       (self.max_per_cluster, "valueChanged")):
            getattr(w, sig).connect(lambda _v: self._refresh_predict())
        self._refresh_predict_filter()
        return page

    def _oracle_page(self, key, optional) -> QWidget:
        """One docking engine + an optional GNINA rescore of the poses it leaves."""
        erow = QHBoxLayout()
        erow.addWidget(QLabel("Docking engine:"))
        erow.addWidget(self.engine)
        erow.addStretch()

        self.engine_note = QLabel()
        self.engine_note.setObjectName("Muted")
        self.engine_note.setWordWrap(True)

        self.vsw_cpu_row = QWidget()
        cpu_layout = QHBoxLayout(self.vsw_cpu_row)
        cpu_layout.setContentsMargins(0, 0, 0, 0)
        cpu_layout.addWidget(QLabel("CPUs — Glide:"))
        cpu_layout.addWidget(self.vsw_cpus)
        cpu_layout.addWidget(QLabel("LigPrep:"))
        cpu_layout.addWidget(self.vsw_cpus_ligprep)
        cpu_layout.addWidget(self._hint(
            "subjobs run on the node the loop holds, so ask sbatch for at least the "
            "Glide number: #SBATCH --cpus-per-task"))
        cpu_layout.addStretch()
        self.cons_row = QWidget()
        cons_layout = QVBoxLayout(self.cons_row)
        cons_layout.setContentsMargins(0, 0, 0, 0)
        cons_layout.setSpacing(2)
        pick = QHBoxLayout()
        pick.addWidget(QLabel("Grid constraints:"))
        pick.addWidget(self.cons_box, 1)
        pick.addWidget(QLabel("require"))
        pick.addWidget(self.cons_required)
        cons_layout.addLayout(pick)
        cons_layout.addWidget(self.cons_note)

        dock_card = self._card("DockCard", "① Dock the batch", [
            self._row([("Receptor:", self.oracle_receptor, 1)]),
            self._row([("module load:", self.oracle_modules, 1),
                       ("cmd:", self.oracle_command, 1)]),
            self._row([("options:", self.oracle_options, 1),
                       ("Top to rescore:", self.oracle_pass, 0)]),
            self.vsw_cpu_row,
            self.cons_row,
            self._row([("Keep:", self.keep_positive, 0)]),
            self.engine_note,
        ])

        # What the round leaves on disk. Separate card: these are outputs, not
        # docking settings, and they are what you open afterwards.
        out_row = QHBoxLayout()
        out_row.addWidget(QLabel("Extract per round:"))
        out_row.addWidget(self.extract_poses)
        out_row.addWidget(self.poses_name)
        out_row.addWidget(self.extract_receptor)
        out_row.addWidget(self.receptor_pdb_name)
        out_row.addStretch()
        outputs_card = self._card("OutputsCard", "Round outputs", [
            out_row,
            self._row([("Scores CSV:", self.docking_csv_name, 1)]),
            self._muted(
                "Written next to each round's scores. {number} becomes the round "
                "index. The poses SDF carries ligand_id, smiles and every metric as "
                "SD properties, so the file is self-contained for MM-GBSA, "
                "clustering or PyMOL; the CSV is the same numbers flat."),
        ])

        rrow = QHBoxLayout()
        rrow.addWidget(self.rescore_on)
        rrow.addStretch()
        self.rescore_note = QLabel()
        self.rescore_note.setObjectName("Muted")
        self.rescore_note.setWordWrap(True)
        rescore_card = self._card("RescoreCard", "② Rescore the poses (optional)", [
            rrow,
            self._row([("Receptor:", self.rescore_receptor, 1)]),
            self._row([("module load:", self.rescore_modules, 1),
                       ("options:", self.rescore_options, 1)]),
            self.rescore_note,
        ])

        self.targets_note = QLabel()
        self.targets_note.setObjectName("Muted")
        self.targets_note.setWordWrap(True)

        note = QLabel(
            "Pick ONE docking engine; its score columns and their direction come from the "
            "engine itself, so there is no metric to type and no way to invert the run by "
            "accident. Rescoring adds a second opinion on the same pose (GNINA's CNN) as "
            "two extra targets — that is what makes the surrogate multitask, and it costs "
            "far less than the docking it rides on. Every target is learned jointly; "
            "Chemprop masks a target a compound is missing, so a failed rescore still "
            "leaves the docking label usable.")
        note.setObjectName("Muted")
        note.setWordWrap(True)

        self._on_engine_changed(initial=True)
        return self._node_page(key, optional, "\u2461 Docking \u2014 the oracle, its outputs and the rescore",
                               [erow, dock_card, rescore_card, outputs_card,
                                self.targets_note, note])

    def _muted(self, text: str) -> QLabel:
        """A wrapped explanatory line, in the muted style used across the page."""
        label = QLabel(text)
        label.setObjectName("Muted")
        label.setWordWrap(True)
        return label

    # The cards paint a light background over a DARK app theme, so labels inside them
    # need an explicit dark colour or they inherit the theme's near-white text and
    # vanish. Scoped by object name so the nested inputs keep their themed styling.
    _CARD_CSS = ("#{name}{{background:#fffaf2;border:1px solid #f0d9b8;border-radius:8px;}}"
                 "#{name} QLabel{{color:#0f172a;background:transparent;}}"
                 "#{name} QCheckBox{{color:#0f172a;background:transparent;}}")

    def _card(self, obj_name: str, title: str, rows: list) -> QWidget:
        card = QWidget()
        cl = QVBoxLayout(card)
        cl.setContentsMargins(8, 6, 8, 6)
        cl.setSpacing(4)
        head = QLabel(f"▸ {title}")
        head.setStyleSheet("font-weight:600;color:#9a5b12;")
        cl.addWidget(head)
        for row in rows:
            if isinstance(row, QWidget):
                cl.addWidget(row)
            else:
                cl.addLayout(row)
        card.setObjectName(obj_name)
        card.setStyleSheet(self._CARD_CSS.format(name=obj_name))
        return card

    @staticmethod
    def _row(items: list) -> QHBoxLayout:
        row = QHBoxLayout()
        for label, widget, stretch in items:
            row.addWidget(QLabel(label))
            row.addWidget(widget, stretch)
        return row

    def _on_engine_changed(self, initial: bool = False) -> None:
        """Re-point the receptor/module/option fields at the newly chosen engine."""
        name = self.current_engine()
        label, hint, modules, opts_hint, tip = _ENGINE_UI[name]
        self.oracle_receptor.setPlaceholderText(hint)
        self.oracle_receptor.setToolTip(f"{label}: {hint}")
        self.oracle_command.setPlaceholderText(
            f"override → {name}_dock.sh {{batch}} {{receptor}} {{out}} (optional)"
            if name in ("vsw", "glide", "vina") else
            "override the built-in chemflow command (optional)")
        self.oracle_options.setPlaceholderText(
            opts_hint or "extra flags for the built-in command (optional)")
        # Only overwrite what the user typed when the new engine actually needs
        # something else there: GNINA cannot run without a box, Glide cannot run
        # without its module.
        if initial or not self.oracle_modules.text().strip() or \
                self.oracle_modules.text().strip() in {m for _, _, m, _, _ in _ENGINE_UI.values()}:
            self.oracle_modules.setText(modules)
        if name == "gnina" and not self.oracle_options.text().strip():
            self.oracle_options.setText(opts_hint)
        self.engine_note.setText(tip)
        schrodinger = name in ("vsw", "glide")
        if getattr(self, "vsw_cpu_row", None) is not None:
            self.vsw_cpu_row.setVisible(schrodinger)
        if getattr(self, "cons_row", None) is not None:
            self.cons_row.setVisible(schrodinger)
            self._refresh_constraints()
        self._refresh_oracle()
        # The allocation has to hold at least the Glide process count, so the
        # Run-on note re-checks itself whenever the engine or that count changes.
        if getattr(self, "hpc_note", None) is not None:
            self._refresh_run_target()

    def _refresh_constraints(self) -> None:
        """Offer the constraints the chosen grid actually defines."""
        if getattr(self, "_cons_layout", None) is None:
            return
        grid = self.oracle_receptor.text().strip()
        names = (read_grid_constraints(grid)
                 if grid and self.current_engine() in ("vsw", "glide") else [])
        ticked = {n for n, cb in self.cons_checks.items() if cb.isChecked()}
        while self._cons_layout.count():
            item = self._cons_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.cons_checks = {}
        for n in names:
            cb = QCheckBox(n)
            cb.setChecked(n in ticked)
            cb.setToolTip(
                "Written into the docking stage as USE_CONS. A constraint makes the "
                "score CONDITIONAL: compounds that cannot satisfy it are dropped, so "
                "the loop gets no label for them — use one only if it is a real "
                "requirement of the series.")
            cb.toggled.connect(lambda _b: self._refresh_constraints())
            self._cons_layout.addWidget(cb)
            self.cons_checks[n] = cb
        self._cons_layout.addStretch()

        chosen = [n for n, cb in self.cons_checks.items() if cb.isChecked()]
        cur = self.cons_required.currentText() or "ALL"
        self.cons_required.blockSignals(True)
        self.cons_required.clear()
        self.cons_required.addItems(["ALL"] + [str(i) for i in range(1, len(chosen) + 1)])
        idx = self.cons_required.findText(cur)
        self.cons_required.setCurrentIndex(idx if idx >= 0 else 0)
        self.cons_required.blockSignals(False)
        self.cons_required.setEnabled(len(chosen) > 1)
        self.cons_note.setText(
            describe_grid_constraints(grid) if grid
            else "pick the grid above and its .cons file is read for you")

    def constraint_spec(self) -> tuple[list, str]:
        """``(names, required)`` for the ticked constraints."""
        chosen = [n for n, cb in getattr(self, "cons_checks", {}).items()
                  if cb.isChecked()]
        return chosen, (self.cons_required.currentText() or "ALL")

    def current_engine(self) -> str:
        return self.engine.currentData() or "vsw"

    def rescore_enabled(self) -> bool:
        """Rescoring as the LOOP will see it: the checkbox, minus the impossible cases."""
        return self.rescore_on.isChecked() and rescore_possible(self.current_engine())

    def _refresh_oracle(self) -> None:
        """Keep the rescore card, the target list and the primary selector consistent."""
        name = self.current_engine()
        spec = _ENGINES[name]
        possible = rescore_possible(name)
        on = self.rescore_enabled()

        self.rescore_on.setEnabled(possible)
        if not possible:
            self.rescore_note.setText(
                "GNINA already reports cnn_affinity and cnn_score, so rescoring its own "
                "poses would just re-derive columns you have."
                if name == "gnina" else
                f"The {name} oracle exposes no poses to ChemFlow, so there is nothing to "
                "rescore. Its own targets are used alone.")
        elif on:
            pv = spec["pose_kind"] == "pv"
            self.rescore_note.setText(
                "Poses come from the pose-viewer file this round writes; the receptor is "
                "split out of it, so leave Receptor blank unless you want another one."
                if pv else
                "Poses come from this round's oracle output folder. GNINA needs a receptor "
                ".pdb WITH hydrogens.")
        else:
            self.rescore_note.setText("Off: the surrogate trains on the docking score alone.")
        for w in (self.rescore_receptor, self.rescore_options, self.rescore_modules):
            w.setEnabled(on)
        self.oracle_pass.setEnabled(on)

        targets = self.training_targets()
        lower = target_directions(name)
        shown = ", ".join(f"{m} ({'lower' if lower[m] else 'higher'} = better)" for m in targets)
        self.targets_note.setText(
            f"Training targets ({len(targets)}, "
            f"{'multitask' if len(targets) > 1 else 'single-task'}): {shown}")

        cur = self.primary_metric.currentText()
        self.primary_metric.blockSignals(True)
        self.primary_metric.clear()
        self.primary_metric.addItems(targets)
        # Default to GNINA's VS composite when the run produces one: the cuts
        # above are the hard filter, this is only the order, and cnn_vs is the
        # number GNINA itself recommends for triage.
        fallback = targets.index("cnn_vs") if "cnn_vs" in targets else 0
        idx = self.primary_metric.findText(cur)
        self.primary_metric.setCurrentIndex(idx if idx >= 0 else fallback)
        self.primary_metric.blockSignals(False)
        # The gate and the ranking choose among MEASURED metrics, which is the
        # same list — they just use it at the other end of the run.
        for combo, prefer in ((self.final_gate_metric, "cnn_score"),
                              (self.final_rank_by, "cnn_vs")):
            keep = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(targets)
            want = combo.findText(keep if keep in targets else prefer)
            combo.setCurrentIndex(want if want >= 0 else 0)
            combo.blockSignals(False)
        self.final_gate_on.setChecked("cnn_score" in targets)
        # The Train node offers one checkbox per target, so it has to follow along,
        # and the Final node names the engine chain it will run.
        self._refresh_train_targets()
        self._refresh_predict_filter()
        self._refresh_final()

    def training_targets(self) -> list[str]:
        """The label columns this configuration produces, primary first."""
        return targets_for(self.current_engine(), self.rescore_on.isChecked())

    def _train_page(self, key, optional) -> QWidget:
        rc = self._labeled("Config:", self.train_config)
        r0 = QHBoxLayout()
        r0.addWidget(QLabel("Models per round:"))
        r0.addWidget(self.train_models)
        r0.addWidget(QLabel("Each round:"))
        r0.addWidget(self.train_restart)
        r0.addWidget(self.train_render)
        r0.addStretch()
        rc_hint = QHBoxLayout()
        rc_hint.addWidget(self._hint("empty = ChemFlow writes the config from the settings "
                                     "below; the file used is saved next to each model"))
        rc_hint.addStretch()
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Train on:"))
        r1.addWidget(self.train_targets_box, 1)
        rs = QHBoxLayout()
        rs.addWidget(QLabel("Rows per round:"))
        rs.addWidget(self.train_sample)
        rs.addWidget(self.train_sample_method)
        rs.addWidget(QLabel("max per scaffold:"))
        rs.addWidget(self.train_sample_cluster)
        rs.addWidget(self._hint("0 = train on every compound docked so far"))
        rs.addStretch()
        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Epochs:")); r2.addWidget(self.train_epochs)
        r2.addWidget(QLabel("Patience:")); r2.addWidget(self.train_patience)
        r2.addWidget(QLabel("Hidden:")); r2.addWidget(self.train_hidden)
        r2.addWidget(QLabel("Depth:")); r2.addWidget(self.train_depth)
        r2.addWidget(QLabel("Dropout:")); r2.addWidget(self.train_dropout)
        r2.addWidget(QLabel("Mini-batch:")); r2.addWidget(self.train_batch)
        r2.addStretch()
        r = self._labeled("Train cmd:", self.train_command)
        self._refresh_train_targets()
        self._refresh_train()
        note = QLabel(
            "Once per round the surrogate is refitted on every compound docked so far "
            "(<job folder>/labels.csv: id, smiles, one column per target), split into "
            "TRAIN and VALIDATION only — no test set, because the next round's batch "
            "is already an unbiased test: the model scored it before any of those "
            "compounds were docked.\n"
            "You do not need a TOML. Leave Config empty and the loop writes one per round "
            "from the settings above \u2014 dataset, targets, output dir, seed and "
            "ensemble size are filled in for you, and the exact file is kept at "
            "<round>/model/conf_chemprop.toml so nothing is hidden. Browse to your own TOML "
            "only for things this page does not expose (custom splits, featurizers, loss "
            "function); the same five keys are still filled in, everything else is yours.\n"
            "Train cmd placeholders: {config} (the rendered TOML), {labels}, {model}.\n"
            "Uncheck 'Include this step' to plan a brute-force dock with no ML surrogate."
        )
        note.setObjectName("Muted"); note.setWordWrap(True)
        return self._node_page(key, optional, "\u2462 ML \u2014 train the surrogate",
                               [rc, rc_hint, r0, r1, rs, r2, r, note])

    def _predict_page(self, key, optional) -> QWidget:
        """How the fetched compounds get scored. How much is fetched is node ③;
        which of the scored compounds get docked is ⚙ Batch acquisition."""
        mode = QHBoxLayout()
        mode.addWidget(QLabel("Run as:"))
        mode.addWidget(self.predict_mode)
        mode.addWidget(QLabel("compounds per task:"))
        mode.addWidget(self.predict_chunk)
        mode.addWidget(QLabel("keep best:"))
        mode.addWidget(self.predict_top)
        mode.addWidget(self._hint("0 = all"))
        mode.addStretch()
        r = self._labeled("Predict cmd:", self.predict_command)
        hint = QHBoxLayout()
        hint.addWidget(self._hint(
            "must write id,pred[,sigma][,smiles][,cluster] to {out}; placeholders: "
            "{model} {library} {out} {metric} {direction} {round} {workdir}"))
        hint.addStretch()
        self.predict_note = QLabel()
        self.predict_note.setWordWrap(True)
        self.predict_note.setStyleSheet("color:#6da8ff;font-weight:600;")
        note = QLabel(
            "The round's model scores the library and writes one CSV: id, predicted "
            "value, and — if the command emits them — sigma (needed by UCB and "
            "Thompson), smiles (saves a rescan when the batch is built) and cluster "
            "(drives the per-cluster cap). Each extra target a multitask model "
            "predicts comes through under its own name, which is what the \u2699 Batch "
            "acquisition funnel ranks on.\n"
            "Sharded is the default: tasks of ~250k compounds backfill sooner than one "
            "long job, a failure costs one shard instead of the round, and finished "
            "shards are skipped on a re-run. Press 'Scaffold helpers' once to write "
            "predict_shards.sh into the job folder.")
        note.setObjectName("Muted"); note.setWordWrap(True)
        self._on_predict_scope()          # also calls _on_predict_mode()
        return self._node_page(key, optional, "\u2464 ML \u2014 predict",
                               [mode, r, hint, self.predict_note, note])

    def _predict_command_text(self) -> str:
        """The command as configured — the box wins if it was edited by hand."""
        current = self.predict_command.text().strip()
        if current and not current.startswith("bash predict_shards.sh"):
            return current
        if (self.predict_mode.currentData() or "sharded") != "sharded":
            return current or self._PREDICT_SINGLE
        # The runner's 8th argument: 0 = everything, N = a random sample of N,
        # "{round}/k" = part (round mod k), disjoint and no state kept between rounds.
        scope = self.predict_scope.currentData() or "all"
        n = self.predict_scope_n.value()
        part = {"all": "0", "sample": str(n), "parts": f'"{{round}}/{n}"'}[scope]
        # The sample seed must CHANGE every round, or "a random million" is the same
        # million five times over. ({round} also salts the hash in parts mode, which
        # would break disjointness, so it stays fixed there.)
        sseed = "{round}" if scope == "sample" else "0"
        return (self._PREDICT_SHARDED
                .replace("{chunk}", str(self.predict_chunk.value()))
                .replace("{top}", str(self.predict_top.value()))
                .replace("{part}", part)
                .replace("{sseed}", sseed))

    def _on_predict_scope(self) -> None:
        """Relabel the number next to the method — it means something different in each.

        The box stays visible and goes grey for "the whole library" rather than
        disappearing: hiding it left its label behind with nothing beside it, and a
        control you cannot see is a control you cannot discover.
        """
        scope = self.predict_scope.currentData() or "all"
        self.predict_scope_n.setEnabled(scope != "all")
        if scope == "all":
            self.predict_scope_hint.setText(
                "not used — every compound in the library is read each round")
        if scope == "sample":
            if self.predict_scope_n.value() < 1000:
                self.predict_scope_n.setValue(1_000_000)
            self.predict_scope_hint.setText(
                "compounds per round, drawn at random — successive draws overlap")
        elif scope == "parts":
            if self.predict_scope_n.value() > 1000:
                self.predict_scope_n.setValue(10)
            self.predict_scope_hint.setText(
                "= k: each round reads 1/k of the library, disjoint from the other parts")
        self._on_predict_mode()
        self._refresh_predict()        # both live sentences mention the scope

    def _on_predict_mode(self) -> None:
        """Keep the command line in step with the mode, chunk size and cap.

        Only ever rewrites a command this page generated: once you edit the line
        yourself it is left alone.
        """
        sharded = (self.predict_mode.currentData() or "sharded") == "sharded"
        for w in (self.predict_chunk, self.predict_top, self.predict_scope,
                  self.predict_scope_n):
            w.setEnabled(sharded)
        current = self.predict_command.text().strip()
        ours = not current or current.startswith("bash predict_shards.sh")
        if not ours:
            return
        self.predict_command.setText(
            self._predict_command_text() if sharded else self._PREDICT_SINGLE)

    def _default_filter_keeps(self) -> dict:
        """The rank order a fresh page starts with: ``[docking_score, cnn_score]``.

        The docking energy is the cheap discriminator, so it cuts first and
        hardest; CNNscore then re-ranks what survived on a different view of the
        same pose. 2% then 50% leaves 1% of the fetched slice — the same batch
        size as a single 1% stage, but chosen by two independent signals.
        Engines that report only one metric fall back to that one.
        """
        targets = self.training_targets()
        if not targets:
            return {}
        # One hard cut, on the metric the oracle actually measured. What to dock
        # out of the survivors is then a RANKING question (primary metric +
        # ucb), not another filter — a second cut would throw away exactly the
        # compounds exploration is supposed to look at.
        return {targets[0]: "1%"}

    def _rebuild_filter_row(self, layout, rows: dict, on_change,
                            default_first: bool = False) -> dict:
        """Lay out one checkbox + keep field per predicted target, in funnel order.

        Shared by the loop's funnel (Predict node) and the shortlist's (Final node).
        Returns the new row dict; previous ticks and values are carried over, so
        changing the engine does not silently discard what you set.
        """
        wanted = self.training_targets()
        previous = {m: (r["use"].isChecked(), r["keep"].text()) for m, r in rows.items()}
        while layout.count():
            item = layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        fresh: dict = {}
        order = [m for m in wanted if previous.get(m, (False, ""))[0]]
        for i, m in enumerate(wanted):
            if i:
                arrow = QLabel("→")
                arrow.setObjectName("Muted")
                layout.addWidget(arrow)
            step = QLabel(f"{order.index(m) + 1}." if m in order else " ")
            step.setStyleSheet("color:#6da8ff;font-weight:700;")
            layout.addWidget(step)
            use = QCheckBox(m)
            field = QLineEdit()
            field.setMaximumWidth(70)
            field.setPlaceholderText("10%")
            # First build of the loop's funnel: rank by the docking score, then
            # cut again on CNNscore — the default rank order for a run that has
            # both. Together they keep 1% of what was fetched, and a config with
            # nothing ticked cannot run at all (the batch IS the survivors).
            defaults = self._default_filter_keeps() if default_first else {}
            first_time = not previous and m in defaults
            was_on, was_keep = previous.get(m, (first_time, defaults.get(m, "")
                                                if first_time else ""))
            use.setChecked(was_on)
            field.setText(was_keep)
            use.setToolTip(
                f"Rank the survivors by predicted {m} and keep the best slice. "
                "Unticked, this metric does not narrow anything.")
            field.setToolTip("How much to keep: '10%', a fraction (0.1), or a count (50000).")
            use.toggled.connect(lambda _b: self._refresh_predict_filter())
            field.textChanged.connect(lambda _s: on_change())
            layout.addWidget(use)
            layout.addWidget(field)
            fresh[m] = {"use": use, "keep": field}
        layout.addStretch()
        return fresh

    @staticmethod
    def _filter_spec(rows: dict) -> list:
        """[{metric, keep}] for the ticked stages, in display order."""
        return [{"metric": m, "keep": row["keep"].text().strip() or "10%"}
                for m, row in (rows or {}).items() if row["use"].isChecked()]

    def _refresh_predict_filter(self) -> None:
        """Re-offer both funnels against the current target list."""
        if hasattr(self, "_predict_filter_layout"):
            self.predict_filter_rows = self._rebuild_filter_row(
                self._predict_filter_layout, self.predict_filter_rows,
                self._refresh_predict, default_first=True)
            self._refresh_predict()
        if hasattr(self, "_final_filter_layout"):
            self.final_filter_rows = self._rebuild_filter_row(
                self._final_filter_layout, self.final_filter_rows, self._refresh_final)
            self._refresh_final()

    def predict_filter_spec(self) -> list:
        """What the user actually ticked (may be empty)."""
        return self._filter_spec(getattr(self, "predict_filter_rows", {}))

    def _batch_rule(self) -> list:
        """The funnel as WRITTEN to the config — never empty.

        batch_size is auto, so the funnel's survivors ARE the batch and a config
        with nothing ticked cannot run: the loop would have to dock the whole
        library, so it refuses. Writing such a file only moves the failure to the
        cluster, where it costs a queue slot to discover. Untick everything and
        the page falls back to the primary metric at 1% — the same stage it ships
        with — and the notes say so before and after Write config.
        """
        stages = self.predict_filter_spec()
        if stages:
            return stages
        targets = self.training_targets()
        if not targets:
            return []
        primary = self.primary_metric.currentText()
        return [{"metric": primary if primary in targets else targets[0],
                 "keep": "1%"}]

    def final_filter_spec(self) -> list:
        """The shortlist's own funnel, or [] when it follows the loop's."""
        if getattr(self, "final_same_funnel", None) is None:
            return []
        if self.final_same_funnel.isChecked():
            return []                      # empty -> the loop reuses predict_filter
        return self._filter_spec(getattr(self, "final_filter_rows", {}))

    def _refresh_predict(self) -> None:
        """One line per panel describing the selection the current settings make."""
        if getattr(self, "predict_note", None) is None:
            return
        strategy = self.strategy.currentText()
        cap = self.max_per_cluster.value()
        if strategy == "ucb":
            how = f"best first by predicted score + {self.kappa.value():g}\u00d7sigma"
        elif strategy == "thompson":
            how = "ordered by a sample from each prediction's distribution"
        elif strategy == "greedy":
            how = "best predicted score first"
        else:
            how = "in random order (control run)"
        extra = f", at most {cap} per cluster" if cap else ""
        stages = self.predict_filter_spec()
        fell_back = not stages
        if fell_back:
            stages = self._batch_rule()      # what Write config will emit anyway
        which = self.predict_scope.currentData() or "all"
        count = self.predict_scope_n.value()
        scope = {"all": "",
                 "sample": f"Each round reads a random {count:,} compounds of the "
                           "library (draws may overlap between rounds). ",
                 "parts": f"Each round reads 1/{count} of the library — a different, "
                          "non-overlapping part each time. "}[which]

        # The funnel decides the batch now, so the sentence leads with it and the
        # rule is described as the ORDER, not as a count.
        if stages:
            funnel = ", ".join(f"top {s['keep']} by {s['metric']}" for s in stages)
            share = 1.0
            for s in stages:
                keep = s["keep"].strip()
                try:
                    share *= (float(keep[:-1]) / 100.0 if keep.endswith("%")
                              else float(keep))
                except ValueError:
                    share = 0.0            # an absolute count: no overall share
            # strip the trailing zeros BEFORE the % sign: 0.02 -> "2%", not "2.000%"
            pct = f"{share * 100:.3f}".rstrip("0").rstrip(".")
            overall = f" \u2014 {pct}% of what was fetched" if 0 < share < 1 else ""
            acquisition_text = (f"\u2192 Dock the survivors of: {funnel}{overall}, "
                                f"taken {how}{extra}, excluding everything already docked.")
            if fell_back:
                acquisition_text += ("  (Nothing ticked — Write config falls "
                                     "back to this so the run can start.)")
        else:
            acquisition_text = ("\u2192 No funnel set, so there is nothing to select "
                                "from — add at least one ratio, or set batch_size in "
                                "the YAML.")
        if strategy in ("ucb", "thompson") and stages:
            acquisition_text += "  \u26a0 needs a sigma column in the prediction CSV."
        if getattr(self, "acquisition_summary", None) is not None:
            self.acquisition_summary.setText(acquisition_text)
        if getattr(self, "acquisition_note", None) is not None:
            self.acquisition_note.setText(acquisition_text)
        if getattr(self, "predict_note", None) is not None:
            self.predict_note.setText(
                f"\u2192 {scope}Scores whatever \u2462 fetched, writing id,pred"
                + (",sigma" if strategy in ("ucb", "thompson") else "")
                + (",cluster" if cap else "")
                + " for batch acquisition to rank.")

    def _dspin(self, value: float, lo: float, hi: float, step: float):
        from PySide6.QtWidgets import QDoubleSpinBox

        class _NoWheel(QDoubleSpinBox):
            def wheelEvent(self, event):      # match the app-wide no-wheel rule
                event.ignore()

        sp = _NoWheel()
        sp.setRange(lo, hi)
        sp.setSingleStep(step)
        sp.setDecimals(2)
        sp.setValue(value)
        sp.setMaximumWidth(90)
        return sp

    def _final_page(self, key, optional) -> QWidget:
        """The one expensive step after the loop — and the end of the run."""
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Shortlist the best"))
        r1.addWidget(self.final_top_n)
        r1.addWidget(QLabel("predicted compounds"))
        r1.addWidget(self.final_dock)
        r1.addWidget(self.final_predict)
        r1.addStretch()
        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Funnel first:"))
        r2.addWidget(self.final_same_funnel)
        r2.addWidget(self.final_filter_box, 1)
        r_sel = QHBoxLayout()
        r_sel.addWidget(QLabel("On measured scores —"))
        r_sel.addWidget(self.final_gate_on)
        r_sel.addWidget(self.final_gate_metric)
        r_sel.addWidget(self.final_gate_rule)
        r_sel.addWidget(QLabel("   rank by:"))
        r_sel.addWidget(self.final_rank_by)
        r_sel.addWidget(self._hint("the gate decides WHO is a hit; the ranking "
                                   "only decides the order"))
        r_sel.addStretch()
        r3 = QHBoxLayout()
        r3.addWidget(QLabel("Prediction array — tasks:"))
        r3.addWidget(self.final_tasks)
        r3.addWidget(QLabel("library shards:"))
        r3.addWidget(self.final_subsets)
        r3.addWidget(self._hint("0 = one shard per task; this is the single pass "
                                "over the WHOLE library"))
        r3.addStretch()
        note = QLabel(
            "The loop's job is to earn a surrogate worth trusting; this is where you "
            "spend that trust. The final model scores the whole library, the best "
            "compounds it has never docked become the shortlist, and the same oracle "
            "chain runs on them for real \u2014 so the campaign ends on docking scores, "
            "not predictions.\n"
            "Everything lands in <job folder>/final/ (batch.smi, oracle_scores*.csv) and "
            "joins labels.csv, so top_hits.csv ranks measured compounds. Compounds "
            "docked during the loop are excluded from the shortlist \u2014 you never pay "
            "for the same compound twice.\n"
            "This is the end of the workflow. Take final/ and top_hits.csv to the "
            "Compound prioritization page for hard filters, MPO and clustering, and "
            "hand what survives to AlchemForge if you want free energies.")
        note.setObjectName("Muted"); note.setWordWrap(True)
        self._refresh_final()
        return self._node_page(key, optional, "Final screening",
                               [r1, r2, r_sel, r3, self.final_note, note])

    # ======================================================================
    # Helpers (library autodetect / browse / config / run) — unchanged logic
    # ======================================================================
    def _section(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("font-weight:700;margin-top:6px;")
        return lbl

    def _spin(self, value: int, lo: int, hi: int) -> NoScrollSpinBox:
        sp = NoScrollSpinBox()
        sp.setRange(lo, hi)
        sp.setValue(value)
        sp.setMinimumWidth(90)
        return sp

    def _modules_list(self) -> list[str]:
        # Modules are per-step now (docking engine / rescore); kept for API compatibility.
        return []

    def _selected_oracles(self) -> list[str]:
        """The steps that will run this round, in order — for status lines."""
        return [self.current_engine()] + (["gnina rescore"] if self.rescore_enabled() else [])

    def _refresh_library_columns(self) -> None:
        """Column indices are for custom libraries; a preset brings its own.

        Kept separate from _on_library_preset because the page builds BEFORE the
        status bar exists, and that handler writes to it.
        """
        custom = self.library_preset.currentText() not in self._PRESET_GLOBS
        for w in (getattr(self, "library_smiles_col", None),
                  getattr(self, "library_id_col", None)):
            if w is not None:
                w.setEnabled(custom)

    def _on_library_preset(self, name: str) -> None:
        self._refresh_library_columns()
        if name in self._PRESET_GLOBS:
            detected = self._autodetect_library(name)
            self.library.setText(detected)
            self.library.setEnabled(False)
            self._lib_browse.setEnabled(False)
            found = detected != self._PRESET_GLOBS[name]
            self._set_status(f"{name}: found library → {detected}" if found else
                             f"{name}: folder not auto-found, using default '{detected}' "
                             "(switch to custom to Browse).")
        else:
            self.library.setEnabled(True)
            self._lib_browse.setEnabled(True)
            self._set_status("Custom library — Browse to a folder or files, or type a glob.")

    def _set_status(self, text: str) -> None:
        if getattr(self, "status", None) is not None:
            self.status.setText(text)

    def _library_bases(self, preset: str) -> list[Path]:
        cfg_dir = Path(self.config.text().strip() or "al.yaml").expanduser().parent
        bases: list[Path] = []
        for b in (cfg_dir, Path.cwd()):
            bases.extend([b, b / "screen_db", b / "screen_db" / preset])
        # Also the ChemFlow install tree (screen_db lives at the repo root), so the
        # preset resolves no matter which directory the desktop was launched from.
        sdb = self._chemflow_screen_db()
        if sdb is not None:
            bases.extend([sdb.parent, sdb, sdb / preset])
        return bases

    @staticmethod
    def _chemflow_screen_db():
        """Find a `screen_db/` dir by walking up from the installed chemflow package."""
        try:
            import chemflow
            p = Path(chemflow.__file__).resolve()
        except Exception:
            return None
        for parent in p.parents:
            cand = parent / "screen_db"
            if cand.is_dir():
                return cand
        return None

    def _autodetect_library(self, preset: str) -> str:
        exts = self._PRESET_EXTS.get(preset, [])
        seen: set[Path] = set()
        for d in self._library_bases(preset):
            try:
                d = d.resolve()
            except OSError:
                continue
            if d in seen or not d.is_dir():
                continue
            seen.add(d)
            for ext in exts:
                if any(d.glob(f"*.{ext}")):
                    return str(d / f"*.{ext}")
        return self._PRESET_GLOBS.get(preset, "")

    def _browse_start(self) -> str:
        t = self.library.text().strip()
        if t:
            p = Path(t.split("*")[0]).expanduser()
            if p.exists():
                return str(p)
            if p.parent.exists():
                return str(p.parent)
        return str(Path.cwd())

    def _browse_library_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose library folder", self._browse_start())
        if not d:
            return
        ext = self._dominant_ext(Path(d)) or "smi"
        self.library.setText(str(Path(d) / f"*.{ext}"))
        self._set_status(f"Custom library → {self.library.text()}")

    def _browse_library_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Choose library files", self._browse_start(),
            "Compound libraries (*.cxsmiles *.smi *.sdf *.csv *.tsv *.cxsmiles.bz2 "
            "*.cxsmiles.gz *.smi.bz2 *.smi.gz *.sdf.gz *.sdf.bz2 *.csv.gz);;"
            "SMILES tables (*.cxsmiles *.smi *.cxsmiles.bz2 *.cxsmiles.gz *.smi.bz2 *.smi.gz);;"
            "SDF (*.sdf *.sdf.gz *.sdf.bz2);;"
            "CSV with a smiles column (*.csv *.tsv *.csv.gz);;"
            "All files (*)")
        if not files:
            return
        p = Path(files[0])
        ext = "".join(p.suffixes).lstrip(".") or "smi"
        self.library.setText(str(p.parent / f"*.{ext}"))
        self._set_status(f"Custom library → {self.library.text()} ({len(files)} file(s) selected)")

    @staticmethod
    def _dominant_ext(d: Path) -> str | None:
        from collections import Counter

        c: Counter = Counter()
        for ext in ("cxsmiles.bz2", "cxsmiles.gz", "cxsmiles", "smi.bz2", "smi.gz",
                    "smi", "sdf.bz2", "sdf.gz", "sdf", "csv.gz", "csv", "tsv"):
            n = len(list(d.glob(f"*.{ext}")))
            if n:
                c[ext] += n
        return c.most_common(1)[0][0] if c else None

    def _oracle_spec(self) -> dict:
        """The oracle half of the config: one engine + the optional GNINA rescore.

        Mirrors the keys `chemflow active-learn generate` writes, so a config made
        here and one made on the command line are the same file.
        """
        name = self.current_engine()
        command = self.oracle_command.text().strip()
        if not command and name in ("vsw", "glide"):
            # Spell the CPU split and the constraints out in the command rather than
            # hiding them in the environment: the wrapper takes them positionally,
            # and the config then records exactly what the run asked for.
            cons, required = self.constraint_spec()
            command = (f"bash {name}_dock.sh {{batch}} {{receptor}} {{out}} "
                       f"{self.vsw_cpus.value()} {self.vsw_cpus_ligprep.value()}")
            if cons:
                names = ",".join(cons)
                command += f' "{names}" {required}'
        spec: dict = {
            "docking_engine": name,
            "receptor": self.oracle_receptor.text().strip(),
            "modules": [m for m in self.oracle_modules.text().replace(",", " ").split() if m],
            "oracle_command": command,
            "oracle_options": self.oracle_options.text().strip(),
            "oracle_pass_to_next": self.oracle_pass.text().strip() or "100%",
        }
        if self.rescore_enabled():
            spec.update({
                "rescore": "gnina",
                "rescore_receptor": self.rescore_receptor.text().strip(),
                "rescore_options": self.rescore_options.text().strip(),
                "rescore_modules": [m for m in
                                    self.rescore_modules.text().replace(",", " ").split() if m],
            })
        else:
            spec["rescore"] = "none"
        targets = self.training_targets()
        primary = self.primary_metric.currentText() or targets[0]
        spec["primary_metric"] = primary if primary in targets else targets[0]
        return spec

    def _config_dict(self) -> dict:
        return {
            "workdir": self.workdir.text().strip() or ".",
            "job_name": self.job_name.text().strip() or "al_run",
            "library": self.library_preset.currentText(),
            "library_shards": self.library.text().strip() or "screen_db/*.cxsmiles",
            "seed": self.rng_seed.value(),
            # Only for a custom library: a preset carries its own column positions and
            # an explicit key would override them.
            **({"smiles_column": self.library_smiles_col.value(),
                "id_column": self.library_id_col.value()}
               if self.library_preset.currentText() not in self._PRESET_GLOBS else {}),
            "rounds": self.rounds.value(),
            "seed_size": self.seed_size.value(),
            # 0 = auto: the funnel's survivors ARE the batch, so its ratios set the
            # size. The loop refuses auto without a funnel (that would be the whole
            # library), which is why the Rank-and-cut row matters here.
            "batch_size": 0,
            "strategy": self.strategy.currentText(),
            "kappa": round(self.kappa.value(), 3),
            "max_per_cluster": self.max_per_cluster.value(),
            # Never empty: with batch_size auto, a config without a funnel is one
            # the loop refuses, so an untouched/untitled funnel falls back to the
            # primary metric at 1% rather than write a file that cannot start.
            "predict_filter": self._batch_rule(),
            "seed_method": self.seed_method.currentText(),
            "seed_pool": self.seed_pool.value(),
            "seed_include": self.seed_include.text().strip(),
            "seed_from_include": self.seed_src_file.isChecked(),
            "seed_include_docked": self.seed_include_docked.isChecked(),
            # One file: the loop reads the scores out of seed_include itself when it
            # has the columns, so there is no second path to carry.
            "seed_include_scores": "",
            # top_hits.csv holds every docked compound, best first — the final
            # stage already decided how many get docked.
            "top_n": 0,
            # One docking engine (+ optional GNINA rescore). The engine registry in
            # workflows/oracles.py fixes each target column and its direction,
            # so nothing here can contradict what the loop actually writes.
            **self._oracle_spec(),
            "train_command": self.train_command.text().strip(),
            "train_config": self.train_config.text().strip(),
            "train_render": self.train_render.isChecked(),
            "train_models": self.train_models.value(),
            # [] means "every target"; only list them when the user deselected some,
            # so the config stays readable and follows the engine if it changes.
            "train_targets": ([m for m, cb in self.train_target_checks.items()
                               if cb.isChecked()]
                              if not all(cb.isChecked()
                                         for cb in self.train_target_checks.values())
                              else []),
            "train_restart": self.train_restart.currentData() or "scratch",
            # Written into each round's TOML — the page's answer to "I do not want to
            # hand-edit a config just to change the epoch count".
            "train_overrides": {
                "TrainingConfig.num_epochs": self.train_epochs.value(),
                "TrainingConfig.early_stopping_patience": self.train_patience.value(),
                "TrainingConfig.batch_size": self.train_batch.value(),
                "ChempropConfig.message_hidden_dim": self.train_hidden.value(),
                "ChempropConfig.ffn_hidden_dim": self.train_hidden.value(),
                "ChempropConfig.depth": self.train_depth.value(),
                "ChempropConfig.dropout": round(self.train_dropout.value(), 3),
            },
            "cleanup": self.cleanup.currentData() or "none",
            "cleanup_keep_rounds": self.cleanup_keep.value(),
            # Where each stage runs. "submit" = dock/rescore/train each get their
            # own SLURM job, so the driver's allocation can be two cores.
            "stage_jobs": ("submit" if self.stage_jobs.currentData() == "submit"
                           else {}),
            "stage_resources": self._stage_resources(),
            # What a round refuses to learn from, and what it leaves behind.
            "keep_positive_score": self.keep_positive.isChecked(),
            "extract_ligand_pose": self.extract_poses.isChecked(),
            "ligand_pose": self.poses_name.text().strip() or "poses_round{number}.sdf",
            "extract_receptor_pdb": self.extract_receptor.isChecked(),
            "receptor_pdb": (self.receptor_pdb_name.text().strip()
                             or "receptor_round{number}.pdb"),
            "docking_csv": (self.docking_csv_name.text().strip()
                            or "docking_round{number}.csv"),
            # How much of labels.csv a round trains on.
            "train_sample_size": self.train_sample.value(),
            "train_sample_method": self.train_sample_method.currentData() or "random",
            "train_sample_max_per_cluster": self.train_sample_cluster.value(),
            "predict_command": self._predict_command_text(),
            # After the loop: shortlist the best predictions and dock them for real.
            "final_select": self._node_enabled["final"].isChecked(),
            "final_top_n": self.final_top_n.value(),
            "final_require": ({self.final_gate_metric.currentText():
                               self.final_gate_rule.text().strip() or ">= 0.5"}
                              if self.final_gate_on.isChecked()
                              and self.final_gate_metric.currentText() else {}),
            "final_rank_by": self.final_rank_by.currentText(),
            "final_n_tasks": self.final_tasks.value(),
            "final_n_subset": self.final_subsets.value(),
            "final_dock": self.final_dock.isChecked(),
            "final_predict": self.final_predict.isChecked(),
            "final_filter": self.final_filter_spec(),
            "nodes_enabled": {k: cb.isChecked() for k, cb in self._node_enabled.items()},
        }

    def _write_config(self) -> str | None:
        import yaml

        from chemflow.active_learning.config_v2 import to_v2

        job_dir = self._job_dir()                     # <cwd>/<workdir>/<job_name>, created
        name = Path(self.config.text().strip() or "al.yaml").name or "al.yaml"
        path = job_dir / name                         # config lives inside the job folder
        data = self._config_dict()
        # Point the backend's output at THIS folder (no nested <job>/<job_name>): the
        # config sits in the job dir, so workdir=<job_dir> + empty job_name => outputs here.
        data["workdir"] = str(job_dir)
        data["job_name"] = ""
        # Written as STAGES (schema 2): the file then reads in the order the loop
        # runs — seed, the round's docking and ml, the final screen — instead of
        # one flat namespace where nothing says which key belongs to which step.
        try:
            path.write_text(yaml.safe_dump(to_v2(data), sort_keys=False),
                            encoding="utf-8")
        except OSError as exc:
            self.status.setText(f"Could not write config: {exc}")
            return None
        self.config.setText(str(path))                # subsequent Run/Seed use this path
        fallback = ""
        if not self.predict_filter_spec() and data.get("predict_filter"):
            stage = data["predict_filter"][0]
            fallback = (f" No rank-and-cut stage was ticked, so the batch rule was "
                        f"written as top {stage['keep']} by {stage['metric']} — "
                        "otherwise the loop would have nothing to select from.")
        self.status.setText(f"Wrote {path}. All prepared files go to {job_dir}.{fallback} "
                            "Review it, then Dry run / Run.")
        return str(path)

    def _job_dir(self, create: bool = True) -> Path:
        """The one output folder for this job = <Output dir>/<job_name>. The Output
        dir is whatever you set/Browse to (defaults to the launch directory). All
        prepared files — config, seed, scaffold helpers, and run outputs — go here."""
        wd = self.workdir.text().strip() or str(Path.cwd())
        jd = (Path(wd).expanduser() / (self.job_name.text().strip() or "al_run")).resolve()
        if create:
            try:
                jd.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
        return jd

    def _run(self, *, dry: bool) -> None:
        cfg = self._write_config()
        if cfg is None:
            return
        hpc = self.run_target() == "hpc"
        # On HPC the button writes the loop's sbatch script and queues it; the
        # dry run prints that script instead of submitting. Locally it is the
        # driver itself, in the console, for the whole campaign.
        argv = (["active-learn", "submit", cfg, *self._hpc_flags()] if hpc
                else ["active-learn", "run", cfg])
        if dry:
            argv.append("--dry-run")
        if self._console is None:
            self.status.setText("No console attached; run from a terminal: chemflow "
                                + " ".join(argv) + "")
            return
        self._console.run(argv)
        where = (f"SLURM ({self.hpc_cpus.value()} cpu, "
                 f"{self.hpc_gpus.value()} gpu, {self.hpc_time.text().strip()})"
                 if hpc else "this machine")
        verb = ("Writing the submit script" if dry and hpc else
                "Submitting" if hpc else "Dry run:" if dry else "Running:")
        self.status.setText(f"{verb} active-learning loop on {where} "
                            f"({' → '.join(self._selected_oracles())}, "
                            f"targets: {', '.join(self.training_targets())}); "
                            f"outputs → {self._job_dir(create=False)}. "
                            "Watch the Activity console.")

    def _scaffold(self) -> None:
        if self._console is None:
            self.status.setText("No console attached; run: chemflow active-learn scaffold")
            return
        dest = str(self._job_dir())          # into <workdir>/<job_name>/
        self._console.run(["active-learn", "scaffold", "--dir", dest])
        engine = self.current_engine()
        if engine in ("vsw", "glide"):
            self.status.setText(
                f"Writing helper scripts (vsw_template.inp, {engine}_dock.sh, …) to "
                f"{dest}. Constraints do not need editing there — tick them above and "
                "the wrapper writes the CONSTRAINT_GROUP for you.")
        else:
            self.status.setText(
                f"Writing helper scripts to {dest}. The {engine} oracle needs no wrapper "
                "— ChemFlow runs it directly — so these are the prediction and SLURM "
                "helpers.")
