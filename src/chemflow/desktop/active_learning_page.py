"""Active-learning virtual screening page for ChemFlow Studio.

A **workflow view**: the pipeline is drawn as a strip of clickable nodes
(Library → Acquire → Oracle → Train → Predict → Escalate), mirroring the
active-learning figure. Click a node to configure it in the panel below (database,
method, oracle tool(s), commands); optional nodes carry an "Include this step"
toggle. Global run settings and the actions live at the bottom. Drives
``chemflow active-learn``.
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
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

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
    "escalate": "#6da8ff",
}

# name -> (checkbox label, input hint, default metric column, default direction)
_ORACLE_META = {
    "glide":  ("Glide SP",                  "Glide grid .zip",          "glide_score", "lower", ""),
    "vina":   ("AutoDock Vina",             "receptor .pdbqt + box",    "vina_kcal",   "lower", ""),
    "vsw":    ("Schrödinger VSW",           "Glide grid .zip",          "glide_score", "lower", ""),
    "gnina":  ("GNINA (CNN docking)",       "receptor .pdb",            "gnina_cnn_affinity", "higher",
               "--gnina-autobox-ligand crystal_ligand.sdf --gnina-exhaustiveness 8"),
    "diffdock": ("DiffDock-L (pose confidence)", "receptor .pdb",       "diffdock_score", "higher",
                 "--samples 10 --steps 20"),
    "boltz2": ("Boltz-2 co-fold (affinity)", "protein FASTA / sequence", "pIC50",       "higher", ""),
}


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
            "whole library each round; the docking oracle(s) only dock the batch "
            "active learning selects. Runs `chemflow active-learn`."))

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
        self._build_escalate_widgets()

        # --- Workflow node strip ---------------------------------------------
        self._nodes = [
            ("library", "Chemical\nlibrary", False),
            ("seed", "Seed\n(round 0)", False),
            ("acquire", "① Acquire\nbatch", False),
            ("oracle", "② Oracle\n(dock)", False),
            ("train", "③ Train\nsurrogate", True),
            ("predict", "④ Predict\nlibrary", True),
            ("escalate", "Escalate\n/ Buy", True),
        ]
        strip = QHBoxLayout()
        strip.setSpacing(4)
        self._btn_group = QButtonGroup(self)
        self._btn_group.setExclusive(True)
        self._stack = QStackedWidget()
        page_builders = {
            "library": self._library_page,
            "seed": self._seed_page,
            "acquire": self._acquire_page,
            "oracle": self._oracle_page,
            "train": self._train_page,
            "predict": self._predict_page,
            "escalate": self._escalate_page,
        }
        loop_keys = {"acquire", "oracle", "train", "predict"}

        # The acquire→oracle→train→predict steps repeat each round, so draw them
        # inside a dashed "loop box" carrying the Rounds control.
        loop_frame = QFrame()
        loop_frame.setObjectName("LoopBox")
        loop_frame.setStyleSheet("#LoopBox{border:2px dashed #2bb79a;border-radius:12px;}")
        lf = QVBoxLayout(loop_frame)
        lf.setContentsMargins(10, 6, 10, 10)
        lf.setSpacing(4)
        loop_head = QHBoxLayout()
        loop_title = QLabel("⟳ Active-learning loop   ×")
        loop_title.setStyleSheet("color:#0f766e;font-weight:700;")
        loop_head.addWidget(loop_title)
        loop_head.addWidget(self.rounds)
        loop_head.addWidget(QLabel("rounds"))
        loop_head.addStretch()
        lf.addLayout(loop_head)
        loop_strip = QHBoxLayout()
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
            else:
                _add_main(btn)
        back = QLabel("↺")
        back.setStyleSheet("color:#2bb79a;font-size:20px;font-weight:700;")
        back.setToolTip("Repeats back to ① Acquire each round until budget/convergence.")
        loop_strip.addWidget(back)
        strip.addStretch()
        layout.addLayout(strip)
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
        s1.addWidget(QLabel("Batch size:"))
        self.batch_size = self._spin(10000, 1, 10_000_000)
        s1.addWidget(self.batch_size)
        s1.addWidget(QLabel("Top hits:"))
        s1.addWidget(self.top_n)
        s1.addStretch()
        layout.addLayout(s1)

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

    # ======================================================================
    # Node strip
    # ======================================================================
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
        self.seed_size.setToolTip("Round-0 seed count (compounds docked before any model exists).")
        self.rounds = self._spin(5, 1, 100)
        self.rounds.setToolTip("Active-learning iterations: how many times the loop "
                               "(acquire → dock → train → predict) repeats.")
        self.seed_actives = PathField("optional SMILES of known binders (warm-start)", mode="file")
        self.top_n = self._spin(500, 1, 1_000_000)

    def _build_oracle_widgets(self) -> None:
        self.oracle_checks: dict = {}
        self.oracle_cfg: dict = {}        # name -> {input, metric, dir, modules, cmd}
        for name, (label, inhint, metric, direction, opts_hint) in _ORACLE_META.items():
            self.oracle_checks[name] = QCheckBox(label)
            inp = PathField(inhint, mode="file")
            met = QLineEdit(metric)
            met.setMaximumWidth(130)
            met.setToolTip("Target column name for this oracle's score (a training task).")
            dirc = NoScrollComboBox()
            dirc.addItems(["lower = better", "higher = better"])
            dirc.setCurrentIndex(0 if direction == "lower" else 1)
            mod = QLineEdit()
            mod.setPlaceholderText("module load … (optional)")
            cmd = QLineEdit()
            cmd.setPlaceholderText(f"override → {name}_*.sh {{batch}} {{receptor}} {{out}} (optional)")
            opts = QLineEdit()
            opts.setPlaceholderText(opts_hint or "extra flags for the built-in command (optional)")
            opts.setToolTip(
                "Extra flags spliced into the built-in command's {options}. REQUIRED for "
                "GNINA, which needs a binding box on top of the receptor."
                if name == "gnina" else
                "Extra flags for the built-in command, when it accepts {options}.")
            self.oracle_cfg[name] = {"input": inp, "metric": met, "dir": dirc,
                                     "modules": mod, "cmd": cmd, "options": opts}
            if name == "gnina":
                # GNINA is the one oracle that can either dock or rescore. Rescoring in a
                # loop only works if an EARLIER step in the same round left poses behind,
                # so the mode comes with a poses folder.
                gmode = NoScrollComboBox()
                for glabel, gvalue in (("dock (search a box)", "dock"),
                                       ("minimize then score", "minimize"),
                                       ("score pose as-is", "score")):
                    gmode.addItem(glabel, gvalue)
                gmode.setToolTip(
                    "dock: embed each batch SMILES in 3D and search the box — the normal "
                    "oracle mode.\n"
                    "minimize / score: RESCORE poses an earlier step already produced. An "
                    "active-learning batch is SMILES (no coordinates), so these need a "
                    "poses folder, and the oracle that makes those poses must run BEFORE "
                    "this one — use the ▲/▼ buttons to order them.")
                gmode.setMinimumWidth(170)
                gposes = QLineEdit()
                gposes.setPlaceholderText("gate/poses  or  oracle_gnina/poses")
                gposes.setToolTip(
                    "Folder of <compound_id>.sdf poses to rescore. A relative path is "
                    "resolved inside the current round, so 'gate/poses' is the DiffDock "
                    "gate's output and 'oracle_<name>/poses' a previous oracle's.")
                self.oracle_cfg[name].update({"mode": gmode, "poses_dir": gposes})
                gmode.currentIndexChanged.connect(lambda _i: self._refresh_oracle_rows())
        self.oracle_checks["glide"].setChecked(True)
        self.oracle_checks["boltz2"].setToolTip(
            "ML co-folding affinity (AlchemFold / Boltz-2): predicts pIC50 per ligand — "
            "GPU, no docking grid; its input is the protein sequence/FASTA.")
        self.oracle_checks["gnina"].setToolTip(
            "GNINA CNN docking (chemflow gnina-env install). Far cheaper per ligand than "
            "Glide and it needs NO wrapper script — ChemFlow runs it directly. Its input "
            "is a receptor .pdb, and it needs a BOX: put --gnina-autobox-ligand (a crystal "
            "ligand marking the site) in 'options'. Its default metric CNNaffinity is a "
            "predicted pK, so HIGHER is better — leave the direction on 'higher = better'.")
        self.oracle_checks["diffdock"].setToolTip(
            "DiffDock-L blind docking (chemflow diffdock-env install). No wrapper script "
            "and no box needed — just a receptor .pdb. Its score is the pose CONFIDENCE "
            "(higher = better), which rates whether the POSE looks right, not how tightly "
            "the compound binds, so it is a weak primary objective. It shines as the cheap "
            "'gate' on the Acquire step, or as a pose source: run it first, then a GNINA "
            "oracle in 'score' mode over oracle_diffdock/poses.")
        self.primary_oracle = NoScrollComboBox()
        self.primary_oracle.setToolTip(
            "Which oracle's metric drives batch selection each round; the others still "
            "train the surrogate as auxiliary (multitask) targets.")

    def _build_train_widgets(self) -> None:
        self.train_config = PathField("chemprop config.toml (positional arg to the train command)", mode="file")
        self.train_command = QLineEdit("chemflow train chemprop {config}")
        self.train_command.setToolTip("Surrogate training command. Placeholders: "
                                      "{config} (your conf.toml), {labels}, {model}.")

    def _build_predict_widgets(self) -> None:
        self.predict_command = QLineEdit(
            "chemflow predict --model {model} --library {library} --out {out} --uncertainty")
        self.predict_command.setToolTip("Library-wide prediction. Placeholders: {model} {library} {out}.")

    def _build_escalate_widgets(self) -> None:
        # 1) Hard constraints — choosable pass/fail factors applied FIRST to top hits.
        #    (key, label, default operator, default value)
        self._HARD_FACTORS = [
            ("MW",     "Molecular weight",        "<=", "500"),
            ("cLogP",  "cLogP",                   "<=", "5"),
            ("HBD",    "H-bond donors",           "<=", "5"),
            ("HBA",    "H-bond acceptors",        "<=", "10"),
            ("TPSA",   "TPSA",                    "<=", "140"),
            ("RotB",   "Rotatable bonds",         "<=", "10"),
            ("QED",    "QED",                     ">=", "0.5"),
            ("PAINS",  "PAINS alerts",            "==", "0"),
            ("score",  "Predicted / docking score", "<=", "0"),
        ]
        self.hard_factor_rows: dict = {}
        for key, label, op, val in self._HARD_FACTORS:
            cb = QCheckBox(label)
            opc = NoScrollComboBox()
            opc.addItems(["<=", ">=", "=="])
            opc.setCurrentText(op)
            opc.setMaximumWidth(56)
            ve = QLineEdit(val)
            ve.setMaximumWidth(72)
            self.hard_factor_rows[key] = {"check": cb, "op": opc, "value": ve}
        # 2) MPO — optional multi-parameter desirability ranking of survivors.
        self.mpo_enabled = QCheckBox("Apply MPO ranking")
        self.mpo_enabled.setToolTip("Optional: rank the survivors by a multi-parameter desirability "
                                    "score. Leave off to rank by the primary oracle metric only.")
        self.mpo_spec = QLineEdit()
        self.mpo_spec.setPlaceholderText(
            "MPO desirability, e.g. 0.4*pIC50 + 0.3*QED + 0.3*(1-SAscore)")
        self.mpo_spec.setEnabled(False)
        self.mpo_enabled.toggled.connect(self.mpo_spec.setEnabled)
        self.escalate_note = QLabel(
            "Pick the final compounds to act on. First the HARD CONSTRAINTS filter the top hits — "
            "check the factors to enforce and set each operator/value; a candidate must pass ALL "
            "checked ones. 'Predicted / docking score' uses the primary oracle metric (more factors, "
            "e.g. solubility/ADMET, can be added later). Then, optionally, MPO re-ranks the survivors "
            "by a desirability score; otherwise they're ranked by the primary metric. Survivors "
            "branch out: Buy purchasable ones, and/or escalate the best to MM-GBSA → Boltz-2 co-fold "
            "→ FEP (AlchemForge). Captured in the config as a post-run selection step.")
        self.escalate_note.setWordWrap(True)
        self.escalate_note.setObjectName("Muted")

    # ======================================================================
    # Per-node config pages
    # ======================================================================
    def _node_page(self, key: str, optional: bool, title: str, rows: list) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(10)
        head = QHBoxLayout()
        lbl = QLabel(title)
        lbl.setStyleSheet(f"font-weight:700;color:{_ACCENTS.get(key, '#0f172a')};font-size:15px;")
        head.addWidget(lbl)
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
        note = QLabel("Enamine REAL / ZINC20 auto-find their folder; Custom → type a glob or Browse.")
        note.setObjectName("Muted"); note.setWordWrap(True)
        return self._node_page(key, optional, "Chemical library", [lib_row, note])

    def _seed_page(self, key, optional) -> QWidget:
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Method:")); r1.addWidget(self.seed_method)
        r1.addWidget(QLabel("Seed size:")); r1.addWidget(self.seed_size)
        r1.addWidget(QLabel("Pool:")); r1.addWidget(self.seed_pool)
        r1.addStretch()
        r2 = self._labeled("Known actives:", self.seed_actives)
        make = action_button("Create seed")
        make.clicked.connect(lambda: self._seed())
        r3 = QHBoxLayout()
        r3.addWidget(make)
        r3.addStretch()
        note = QLabel(
            "Round 0 has no model yet, so the seed is chosen for COVERAGE, not score. Methods:\n"
            "  • diverse  (default) — MaxMin on Morgan fingerprints: picks the N most mutually "
            "dissimilar molecules, so the seed spans chemical space as widely as possible. Best "
            "for training a useful first surrogate. (Needs RDKit; oversamples a random pool first.)\n"
            "  • scaffold — Butina clustering of fingerprints, then one representative per cluster: "
            "coverage organized by scaffold/cluster rather than pure MaxMin spread. (Needs RDKit.)\n"
            "  • random  — fast uniform sample over the shards (byte-offset for plain text, streaming "
            "reservoir for .bz2/.gz). No RDKit, unbiased but not diversity-optimized; good for a quick "
            "start or a sanity run.\n"
            "Seed pool = how many compounds the diverse/scaffold pick draws from (0 = ~20× seed size); "
            "bigger pool = more diverse pick, slower. Known actives (a SMILES file) are force-included "
            "to warm-start the model with real binders. 'Create seed' writes the result to "
            "<job_name>/seed.smi.")
        note.setObjectName("Muted"); note.setWordWrap(True)
        return self._node_page(key, optional, "Seed (round 0 selection)", [r1, r2, r3, note])

    def _acquire_page(self, key, optional) -> QWidget:
        r1 = self._labeled("Acquisition:", self.strategy, 0)
        r1.addStretch()
        note = QLabel("From round 1 on, the surrogate ranks the whole library and this picks the next "
                      "batch — UCB/Thompson balance explore/exploit via the model's uncertainty; "
                      "greedy = pure exploit. Batch size is in Run settings. With multiple oracles, "
                      "the primary oracle's metric (set on the Oracle node) drives selection.")
        note.setObjectName("Muted"); note.setWordWrap(True)
        return self._node_page(key, optional, "① Acquire next batch", [r1, note])

    def _oracle_page(self, key, optional) -> QWidget:
        orow = QHBoxLayout()
        orow.addWidget(QLabel("Oracle tool(s):"))
        for cb in self.oracle_checks.values():
            orow.addWidget(cb)
        orow.addStretch()

        prow = QHBoxLayout()
        prow.addWidget(QLabel("Primary metric (drives selection):"))
        prow.addWidget(self.primary_oracle)
        prow.addStretch()

        # Per-oracle config, one card each, shown only when that oracle is checked.
        # The ORDER of these cards is the order the loop runs them in, and the user can
        # rearrange them with the ▲/▼ buttons — that is what makes a cascade expressible
        # (dock first, then rescore the poses it produced).
        self._oracle_rows: dict = {}
        self._oracle_step_labels: dict = {}
        self._oracle_arrows: dict = {}
        self._oracle_order = list(self.oracle_cfg)
        rows_w = QWidget()
        rows = QVBoxLayout(rows_w)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(6)
        self._oracle_rows_layout = rows
        for name, w in self.oracle_cfg.items():
            card = QWidget()
            cl = QVBoxLayout(card)
            cl.setContentsMargins(8, 6, 8, 6)
            cl.setSpacing(3)
            head = QHBoxLayout()
            step = QLabel("1.")
            step.setStyleSheet("font-weight:700;color:#9a5b12;")
            step.setToolTip("Position in the per-round oracle sequence.")
            step.setFixedWidth(24)
            self._oracle_step_labels[name] = step
            head.addWidget(step)
            title = QLabel(f"▸ {_ORACLE_META[name][0]}")
            title.setStyleSheet("font-weight:600;color:#9a5b12;")
            head.addWidget(title)
            head.addStretch()
            # The app-wide QPushButton rule carries padding: 9px 14px. A 30px-wide
            # button is then ALL padding and the glyph never renders, so these need
            # their own compact style — and dark-on-light to read on the cream card.
            arrow_css = (
                "QPushButton{padding:0px;margin:0px;font-size:13px;font-weight:700;"
                "min-width:26px;max-width:26px;min-height:22px;max-height:22px;"
                "color:#7a4a0f;background:#f6e3c8;"
                "border:1px solid #e0c49a;border-radius:4px;}"
                "QPushButton:hover{background:#eed3a8;border-color:#c89a50;}"
                "QPushButton:disabled{color:#c9b89d;border-color:#eadcc4;}")
            up = QPushButton("▲")
            up.setStyleSheet(arrow_css)
            up.setToolTip("Run this oracle earlier in the round.")
            up.clicked.connect(lambda _=False, n=name: self._move_oracle(n, -1))
            down = QPushButton("▼")
            down.setStyleSheet(arrow_css)
            down.setToolTip("Run this oracle later in the round.")
            down.clicked.connect(lambda _=False, n=name: self._move_oracle(n, +1))
            head.addWidget(up)
            head.addWidget(down)
            self._oracle_arrows[name] = (up, down)
            cl.addLayout(head)
            l1 = QHBoxLayout()
            l1.addWidget(QLabel("Input:")); l1.addWidget(w["input"], 1)
            l1.addWidget(QLabel("Metric:")); l1.addWidget(w["metric"]); l1.addWidget(w["dir"])
            cl.addLayout(l1)
            if "mode" in w:      # GNINA: dock vs the two rescoring modes
                lm = QHBoxLayout()
                lm.addWidget(QLabel("Mode:")); lm.addWidget(w["mode"])
                lm.addWidget(QLabel("Poses dir:")); lm.addWidget(w["poses_dir"], 1)
                cl.addLayout(lm)
            l2 = QHBoxLayout()
            l2.addWidget(QLabel("module load:")); l2.addWidget(w["modules"], 1)
            l2.addWidget(QLabel("cmd:")); l2.addWidget(w["cmd"], 1)
            cl.addLayout(l2)
            l3 = QHBoxLayout()
            l3.addWidget(QLabel("options:")); l3.addWidget(w["options"], 1)
            cl.addLayout(l3)
            # The card paints a light background over a DARK app theme, so the labels
            # inside it must be given a dark colour explicitly — otherwise they inherit the
            # theme's near-white text and become invisible on the cream card. Scoped by
            # object name so the nested inputs keep their own themed styling.
            card.setObjectName("OracleCard")
            card.setStyleSheet(
                "#OracleCard{background:#fffaf2;border:1px solid #f0d9b8;border-radius:8px;}"
                "#OracleCard QLabel{color:#0f172a;background:transparent;}"
                "#OracleCard QCheckBox{color:#0f172a;background:transparent;}")
            self._oracle_rows[name] = card
            rows.addWidget(card)
        self._relayout_oracles()

        note = QLabel("Pick one, or several for multi-fidelity. Cards run top to bottom "
                      "each round — use ▲/▼ to set the order, which matters when one "
                      "oracle consumes another's output (e.g. GNINA in 'dock' mode first, "
                      "then a second pass in 'score' mode over oracle_gnina/poses). "
                      "Each oracle has its own input and output "
                      "metric; every metric is a training target for the (multitask) surrogate, while the "
                      "primary metric drives which compounds are docked next. Glide/Vina/VSW dock a "
                      "grid/receptor; GNINA docks a receptor .pdb with CNN scoring (no wrapper script "
                      "needed — set its box in 'options'); Boltz-2 co-folds a FASTA (GPU). Mind the "
                      "DIRECTION: Glide/Vina scores are energies where lower is better, while GNINA "
                      "CNNaffinity and Boltz-2 pIC50 are higher-is-better. Note: the loop runs all "
                      "selected oracles per batch and records each metric, but surrogate training/"
                      "acquisition on multiple targets needs the multitask backend — until then it uses "
                      "the primary metric.")
        note.setObjectName("Muted"); note.setWordWrap(True)

        for cb in self.oracle_checks.values():
            cb.toggled.connect(lambda _=None: self._refresh_oracle_rows())
        self._refresh_oracle_rows()
        return self._node_page(key, optional, "② Dock / score the batch (oracle)",
                               [orow, prow, rows_w, note])

    def _refresh_oracle_rows(self) -> None:
        """Show config only for checked oracles; keep the primary selector in sync."""
        sel = self._selected_oracles()
        for name, card in getattr(self, "_oracle_rows", {}).items():
            card.setVisible(self.oracle_checks[name].isChecked())
        # Checking/unchecking changes the visible sequence, so the step numbers and the
        # end-arrows have to be recomputed here too — not only when an arrow is clicked.
        if getattr(self, "_oracle_arrows", None):
            self._relayout_oracles()
        # A poses folder only means anything in the two rescoring modes.
        for name, w in self.oracle_cfg.items():
            if "mode" in w:
                rescoring = (w["mode"].currentData() or "dock") in ("minimize", "score")
                w["poses_dir"].setEnabled(rescoring)
                w["poses_dir"].setPlaceholderText(
                    "gate/poses  or  oracle_gnina/poses" if rescoring
                    else "(only used by the rescoring modes)")
        cur = self.primary_oracle.currentText()
        self.primary_oracle.blockSignals(True)
        self.primary_oracle.clear()
        self.primary_oracle.addItems(sel or ["glide"])
        idx = self.primary_oracle.findText(cur)
        if idx >= 0:
            self.primary_oracle.setCurrentIndex(idx)
        self.primary_oracle.blockSignals(False)

    def _train_page(self, key, optional) -> QWidget:
        rc = self._labeled("Config:", self.train_config)
        r = self._labeled("Train cmd:", self.train_command)
        note = QLabel(
            "Command run once per round to (re)fit the ML surrogate on the compounds docked so far.\n"
            "  • {config} — your Chemprop config.toml (Browse above). ChemFlow's trainer takes it as a "
            "positional arg: `chemflow train chemprop config.toml`. The TOML carries the data path, "
            "SMILES/target columns, split, model, and output dir.\n"
            "  • {labels}/{model} — also available if you prefer flags over the TOML.\n"
            "The loop writes the cumulative labels to <job folder>/labels.csv each round (id + one "
            "column per oracle metric). Point your TOML's dataset at that file and set its target "
            "column to the metric; train on ALL rows and emit uncertainty (MC-dropout / ensemble) so "
            "UCB/Thompson can explore. Example: chemflow train chemprop {config}\n"
            "Uncheck 'Include this step' to plan a brute-force dock with no ML surrogate.")
        note.setObjectName("Muted"); note.setWordWrap(True)
        return self._node_page(key, optional, "③ Train surrogate", [rc, r, note])

    def _predict_page(self, key, optional) -> QWidget:
        r = self._labeled("Predict cmd:", self.predict_command)
        note = QLabel("Scores the whole library (ŷ ± σ) so acquisition can pick the next batch.")
        note.setObjectName("Muted"); note.setWordWrap(True)
        return self._node_page(key, optional, "④ Predict over full library", [r, note])

    def _escalate_page(self, key, optional) -> QWidget:
        grid_w = QWidget()
        grid = QGridLayout(grid_w)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(3)
        hdr = QLabel("Hard constraints — candidate must pass every checked factor:")
        hdr.setStyleSheet("font-weight:600;")
        grid.addWidget(hdr, 0, 0, 1, 3)
        for i, (fkey, _label, _op, _val) in enumerate(self._HARD_FACTORS, start=1):
            row = self.hard_factor_rows[fkey]
            grid.addWidget(row["check"], i, 0)
            grid.addWidget(row["op"], i, 1)
            grid.addWidget(row["value"], i, 2)
        grid.setColumnStretch(3, 1)
        r2 = QHBoxLayout()
        r2.addWidget(self.mpo_enabled)
        r2.addWidget(self.mpo_spec, 1)
        return self._node_page(key, optional, "Escalate / Buy", [grid_w, r2, self.escalate_note])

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
        # Modules are now per-oracle (see _oracles_spec); kept for API compatibility.
        return []

    def _selected_oracles(self) -> list[str]:
        """Checked oracles, in the ORDER the user arranged the cards.

        Order is meaningful: the loop runs the oracles in this sequence within each round,
        so a cascade works — e.g. GNINA 'dock' first to produce poses, then a second
        oracle that rescores them.
        """
        order = getattr(self, "_oracle_order", None) or list(self.oracle_checks)
        return [name for name in order if self.oracle_checks[name].isChecked()]

    def _move_oracle(self, name: str, delta: int) -> None:
        """Move one oracle card up (-1) or down (+1) among the SELECTED oracles.

        Stepping through the full list would be wrong in two ways: an unchecked oracle
        sitting between two checked ones would swallow the move (the click appears to do
        nothing), and the sequence the user sees is the checked one anyway. Unchecked
        oracles keep their relative place in the underlying list.
        """
        order = self._oracle_order
        selected = [n for n in order if self.oracle_checks[n].isChecked()]
        if name not in selected or len(selected) < 2:
            return
        target = selected.index(name) + delta
        if not 0 <= target < len(selected):
            return
        other = selected[target]
        i, j = order.index(name), order.index(other)
        order[i], order[j] = order[j], order[i]
        self._relayout_oracles()
        self._refresh_oracle_rows()

    def _relayout_oracles(self) -> None:
        """Re-add the cards in order, then renumber and gate the arrows.

        Numbering counts only the SELECTED oracles, so unchecking one closes the gap
        instead of leaving a 1., 4. sequence.
        """
        layout = getattr(self, "_oracle_rows_layout", None)
        if layout is not None:
            for name in self._oracle_order:
                card = self._oracle_rows.get(name)
                if card is not None:
                    layout.removeWidget(card)
            for pos, name in enumerate(self._oracle_order):
                card = self._oracle_rows.get(name)
                if card is not None:
                    layout.insertWidget(pos, card)

        selected = [n for n in self._oracle_order if self.oracle_checks[n].isChecked()]
        for name, label in self._oracle_step_labels.items():
            label.setText(f"{selected.index(name) + 1}." if name in selected else "")
        for name, (up, down) in self._oracle_arrows.items():
            # Only the ends of the visible sequence are dead; unchecked cards are hidden
            # anyway, so their arrows are simply switched off.
            up.setEnabled(bool(selected) and name in selected and name != selected[0])
            down.setEnabled(bool(selected) and name in selected and name != selected[-1])

    def _on_library_preset(self, name: str) -> None:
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
            "SMILES libraries (*.cxsmiles *.smi *.cxsmiles.bz2 *.cxsmiles.gz *.smi.bz2 *.smi.gz);;"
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
        for ext in ("cxsmiles.bz2", "cxsmiles.gz", "cxsmiles", "smi.bz2", "smi.gz", "smi"):
            n = len(list(d.glob(f"*.{ext}")))
            if n:
                c[ext] += n
        return c.most_common(1)[0][0] if c else None

    def _oracles_spec(self) -> tuple[list[dict], dict]:
        """Return (list of per-oracle dicts, primary dict) from the selected oracles.

        The list is in the user's chosen card order, and the loop runs it in that order.
        """
        sel = self._selected_oracles() or ["glide"]
        specs = []
        for name in sel:
            w = self.oracle_cfg[name]
            options = w["options"].text().strip()
            if "mode" in w:
                # GNINA's mode (and its poses folder when rescoring) ride along in the
                # same {options} string the built-in command template expands.
                mode = w["mode"].currentData() or "dock"
                extra = ["--gnina-mode", mode]
                if mode in ("minimize", "score") and w["poses_dir"].text().strip():
                    extra += ["--gnina-poses-dir", w["poses_dir"].text().strip()]
                options = " ".join(extra + ([options] if options else []))
            specs.append({
                "name": name,
                "receptor": w["input"].text().strip(),
                "metric": w["metric"].text().strip() or name,
                "lower_is_better": w["dir"].currentIndex() == 0,
                "modules": [m for m in w["modules"].text().replace(",", " ").split() if m],
                "command": w["cmd"].text().strip(),
                # Spliced into a built-in template's {options}; GNINA needs it for the box.
                "options": options,
            })
        primary = self.primary_oracle.currentText() or sel[0]
        if primary not in sel:
            primary = sel[0]
        prim = next(o for o in specs if o["name"] == primary)
        return specs, prim

    def _config_dict(self) -> dict:
        specs, prim = self._oracles_spec()
        return {
            "workdir": self.workdir.text().strip() or ".",
            "job_name": self.job_name.text().strip() or "al_run",
            "library": self.library_preset.currentText(),
            "library_shards": self.library.text().strip() or "screen_db/*.cxsmiles",
            "rounds": self.rounds.value(),
            "seed_size": self.seed_size.value(),
            "batch_size": self.batch_size.value(),
            "strategy": self.strategy.currentText(),
            "seed_method": self.seed_method.currentText(),
            "seed_pool": self.seed_pool.value(),
            "seed_actives": self.seed_actives.text().strip(),
            "top_n": self.top_n.value(),
            # Multi-oracle: each with its own input + metric (training targets).
            "oracles": specs,
            "primary_oracle": prim["name"],
            "primary_metric": prim["metric"],
            # Single-oracle back-compat (the current loop reads these = primary).
            "oracle": prim["name"],
            "receptor": prim["receptor"],
            "modules": prim["modules"],
            "oracle_command": prim["command"],
            "lower_is_better": prim["lower_is_better"],
            "train_command": self.train_command.text().strip(),
            "train_config": self.train_config.text().strip(),
            "predict_command": self.predict_command.text().strip(),
            "escalate": {
                "hard_constraints": [
                    {"property": k, "op": r["op"].currentText(), "value": r["value"].text().strip()}
                    for k, r in self.hard_factor_rows.items() if r["check"].isChecked()
                ],
                "mpo_enabled": self.mpo_enabled.isChecked(),
                "mpo": self.mpo_spec.text().strip(),
            },
            "nodes_enabled": {k: cb.isChecked() for k, cb in self._node_enabled.items()},
        }

    def _write_config(self) -> str | None:
        import yaml

        job_dir = self._job_dir()                     # <cwd>/<workdir>/<job_name>, created
        name = Path(self.config.text().strip() or "al.yaml").name or "al.yaml"
        path = job_dir / name                         # config lives inside the job folder
        data = self._config_dict()
        # Point the backend's output at THIS folder (no nested <job>/<job_name>): the
        # config sits in the job dir, so workdir=<job_dir> + empty job_name => outputs here.
        data["workdir"] = str(job_dir)
        data["job_name"] = ""
        try:
            path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        except OSError as exc:
            self.status.setText(f"Could not write config: {exc}")
            return None
        self.config.setText(str(path))                # subsequent Run/Seed use this path
        self.status.setText(f"Wrote {path}. All prepared files go to {job_dir}. "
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
        if self._console is None:
            self.status.setText("No console attached; run from a terminal: "
                                f"chemflow active-learn run {cfg}" + (" --dry-run" if dry else ""))
            return
        argv = ["active-learn", "run", cfg]
        if dry:
            argv.append("--dry-run")
        self._console.run(argv)
        self.status.setText(("Dry run: " if dry else "Running: ")
                            + f"active-learning loop (oracle: {', '.join(self._selected_oracles()) or 'glide'}); "
                            f"outputs → {self._job_dir(create=False)}. Watch the Activity console.")

    def _scaffold(self) -> None:
        if self._console is None:
            self.status.setText("No console attached; run: chemflow active-learn scaffold")
            return
        dest = str(self._job_dir())          # into <workdir>/<job_name>/
        self._console.run(["active-learn", "scaffold", "--dir", dest])
        self.status.setText(f"Writing helper scripts (vsw_template.inp, vsw_dock.sh, …) to {dest}. "
                            "Edit vsw_template.inp (grid/constraints) before running.")

    def _seed(self) -> None:
        if self._console is None:
            self.status.setText("No console attached; run: chemflow active-learn seed --db …")
            return
        db = self.library.text().strip()
        if not db:
            self.status.setText("Set the Library node first (preset auto-finds, or Browse a custom folder).")
            return
        job_dir = self._job_dir()            # create <workdir>/<job_name>/ now
        seed_out = str(job_dir / "seed.smi")
        argv = ["active-learn", "seed", "--library", self.library_preset.currentText(),
                "--db", db,
                "--n", str(self.seed_size.value()),
                "--method", self.seed_method.currentText(),
                "--pool", str(self.seed_pool.value()),
                "-o", seed_out]
        actives = self.seed_actives.text().strip()
        if actives:
            argv += ["--actives", actives]
        self._console.run(argv)
        self.status.setText(f"Selecting {self.seed_size.value()} seed compounds "
                            f"({self.seed_method.currentText()}) → {seed_out}. Watch the console.")
