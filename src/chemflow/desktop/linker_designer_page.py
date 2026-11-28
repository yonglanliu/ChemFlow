"""ChemFlow Studio page: design a PROTAC linker with a Maestro-style workspace.

Load any number of structures (SMILES, .sdf, .mol, .mol2, .pdb). Each becomes an
entry in a table where you can:

* **Include** (the "In" checkbox) — show/hide it in PyMOL; several can be displayed at
  once (ligands as sticks, proteins as cartoon).
* **Select** (click the row) — mark entries so you can delete them.

The 3D view is a live **PyMOL** session (see :mod:`chemflow.viz.pymol_link`), not an
embedded canvas. To design a linker, click one atom on each of the two warheads you want to
join *in PyMOL*; the page picks the click up, shows it as a coloured sphere and assigns the
warhead role. LinkInvent then proposes linkers scored for length, properties and 3D pocket
fit, and selecting a row loads that PROTAC into PyMOL.

The chemistry is the shared backend in :mod:`chemflow.generative.reinvent.linker`; the PyMOL
bridge is :mod:`chemflow.viz.pymol_linker`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTemporaryDir, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from chemflow.desktop.widgets.forms import (
    NoScrollComboBox,
    NoScrollDoubleSpinBox,
    NoScrollSpinBox,
)
from chemflow.generative.reinvent.linker.modes import (
    BITOPIC,
    MODES,
    PROTAC,
    REACH_EXTENDED,
    attachment_gap,
    describe_gap,
    suggest_length_window,
)
from chemflow.generative.reinvent.linker.geom_reward import PoseRewardParams
from chemflow.generative.reinvent.linker.steer import RewardParams, SteerParams

_AMINO_ACIDS = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}

# Role labels shown in the table. In PyMOL, A carbons are green and B carbons are blue.
_ROLE_NONE = "—"
_ROLE_A = "Ligand A"
_ROLE_B = "Ligand B"

_PICK_POLL_MS = 700


class _Entry:
    """One loaded structure in the workspace."""

    __slots__ = ("id", "title", "kind", "mol", "pdb_text", "path", "has_3d", "atom", "included", "role")

    def __init__(self, eid, title, kind, *, mol=None, pdb_text=None, path=None, has_3d=False):
        self.id = eid
        self.title = title
        self.kind = kind            # "ligand" or "protein"
        self.mol = mol              # RDKit Mol (ligands)
        self.pdb_text = pdb_text    # PDB text (proteins)
        self.path = path            # source file (proteins: used for fit geometry)
        self.has_3d = has_3d
        self.atom = None            # picked attachment atom index (ligands)
        self.included = True        # shown in PyMOL
        self.role = None            # "A" or "B" for the two warheads; None otherwise


class _DesignWorker(QThread):
    finished_ok = Signal(list, bool)
    failed = Signal(str)
    progressed = Signal(str)

    def __init__(self, head1, head2, opts, models, fit, fit_top, parent=None, *, library=None):
        super().__init__(parent)
        self._args = (head1, head2, opts, models, fit, fit_top)
        self._library = library      # (path, min_length, max_length) for library search, else None

    def run(self):
        head1, head2, opts, models, fit, fit_top = self._args
        log = lambda line: self.progressed.emit(line)
        try:
            if self._library is not None:
                from chemflow.generative.reinvent.linker.library import design_from_library

                path, min_len, max_len, min_rings, max_rings, sdf_path = self._library
                candidates = design_from_library(
                    head1, head2, path, models=models, fit=fit, fit_top=fit_top,
                    min_length=min_len, max_length=max_len, log=log,
                    min_rings=min_rings, max_rings=max_rings, sdf_path=sdf_path,
                )
            else:
                from chemflow.generative.reinvent.linker.designer import design_linkers

                candidates = design_linkers(
                    head1, head2, opts, models=models, fit=fit, fit_top=fit_top, log=log,
                )
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        self.finished_ok.emit(candidates, fit is not None)


class LinkerDesignerPage(QWidget):
    """PROTAC linker designer page for ChemFlow Studio (Maestro-style workspace)."""

    def __init__(self, parent=None, console=None):
        super().__init__(parent)
        self._console = console
        self.working_directory = str(Path(".").resolve())
        self._entries: list[_Entry] = []
        self._next_id = 1
        self._refreshing = False
        self._candidates: list = []
        self._with_fit = False
        self._scene_loaded: set[int] = set()     # entry ids currently loaded in PyMOL
        self._length_manual = False              # user typed their own linker-length range
        self._pymol_ready = False                # helper registered in the live session
        self._last_pick_problem = ""
        self._html_dir = QTemporaryDir("chemflow_linker_XXXXXX")
        if self._html_dir.isValid() and self._html_dir.path():
            self._scene_dir = Path(self._html_dir.path())
        else:
            import tempfile
            self._scene_dir = Path(tempfile.mkdtemp(prefix="chemflow_linker_"))
        self._scene_dir.mkdir(parents=True, exist_ok=True)

        root = QVBoxLayout(self)
        title = QLabel("Linker Designer — PROTAC and bitopic inhibitors")
        title.setObjectName("PageTitle")
        root.addWidget(title)
        subtitle = QLabel(
            "Load any structures (SMILES, SDF, MOL, MOL2, PDB, mmCIF). They appear in PyMOL; tick "
            "“In” to show or hide one. In PyMOL, click ONE reactive atom on each of the two "
            "warheads — the page picks the clicks up, marks them as spheres and assigns "
            "Ligand A / Ligand B — then press Generate Linkers. Proteins load as background."
        )
        subtitle.setObjectName("Muted")
        subtitle.setWordWrap(True)
        root.addWidget(subtitle)

        # -- load controls --------------------------------------------------
        top = QHBoxLayout()
        b_file = QPushButton("Load File…")
        b_file.setToolTip("Load one or more .sdf / .mol / .mol2 / .pdb / .cif / .smi files")
        b_file.clicked.connect(self._load_files)
        top.addWidget(b_file)

        self.smiles_edit = QLineEdit()
        self.smiles_edit.setPlaceholderText("Paste a SMILES and press Add…")
        self.smiles_edit.returnPressed.connect(self._add_smiles_from_box)
        top.addWidget(self.smiles_edit, 1)
        b_smi = QPushButton("Add SMILES")
        b_smi.clicked.connect(self._add_smiles_from_box)
        top.addWidget(b_smi)

        bex = QPushButton("Try Example")
        bex.setToolTip("Load two example warheads with their attachment atoms pre-picked")
        bex.clicked.connect(self._load_example)
        top.addWidget(bex)
        root.addLayout(top)

        # -- PyMOL controls -------------------------------------------------
        pym = QHBoxLayout()
        self.open_pymol_btn = QPushButton("Open / connect PyMOL")
        self.open_pymol_btn.setToolTip("Start PyMOL (or attach to the running session) and send "
                                       "the workspace to it")
        self.open_pymol_btn.clicked.connect(self._open_pymol)
        pym.addWidget(self.open_pymol_btn)
        reset_view = QPushButton("Reset view")
        reset_view.setToolTip("Re-centre PyMOL on the workspace")
        reset_view.clicked.connect(self._reset_view)
        pym.addWidget(reset_view)
        self.auto_pick = QCheckBox("Pick atoms by clicking in PyMOL")
        self.auto_pick.setChecked(True)
        self.auto_pick.setToolTip("Watch PyMOL's click selection and use it as the attachment atom")
        pym.addWidget(self.auto_pick)
        use_sel = QPushButton("Use PyMOL selection now")
        use_sel.setToolTip("Read the current PyMOL selection (sele) immediately")
        use_sel.clicked.connect(lambda: self._poll_picks(force=True))
        pym.addWidget(use_sel)
        pym.addStretch()
        root.addLayout(pym)
        self.pymol_status = QLabel("")
        self.pymol_status.setObjectName("Muted")
        self.pymol_status.setWordWrap(True)
        root.addWidget(self.pymol_status)
        self._refresh_pymol_status()

        panel_scroll = QScrollArea()
        panel_scroll.setWidgetResizable(True)
        panel_scroll.setFrameShape(QFrame.Shape.NoFrame)
        panel_scroll.setWidget(self._build_panel())
        root.addWidget(panel_scroll, 1)

        self.status = QLabel("Load structures to begin.")
        self.status.setObjectName("Muted")
        root.addWidget(self.status)

        # PyMOL has no click callback over XML-RPC, so watch its selection.
        self._pick_timer = QTimer(self)
        self._pick_timer.setInterval(_PICK_POLL_MS)
        self._pick_timer.timeout.connect(self._poll_picks)
        self._pick_timer.start()

    # -- panel -------------------------------------------------------------
    def _build_panel(self) -> QWidget:
        panel = QWidget()
        col = QVBoxLayout(panel)

        col.addWidget(QLabel("Workspace entries:"))
        self.entry_table = QTableWidget(0, 5)
        self.entry_table.setHorizontalHeaderLabels(["In", "Title", "Type", "Role", "Atom"])
        self.entry_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.entry_table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.entry_table.verticalHeader().setVisible(False)
        self.entry_table.itemChanged.connect(self._entry_item_changed)
        hh = self.entry_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.entry_table.setMinimumHeight(170)
        self.entry_table.setMaximumHeight(260)
        self.entry_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        col.addWidget(self.entry_table)

        row = QHBoxLayout()
        del_btn = QPushButton("Delete Selected")
        del_btn.setToolTip("Remove the selected entries from the workspace and from PyMOL "
                           "(also: Delete key, or right-click a row)")
        del_btn.clicked.connect(self._delete_selected)
        all_btn = QPushButton("Delete All")
        all_btn.setToolTip("Remove every workspace entry and the generated pose from PyMOL")
        all_btn.clicked.connect(self._delete_all)
        pose_btn = QPushButton("Remove Pose")
        pose_btn.setToolTip("Remove the generated PROTAC pose (cfl_pose) from PyMOL")
        pose_btn.clicked.connect(self._remove_pose)
        clr_btn = QPushButton("Clear Atom")
        clr_btn.setToolTip("Clear the picked attachment atom on the selected ligand(s)")
        clr_btn.clicked.connect(self._clear_atom_selected)
        row.addWidget(del_btn)
        row.addWidget(all_btn)
        row.addWidget(pose_btn)
        row.addWidget(clr_btn)
        row.addStretch()
        col.addLayout(row)

        # Delete / Backspace on the table, and a right-click menu.
        from PySide6.QtGui import QKeySequence, QShortcut

        for key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            shortcut = QShortcut(QKeySequence(key), self.entry_table)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(self._delete_selected)
        self.entry_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.entry_table.customContextMenuRequested.connect(self._entry_context_menu)

        col.addWidget(QLabel("Linker source:"))
        self.source_combo = NoScrollComboBox()
        self.source_combo.addItems(["LinkInvent (de novo generation)", "Linker library (search, e.g. Enamine)"])
        self.source_combo.currentIndexChanged.connect(self._update_source)
        col.addWidget(self.source_combo)

        # --- design type + linker length window (shared by LinkInvent and library search) ---
        col.addWidget(QLabel("Design type:"))
        self.mode_combo = NoScrollComboBox()
        for m in MODES.values():
            self.mode_combo.addItem(m.label, m.key)
        self.mode_combo.setToolTip("\n\n".join(f"{m.label}: {m.description}" for m in MODES.values()))
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        col.addWidget(self.mode_combo)
        self.mode_hint = QLabel("")
        self.mode_hint.setWordWrap(True)
        self.mode_hint.setObjectName("Muted")
        col.addWidget(self.mode_hint)

        len_row = QHBoxLayout()
        self.auto_len = QCheckBox("Linker length (bonds) from pose gap")
        self.auto_len.setToolTip(
            "Measure the distance between your two attachment atoms and keep only linkers long "
            "enough to span it (and not much longer). Needs 3D poses in one coordinate frame. "
            "Untick to set the window by hand; 0 means no limit.")
        self.auto_len.toggled.connect(self._length_toggled)
        len_row.addWidget(self.auto_len)
        len_row.addWidget(QLabel("min"))
        self.min_len_spin = NoScrollSpinBox()
        self.min_len_spin.setRange(0, 60)
        self.min_len_spin.setToolTip("0 = no minimum")
        len_row.addWidget(self.min_len_spin)
        len_row.addWidget(QLabel("max"))
        self.max_len_spin = NoScrollSpinBox()
        self.max_len_spin.setRange(0, 60)
        self.max_len_spin.setToolTip("0 = no maximum")
        for spin in (self.min_len_spin, self.max_len_spin):
            spin.valueChanged.connect(self._length_edited)       # typing switches off auto
        len_row.addWidget(self.max_len_spin)
        len_row.addStretch()
        col.addLayout(len_row)
        self.gap_label = QLabel("")
        self.gap_label.setWordWrap(True)
        self.gap_label.setObjectName("Muted")
        col.addWidget(self.gap_label)

        ring_row = QHBoxLayout()
        self.ring_check = QCheckBox("Limit rings in the linker:")
        self.ring_check.setToolTip(
            "Keep only linkers with this many rings (a 'cycle'). Set both to 1 for exactly "
            "one ring, 0 and 0 for an acyclic chain. This filters what LinkInvent samples; it "
            "does not steer the model, so raise 'Linkers to sample' to keep enough.")
        ring_row.addWidget(self.ring_check)
        ring_row.addWidget(QLabel("min"))
        self.min_ring_spin = NoScrollSpinBox()
        self.min_ring_spin.setRange(0, 6)
        self.min_ring_spin.setValue(1)
        ring_row.addWidget(self.min_ring_spin)
        ring_row.addWidget(QLabel("max"))
        self.max_ring_spin = NoScrollSpinBox()
        self.max_ring_spin.setRange(0, 6)
        self.max_ring_spin.setValue(1)
        ring_row.addWidget(self.max_ring_spin)
        ring_row.addStretch()
        col.addLayout(ring_row)

        # Whether a rare window is hit at all is otherwise down to the seed, not the settings.
        rounds_row = QHBoxLayout()
        self.rounds_check = QCheckBox("Keep resampling with new seeds until")
        self.rounds_check.setChecked(True)
        self.rounds_check.setToolTip(
            "When the window sits in the tail of what the model produces, one batch is a "
            "lottery: the same settings give several usable linkers or none depending only on "
            "the seed. With this on, each round draws with a different seed and the survivors "
            "accumulate until the target is met or the round budget runs out.")
        rounds_row.addWidget(self.rounds_check)
        self.want_spin = NoScrollSpinBox()
        self.want_spin.setRange(1, 1000)
        self.want_spin.setValue(50)
        self.want_spin.setToolTip("How many linkers must fall inside the window before stopping.")
        rounds_row.addWidget(self.want_spin)
        rounds_row.addWidget(QLabel("linkers fit, max"))
        self.rounds_spin = NoScrollSpinBox()
        self.rounds_spin.setRange(1, 200)
        self.rounds_spin.setValue(12)
        self.rounds_spin.setToolTip("Give up after this many rounds. Each round is one full "
                                    "sampling run of 'Linkers to sample'.")
        rounds_row.addWidget(self.rounds_spin)
        rounds_row.addWidget(QLabel("rounds"))
        rounds_row.addStretch()
        col.addLayout(rounds_row)
        for w in (self.want_spin, self.rounds_spin):
            w.setEnabled(True)
        self.rounds_check.toggled.connect(self.want_spin.setEnabled)
        self.rounds_check.toggled.connect(self.rounds_spin.setEnabled)
        for w in (self.min_ring_spin, self.max_ring_spin):
            w.setEnabled(False)
        self.ring_check.toggled.connect(self.min_ring_spin.setEnabled)
        self.ring_check.toggled.connect(self.max_ring_spin.setEnabled)

        # REINVENT4 cannot restrict length while sampling; steering trains it toward the window.
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Job name:"))
        self.job_name_edit = QLineEdit("linker_design")
        self.job_name_edit.setMaximumWidth(170)
        self.job_name_edit.setToolTip(
            "Everything this job produces goes to <working folder>/<job name>/ — inputs/, "
            "scripts/, results/ and the RL run — so one folder holds the whole job. It is "
            "also the SLURM --job-name when you submit.")
        self.job_name_edit.textChanged.connect(lambda _=None: self._update_job_hint())
        mode_row.addWidget(self.job_name_edit)
        self.job_path_label = QLabel("")
        self.job_path_label.setObjectName("Muted")
        mode_row.addWidget(self.job_path_label, 1)
        col.addLayout(mode_row)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Generation:"))
        self.gen_mode = NoScrollComboBox()
        self.gen_mode.addItems(["Direct sampling", "Steered learning (RL)"])
        self.gen_mode.setToolTip(
            "Direct sampling: ask the model for molecules and keep the ones that fit. Fast "
            "(minutes), and the model is unchanged — so the yield is whatever the prior "
            "already produces.\n\n"
            "Steered learning: first fine-tune the model toward your length/ring window (and, "
            "with 3D poses, the pose-aware reward), then sample from it. Slow — minutes on a "
            "GPU, hours on a CPU — but it moves the distribution onto the target.\n\n"
            "Try direct sampling first: if the window is already in the tail of what the prior "
            "makes, steering is wasted effort.")
        self.gen_mode.setMinimumWidth(190)
        self.gen_mode.currentIndexChanged.connect(lambda _=None: self._update_mode_visibility())
        mode_row.addWidget(self.gen_mode)
        self.mode_hint_label = QLabel("")
        self.mode_hint_label.setObjectName("Muted")
        self.mode_hint_label.setWordWrap(True)
        mode_row.addWidget(self.mode_hint_label, 1)
        col.addLayout(mode_row)

        # Everything below belongs to steered learning only, and is hidden for direct
        # sampling: showing RL knobs that cannot do anything is worse than not showing them.
        self.steer_group = QWidget()
        sg = QVBoxLayout(self.steer_group)
        sg.setContentsMargins(0, 0, 0, 0)

        steer_row = QHBoxLayout()
        steer_row.addWidget(QLabel("Train for up to"))
        self.steer_steps = NoScrollSpinBox()
        self.steer_steps.setRange(5, 1000)
        self.steer_steps.setValue(100)
        self.steer_steps.setToolTip("Maximum RL steps. It stops early once most samples are in "
                                    "the window. 64 molecules are scored per step.")
        steer_row.addWidget(self.steer_steps)
        steer_row.addWidget(QLabel("steps before sampling"))
        steer_row.addStretch()
        sg.addLayout(steer_row)

        # --- every steering / window number, editable. [ref] = REINVENT4's shipped example ---
        adv = QFrame()
        adv.setFrameShape(QFrame.Shape.StyledPanel)
        av = QVBoxLayout(adv)
        av.addWidget(QLabel("Advanced steering parameters (defaults: REINVENT4's example config "
                            "where it gives one, marked [ref])"))

        def dspin(low, high, value, decimals, tip, step=None):
            w = NoScrollDoubleSpinBox()
            w.setRange(low, high)
            w.setDecimals(decimals)
            w.setValue(value)
            if step:
                w.setSingleStep(step)
            w.setToolTip(tip)
            return w

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Molecules/step [ref 64]:"))
        self.steer_batch = NoScrollSpinBox()
        self.steer_batch.setRange(8, 1000)
        self.steer_batch.setValue(SteerParams.batch_size)
        row1.addWidget(self.steer_batch)
        row1.addWidget(QLabel("Min steps [ref 25]:"))
        self.steer_min_steps = NoScrollSpinBox()
        self.steer_min_steps.setRange(1, 1000)
        self.steer_min_steps.setValue(SteerParams.min_steps)
        row1.addWidget(self.steer_min_steps)
        row1.addWidget(QLabel("Stop at mean score [ref 0.6-0.7]:"))
        self.steer_stop = dspin(0.05, 1.0, SteerParams.stop_score, 2,
                                "RL ends (after the minimum steps) when the batch-average "
                                "score reaches this. Lower keeps more diversity; higher puts "
                                "more samples in the window.", 0.05)
        row1.addWidget(self.steer_stop)
        row1.addStretch()
        av.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Sigma [ref 128]:"))
        self.steer_sigma = dspin(1, 10000, SteerParams.sigma, 0,
                                 "DAP reward scale: higher = the score pulls the agent harder "
                                 "away from the prior.", 8)
        row2.addWidget(self.steer_sigma)
        row2.addWidget(QLabel("Learning rate [ref 0.0001]:"))
        self.steer_rate = dspin(0.000001, 0.1, SteerParams.rate, 6,
                                "Optimiser step size. If the average score barely moves, "
                                "raise it (e.g. 0.0005).", 0.00005)
        row2.addWidget(self.steer_rate)
        row2.addStretch()
        av.addLayout(row2)

        row3 = QHBoxLayout()
        self.steer_auto_k = QCheckBox("Auto edge steepness")
        self.steer_auto_k.setChecked(True)
        self.steer_auto_k.setToolTip(
            "How sharply the length score falls off outside the window, per bond. Auto scales "
            "it to the window width the way REINVENT4's example does (about 12 orders of "
            "magnitude across the window), kept between 0.7 and 3.0.")
        row3.addWidget(self.steer_auto_k)
        self.steer_k = dspin(0.1, 10.0, 2.0, 2, "Score drops 10^k per bond outside the window.", 0.1)
        self.steer_k.setEnabled(False)
        self.steer_auto_k.toggled.connect(lambda on: self.steer_k.setEnabled(not on))
        row3.addWidget(self.steer_k)
        row3.addStretch()
        av.addLayout(row3)

        row4 = QHBoxLayout()
        row4.addWidget(QLabel("Window from gap — Å per bond, extended:"))
        self.reach_ext = dspin(0.5, 3.0, REACH_EXTENDED, 2,
                               "End-to-end reach per bond of a fully stretched chain (sets the "
                               "MINIMUM length). 1.25 zig-zag, ~1.45 linear units; 1.5 is the "
                               "safe ceiling.", 0.05)
        self.reach_ext.valueChanged.connect(lambda _=None: self._update_length_state())
        row4.addWidget(self.reach_ext)
        row4.addWidget(QLabel("folded:"))
        self.reach_fold = dspin(0.2, 3.0, BITOPIC.reach_folded, 2,
                                "Reach per bond of a strongly folded chain (sets the MAXIMUM "
                                "length). Smaller = allow longer, more coiled linkers.", 0.05)
        self.reach_fold.valueChanged.connect(lambda _=None: self._update_length_state())
        row4.addWidget(self.reach_fold)
        reset = QPushButton("Reset to reference")
        reset.setToolTip("Put every value above back to REINVENT4's example / the mode defaults")
        reset.clicked.connect(self._reset_steer_defaults)
        row4.addWidget(reset)
        row4.addStretch()
        av.addLayout(row4)
        sg.addWidget(adv)

        # --- the reward itself: which terms, how much each counts ---
        rw = QFrame()
        rw.setFrameShape(QFrame.Shape.StyledPanel)
        rv = QVBoxLayout(rw)
        self.reward_check = QCheckBox("Pose-aware reward (uses your two poses and the protein)")
        self.reward_check.setChecked(True)
        self.reward_check.setToolTip(
            "Steering rewards linkers that (1) reach from your warhead A attachment point to "
            "warhead B's with the right exit directions, (2) do not clash with the loaded "
            "protein, and (3) stay drug-like and rigid. Needs 3D poses for both ligands in one "
            "frame. Off = steer on length/ring window only.")
        rv.addWidget(self.reward_check)
        rv.addWidget(QLabel("Terms and weights (relative; REINVENT4 normalises them):"))

        def term(label, tip, weight, checked=True):
            row = QHBoxLayout()
            box = QCheckBox(label)
            box.setChecked(checked)
            box.setToolTip(tip)
            spin = dspin(0.05, 10.0, weight, 2, "Relative weight of this term.", 0.1)
            row.addWidget(box)
            row.addWidget(QLabel("weight"))
            row.addWidget(spin)
            row.addStretch()
            rv.addLayout(row)
            return box, spin

        self.rw_geom, self.rw_geom_w = term(
            "Geometric match", "Best linker conformer superimposed on the 4 reference points "
            "(both attachment atoms + their exit directions): RMSD -> score.",
            RewardParams.geometry_weight)
        self.rw_pocket, self.rw_pocket_w = term(
            "Pocket clearance", "Fraction of the geometry-fitting conformers that avoid clashes "
            "with protein heavy atoms. Skipped when no protein is loaded.",
            RewardParams.pocket_weight)
        self.rw_drug, self.rw_qed_w = term(
            "Drug-likeness: QED", "RDKit QED of the whole molecule.", RewardParams.qed_weight)
        self.rw_sa_w = dspin(0.05, 10.0, RewardParams.sa_weight, 2,
                             "Weight of the synthetic-accessibility term (SA score 1-10; "
                             "0.5 at the midpoint below, easier = higher).", 0.1)
        self.rw_sa_mid = dspin(2.0, 8.0, RewardParams.sa_mid, 1,
                               "SA score at which the term is 0.5.", 0.5)
        sa_row = QHBoxLayout()
        sa_row.addWidget(QLabel("   + SA score weight"))
        sa_row.addWidget(self.rw_sa_w)
        sa_row.addWidget(QLabel("midpoint"))
        sa_row.addWidget(self.rw_sa_mid)
        sa_row.addStretch()
        rv.addLayout(sa_row)
        self.rw_length, self.rw_length_w = term(
            "Length guide (soft)", "A gentle linker-length term from the pose gap or your range, "
            "so RL still learns while the pose terms are near 0.", RewardParams.length_weight)
        self.rw_rigid, self.rw_rotb_w = term(
            "Rigidity: few linker rotatable bonds", "Rewards linkers with fewer rotatable bonds "
            "(rigid linkers suit bitopic ligands).", RewardParams.rotb_weight)
        self.rw_rotb_mid = dspin(0, 20, RewardParams.rotb_mid, 0,
                                 "Linker rotatable bonds at which the term is 0.5.", 1)
        rot_row = QHBoxLayout()
        rot_row.addWidget(QLabel("   rotatable bonds midpoint"))
        rot_row.addWidget(self.rw_rotb_mid)
        rot_row.addStretch()
        rv.addLayout(rot_row)

        pose_row = QHBoxLayout()
        pose_row.addWidget(QLabel("Pose scorer: conformers"))
        self.pose_confs = NoScrollSpinBox()
        self.pose_confs.setRange(5, 300)
        self.pose_confs.setValue(PoseRewardParams.n_confs)
        pose_row.addWidget(self.pose_confs)
        pose_row.addWidget(QLabel("sigma (Å)"))
        self.pose_sigma = dspin(0.1, 3.0, PoseRewardParams.sigma, 2,
                                "RMSD at which the geometry score falls to ~0.6.", 0.05)
        pose_row.addWidget(self.pose_sigma)
        pose_row.addWidget(QLabel("clash cutoff (Å)"))
        self.pose_cutoff = dspin(2.0, 4.5, PoseRewardParams.clash_cutoff, 1,
                                 "Linker-to-protein heavy-atom distance counted as a contact.", 0.1)
        pose_row.addWidget(self.pose_cutoff)
        pose_row.addStretch()
        rv.addLayout(pose_row)
        sg.addWidget(rw)
        col.addWidget(self.steer_group)
        # --- generative (LinkInvent) fields ---
        self.generative_box = QWidget()
        gbox = QVBoxLayout(self.generative_box)
        gbox.setContentsMargins(0, 0, 0, 0)
        gbox.addWidget(QLabel("REINVENT4 executable:"))
        from chemflow.generative.reinvent.locate import find_reinvent_command
        self.reinvent_edit = QLineEdit(find_reinvent_command())
        gbox.addWidget(self.reinvent_edit)
        install_reinvent = QPushButton("Install REINVENT4 env…")
        install_reinvent.setToolTip("Create a separate 'reinvent' conda env from the bundled source "
                                    "(runs in the Activity console); its executable is auto-detected")
        install_reinvent.clicked.connect(self._install_reinvent_env)
        gbox.addWidget(install_reinvent)
        gbox.addWidget(QLabel("linkinvent.prior (or a steered .chkpt to reuse):"))
        prior_row = QHBoxLayout()
        self.prior_edit = QLineEdit(os.environ.get("LINKINVENT_PRIOR", ""))
        self.prior_edit.textChanged.connect(lambda _=None: self._update_ready())
        prior_browse = QPushButton("Browse…")
        prior_browse.clicked.connect(self._browse_prior)
        prior_row.addWidget(self.prior_edit, 1)
        prior_row.addWidget(prior_browse)
        gbox.addLayout(prior_row)
        col.addWidget(self.generative_box)

        # --- library (search) fields ---
        self.library_box = QWidget()
        lbox = QVBoxLayout(self.library_box)
        lbox.setContentsMargins(0, 0, 0, 0)
        lbox.addWidget(QLabel("Linker library file (.smi / .csv / .sdf of bifunctional linkers):"))
        lib_row = QHBoxLayout()
        self.library_edit = QLineEdit(os.environ.get("LINKER_LIBRARY", ""))
        self.library_edit.textChanged.connect(lambda _=None: self._update_ready())
        lib_browse = QPushButton("Browse…")
        lib_browse.clicked.connect(self._browse_library)
        lib_row.addWidget(self.library_edit, 1)
        lib_row.addWidget(lib_browse)
        lbox.addLayout(lib_row)
        col.addWidget(self.library_box)
        self.library_box.setVisible(False)

        self.sel_label = QLabel("No attachment atoms picked yet.")
        self.sel_label.setWordWrap(True)
        col.addWidget(self.sel_label)

        opts = QHBoxLayout()
        opts.addWidget(QLabel("Linkers to sample:"))
        self.num_spin = NoScrollSpinBox()
        self.num_spin.setRange(10, 5000)
        self.num_spin.setValue(200)
        self.num_spin.setToolTip("How many linkers LinkInvent is asked to sample. You get fewer "
                                 "back: duplicates and invalid molecules are removed.")
        opts.addWidget(self.num_spin)
        opts.addStretch()
        col.addLayout(opts)

        seed_row = QHBoxLayout()
        self.seed_random = QCheckBox("Auto-generate seed each run")
        self.seed_random.setChecked(True)
        self.seed_random.setToolTip(
            "LinkInvent samples with a random number generator. With the same seed, the same "
            "warheads and the same prior give exactly the same linkers every time. Leave this "
            "on to get a different sample on each Generate; untick it to reproduce a run.")
        seed_row.addWidget(self.seed_random)
        seed_row.addWidget(QLabel("Seed:"))
        self.seed_spin = NoScrollSpinBox()
        self.seed_spin.setRange(0, 2147483646)
        self.seed_spin.setValue(42)
        self.seed_spin.setEnabled(False)
        self.seed_spin.setToolTip("Used when 'Auto-generate seed' is off. After an automatic "
                                  "run this shows the seed that was used, so you can reproduce it.")
        self.seed_random.toggled.connect(lambda on: self.seed_spin.setEnabled(not on))
        seed_row.addWidget(self.seed_spin)
        new_seed = QPushButton("New seed")
        new_seed.setToolTip("Put a fresh random number in the Seed box and switch to using it "
                            "as a fixed seed (so you can rerun exactly the same sampling)")
        new_seed.clicked.connect(self._new_seed)
        seed_row.addWidget(new_seed)
        seed_row.addStretch()
        col.addLayout(seed_row)

        # --- 3D pocket fit (its own group so it is easy to see what it does) ---
        fit_box = QFrame()
        fit_box.setFrameShape(QFrame.Shape.StyledPanel)
        fbox = QVBoxLayout(fit_box)
        self.fit_check = QCheckBox("Score 3D pocket fit")
        self.fit_check.setChecked(True)
        self.fit_check.setToolTip(
            "Build 3D conformers of each complete PROTAC around the two warheads' poses, then "
            "count linker–protein clashes (< 3 Å) and estimate strain. Flags linkers that are "
            "too short, too rigid or crash into the protein, and ranks results by fit.")
        self.fit_check.toggled.connect(lambda _=None: self._update_fit_state())
        fbox.addWidget(self.fit_check)
        fit_row = QHBoxLayout()
        fit_row.addWidget(QLabel("Fit the best"))
        self.fit_spin = NoScrollSpinBox()
        self.fit_spin.setRange(1, 1000)
        self.fit_spin.setValue(50)
        self.fit_spin.setToolTip("Fitting is slow, so only this many linkers (best model "
                                 "likelihood first) get a 3D fit. The rest are still listed.")
        fit_row.addWidget(self.fit_spin)
        fit_row.addWidget(QLabel("linkers (slower for larger numbers)"))
        fit_row.addStretch()
        fbox.addLayout(fit_row)

        # How the conformers are produced. The names mirror Schrodinger's degrader
        # sampling menu, because that is the vocabulary most users arrive with.
        samp_row = QHBoxLayout()
        samp_row.addWidget(QLabel("Sampling protocol:"))
        self.sampling_combo = NoScrollComboBox()
        self.sampling_combo.addItem("ETKDG (distance geometry, fast)", "etkdg")
        self.sampling_combo.addItem("CCD (both ligands fixed, sample the linker)", "ccd")
        self.sampling_combo.addItem("MCMM (torsion Monte Carlo, slow)", "mcmm")
        self.sampling_combo.addItem("Presampled (your own conformers)", "presampled")
        self.sampling_combo.setToolTip(
            "ETKDG builds each conformer from scratch with both warheads pinned. It is "
            "fast and is the right default, but on very large or macrocyclic conjugates "
            "it can fail to build anything at all.\n\n"
            "CCD holds BOTH ligands exactly at their input poses and samples only the "
            "linker: randomise its torsions, then close it onto the second warhead by "
            "cyclic coordinate descent. Use this when both poses are experimental facts "
            "and the linker is the only unknown.\n\n"
            "MCMM starts from any conformer — including an unconstrained one — and walks "
            "the linker's torsions towards a geometry that reaches both poses. Much "
            "slower, and it does not aim at closure directly.\n\n"
            "Presampled scores conformers you generated elsewhere (MacroModel, OMEGA, "
            "CREST, MD). Molecules are matched by canonical SMILES, and the geometry is "
            "used as given rather than re-minimised.")
        self.sampling_combo.currentIndexChanged.connect(
            lambda _=None: self._update_sampling_state())
        samp_row.addWidget(self.sampling_combo, 1)
        self.mc_steps_label = QLabel("MC steps:")
        samp_row.addWidget(self.mc_steps_label)
        self.mc_steps = NoScrollSpinBox()
        self.mc_steps.setRange(10, 10000)
        self.mc_steps.setValue(200)
        self.mc_steps.setToolTip("Monte Carlo steps per molecule. More steps search harder; "
                                 "cost is linear in this number.")
        samp_row.addWidget(self.mc_steps)
        self.ccd_probe_label = QLabel("Give up after:")
        samp_row.addWidget(self.ccd_probe_label)
        self.ccd_probe = NoScrollSpinBox()
        self.ccd_probe.setRange(1, 100000)
        self.ccd_probe.setValue(10)
        self.ccd_probe.setToolTip(
            "Abandon a molecule after this many closure attempts if none has succeeded "
            "and the best is still far outside tolerance. A linker that cannot span the "
            "gap misses by a wide margin every time, so the rest of its budget is wasted "
            "on it.\n\n"
            "Set this to the conformer count or higher to switch the early stop off and "
            "always spend the full budget.")
        samp_row.addWidget(self.ccd_probe)
        fbox.addLayout(samp_row)

        conf_row = QHBoxLayout()
        conf_row.addWidget(QLabel("Conformer SDF:"))
        self.conformer_edit = QLineEdit()
        self.conformer_edit.setPlaceholderText("3D conformers of the molecules to fit")
        conf_row.addWidget(self.conformer_edit, 1)
        self.conformer_browse = QPushButton("Browse...")
        self.conformer_browse.clicked.connect(self._pick_conformers)
        conf_row.addWidget(self.conformer_browse)
        self.conformer_row = conf_row
        fbox.addLayout(conf_row)

        self.pin_check = QCheckBox("Keep both warhead poses exactly fixed")
        self.pin_check.setChecked(True)
        self.pin_check.setToolTip(
            "On: each warhead is placed on its input coordinates exactly and only the "
            "linker moves. Right when the two poses are experimental facts — an allosteric "
            "and an orthosteric ligand each solved in its own site.\n\n"
            "Off: the whole molecule is rigidly fitted to both poses at once. That is a "
            "least-squares compromise, so both warheads shift slightly away from the poses "
            "you gave.")
        fbox.addWidget(self.pin_check)

        self.fit_state = QLabel("")
        self.fit_state.setWordWrap(True)
        self.fit_state.setObjectName("Muted")
        fbox.addWidget(self.fit_state)
        col.addWidget(fit_box)

        # The button is created here but added to the layout AFTER the host and SLURM
        # options below: you configure the job, then press it.
        self.generate = QPushButton("Generate Linkers")
        self.generate.clicked.connect(self._generate)
        self.generate.setEnabled(False)

        # Steering is hours of GPU work and a big 3D fit is hours of CPU — neither belongs
        # on a login node, so the same settings can be sent to the scheduler instead.
        run_row = QHBoxLayout()
        run_row.addWidget(QLabel("Host:"))
        self.run_where = NoScrollComboBox()
        self.run_where.addItems(["localhost", "HPC (SLURM)"])
        self.run_where.setToolTip(
            "localhost: run now, in this application.\n"
            "HPC: write the inputs and an sbatch script that runs the identical workflow "
            "on a compute node, then submit it.")
        self.run_where.setMinimumWidth(130)
        self.run_where.currentIndexChanged.connect(lambda _=None: self._update_run_where())
        run_row.addWidget(self.run_where)
        run_row.addStretch()
        col.addLayout(run_row)

        # --- localhost options ---
        self.local_box = QWidget()
        lo = QHBoxLayout(self.local_box)
        lo.setContentsMargins(0, 0, 0, 0)
        lo.addWidget(QLabel("Device:"))
        self.device = NoScrollComboBox()
        self.device.addItems(["cpu", "cuda:0", "mps"])
        self.device.setToolTip("Where LinkInvent runs. Sampling is fine on CPU; steering is "
                               "much faster on a GPU.")
        lo.addWidget(self.device)
        lo.addWidget(QLabel("Parallel processes for the 3D fit:"))
        self.fit_threads = NoScrollSpinBox()
        self.fit_threads.setRange(0, 256)
        self.fit_threads.setValue(0)
        self.fit_threads.setToolTip(
            "Each molecule's 3D fit is independent, so they run across processes. "
            "0 = one per core on this machine; 1 = serial. RDKit has no GPU path for "
            "conformer embedding or MMFF, so cores are the only lever here.")
        lo.addWidget(self.fit_threads)
        lo.addStretch()
        col.addWidget(self.local_box)

        # --- HPC options ---
        self.hpc_box = QFrame()
        self.hpc_box.setFrameShape(QFrame.Shape.StyledPanel)
        hv = QVBoxLayout(self.hpc_box)
        top_row = QHBoxLayout()
        top_row.addWidget(QLabel("Preset:"))
        self.hpc_preset = NoScrollComboBox()
        try:
            from hpc import presets as _presets

            self.hpc_preset.addItems(_presets.names("linker"))
            default = _presets.default_name("linker")
            if default:
                self.hpc_preset.setCurrentText(default)
            self._gpu_type_values = list(_presets.gpu_types("linker"))
        except Exception:
            self.hpc_preset.addItem("linker-gpu")
            self._gpu_type_values = ["", "a100", "v100"]
        self.hpc_preset.setToolTip(
            "linker-gpu for steering; linker-cpu when sampling from a prior or a saved "
            ".chkpt; linker-fit-heavy for a large 3D fit. Choosing one refills the fields "
            "below — edit them afterwards to override it for this run only. Site defaults "
            "live in env/hpc.yaml under `linker:`.")
        self.hpc_preset.setMinimumWidth(170)
        self.hpc_preset.currentIndexChanged.connect(lambda _=None: self._apply_hpc_preset())
        top_row.addWidget(self.hpc_preset)
        self.hpc_script_only = QCheckBox("Write script only")
        self.hpc_script_only.setToolTip("Render the sbatch script but do not submit it — for "
                                        "when this machine is not a login node.")
        top_row.addWidget(self.hpc_script_only)
        top_row.addStretch()
        hv.addLayout(top_row)

        res_row = QHBoxLayout()
        res_row.addWidget(QLabel("Partition:"))
        self.hpc_partition = QLineEdit()
        self.hpc_partition.setMaximumWidth(90)
        res_row.addWidget(self.hpc_partition)
        res_row.addWidget(QLabel("CPUs:"))
        self.hpc_cpus = NoScrollSpinBox()
        self.hpc_cpus.setRange(1, 256)
        res_row.addWidget(self.hpc_cpus)
        res_row.addWidget(QLabel("Mem:"))
        self.hpc_mem = QLineEdit()
        self.hpc_mem.setMaximumWidth(80)
        self.hpc_mem.setToolTip("e.g. 48G")
        res_row.addWidget(self.hpc_mem)
        res_row.addWidget(QLabel("Walltime:"))
        self.hpc_time = QLineEdit()
        self.hpc_time.setMaximumWidth(110)
        self.hpc_time.setToolTip("e.g. 12:00:00 or 2-00:00:00. Must cover steering AND "
                                 "sampling AND the 3D fit.")
        res_row.addWidget(self.hpc_time)
        res_row.addWidget(QLabel("GPUs:"))
        self.hpc_gpus = NoScrollSpinBox()
        self.hpc_gpus.setRange(0, 8)
        res_row.addWidget(self.hpc_gpus)
        res_row.addWidget(QLabel("type:"))
        self.hpc_gpu_type = NoScrollComboBox()
        self.hpc_gpu_type.addItems([g or "any" for g in self._gpu_type_values])
        self.hpc_gpu_type.setToolTip("GPU model for --gres. 'any' lets the scheduler choose.")
        res_row.addWidget(self.hpc_gpu_type)
        res_row.addStretch()
        hv.addLayout(res_row)

        env_row = QHBoxLayout()
        env_row.addWidget(QLabel("Conda env:"))
        self.hpc_conda = QLineEdit()
        self.hpc_conda.setMaximumWidth(150)
        self.hpc_conda.setToolTip("Environment the job activates. It must have chemflow "
                                  "installed; the reinvent executable is resolved separately.")
        env_row.addWidget(self.hpc_conda)
        env_row.addWidget(QLabel("Account:"))
        self.hpc_account = QLineEdit()
        self.hpc_account.setMaximumWidth(120)
        self.hpc_account.setToolTip("--account, if your site bills one. Leave empty otherwise.")
        env_row.addWidget(self.hpc_account)
        reset_hpc = QPushButton("Reset to preset")
        reset_hpc.clicked.connect(self._apply_hpc_preset)
        env_row.addWidget(reset_hpc)
        env_row.addStretch()
        hv.addLayout(env_row)
        col.addWidget(self.hpc_box)
        col.addWidget(self.generate)          # last: everything above configures this run
        self._apply_hpc_preset()
        self._update_run_where()
        self._update_mode_visibility()
        self._update_job_hint()

        hint = QLabel("Progress streams to the Activity console below.")
        hint.setObjectName("Muted")
        col.addWidget(hint)

        col.addWidget(QLabel("Generated linkers:"))
        self.table = QTableWidget(0, 0)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.itemSelectionChanged.connect(self._row_selected)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.setMinimumHeight(150)
        col.addWidget(self.table, 1)

        self.export_btn = QPushButton("Export (CSV / SMILES / poses)…")
        self.export_btn.clicked.connect(self._export)
        self.export_btn.setEnabled(False)
        col.addWidget(self.export_btn)
        self._mode_changed()                 # sets the mode defaults, then the fit/length labels
        return panel

    # -- entry bookkeeping -------------------------------------------------
    def _new_id(self) -> int:
        eid = self._next_id
        self._next_id += 1
        return eid

    def _find(self, eid: int) -> _Entry | None:
        for e in self._entries:
            if e.id == eid:
                return e
        return None

    def _add_entry(self, entry: _Entry) -> None:
        self._entries.append(entry)
        self._refresh_table()
        self._refresh_scene(start=True)
        self._update_ready()

    def _add_ligand(self, title: str, mol, *, has_3d: bool) -> None:
        self._add_entry(_Entry(self._new_id(), title, "ligand", mol=mol, has_3d=has_3d))

    # -- loading -----------------------------------------------------------
    def _load_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Load structures", self.working_directory,
            "Structures (*.sdf *.sd *.mol *.mol2 *.pdb *.ent *.cif *.mmcif *.smi *.smiles)")
        for path in paths:
            self._load_one(path)

    def _load_one(self, path: str) -> None:
        from chemflow.generative.reinvent.linker.heads import load_molecule, mol_from_smiles

        p = Path(path)
        suffix = p.suffix.lower()
        try:
            if suffix in (".smi", ".smiles"):
                added = 0
                for i, line in enumerate(p.read_text(errors="replace").splitlines()):
                    parts = line.split()
                    if not parts:
                        continue
                    name = parts[1] if len(parts) > 1 else f"{p.stem}:{i + 1}"
                    self._add_ligand(name, mol_from_smiles(parts[0]), has_3d=False)
                    added += 1
                if not added:
                    QMessageBox.warning(self, "Empty file", f"No SMILES found in {p.name}")
            elif suffix in (".pdb", ".ent", ".cif", ".mmcif"):
                path_for_fit = str(p)
                if suffix in (".cif", ".mmcif"):
                    # mmCIF -> PDB once; the converted file also feeds the 3D pocket fit.
                    from chemflow.generative.reinvent.linker.cif_io import cif_to_pdb_file

                    converted = cif_to_pdb_file(p, self._scene_dir / "converted")
                    path_for_fit, p_read = str(converted), converted
                else:
                    p_read = p
                text = p_read.read_text(errors="replace")
                if self._pdb_is_protein(text):
                    self._add_entry(_Entry(self._new_id(), p.name, "protein",
                                           pdb_text=text, path=path_for_fit))
                else:
                    mol = load_molecule(path_for_fit)
                    self._add_ligand(p.name, mol, has_3d=bool(mol.GetNumConformers()))
            else:
                mol = load_molecule(path)
                self._add_ligand(p.name, mol, has_3d=bool(mol.GetNumConformers()))
        except Exception as exc:
            QMessageBox.warning(self, "Cannot load", f"{p.name}:\n{exc}")

    def _add_smiles_from_box(self) -> None:
        from chemflow.generative.reinvent.linker.heads import mol_from_smiles

        smi = self.smiles_edit.text().strip()
        if not smi:
            return
        try:
            mol = mol_from_smiles(smi)
        except Exception as exc:
            QMessageBox.warning(self, "Invalid SMILES", str(exc))
            return
        title = smi if len(smi) <= 28 else smi[:25] + "…"
        self._add_ligand(title, mol, has_3d=False)
        self.smiles_edit.clear()

    def _load_example(self) -> None:
        from chemflow.generative.reinvent.linker.example_data import ensure_example
        from chemflow.generative.reinvent.linker.heads import load_molecule

        dest = self._scene_dir / "example"
        try:
            warheads = ensure_example(dest)
        except Exception as exc:
            QMessageBox.warning(self, "Cannot load example", f"{exc}")
            return
        for i, info in enumerate(warheads[:2]):
            mol = load_molecule(info["path"])
            entry = _Entry(self._new_id(), info["name"], "ligand",
                           mol=mol, has_3d=bool(mol.GetNumConformers()))
            entry.atom = int(info["attach_index"])
            entry.role = "A" if i == 0 else "B"
            self._entries.append(entry)
        self._refresh_table()
        self._refresh_scene(start=True, frame=True)
        self._update_ready()
        names = " + ".join(w["name"] for w in warheads[:2])
        self.status.setText(f"Example loaded: {names}. Attachment atoms pre-picked — set the "
                            "prior path, then Generate Linkers.")

    @staticmethod
    def _pdb_is_protein(text: str) -> bool:
        for line in text.splitlines():
            if line.startswith(("SEQRES", "HELIX", "SHEET")):
                return True
            if line.startswith("ATOM") and line[17:20].strip() in _AMINO_ACIDS:
                return True
        return False

    def _browse_prior(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select linkinvent.prior or a steered .chkpt", self.working_directory,
            "Priors and checkpoints (*.prior *.chkpt);;All files (*)")
        if path:
            self.prior_edit.setText(path)

    def _browse_library(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select linker library", self.working_directory,
            "Linker libraries (*.smi *.smiles *.csv *.txt *.sdf *.sd);;All files (*)")
        if path:
            self.library_edit.setText(path)

    def _install_reinvent_env(self) -> None:
        if self._console is not None:
            self._console.run(["reinvent-env", "install"])
            self.status.setText("Installing the REINVENT4 env in the Activity console… when it "
                                "finishes, reopen this page so the executable is auto-detected.")

    def _update_source(self) -> None:
        library_mode = self.source_combo.currentIndex() == 1
        self.generative_box.setVisible(not library_mode)
        self.library_box.setVisible(library_mode)
        self.generate.setText("Search Library" if library_mode else "Generate Linkers")
        if hasattr(self, "run_where"):
            self._update_run_where()        # keeps the "Submit to HPC" label if HPC is chosen
        self._update_mode_visibility()      # RL steering is LinkInvent-only
        self._update_ready()

    # -- entry table -------------------------------------------------------
    def _refresh_table(self) -> None:
        self._refreshing = True
        self.entry_table.setRowCount(len(self._entries))
        for r, e in enumerate(self._entries):
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
                         | Qt.ItemFlag.ItemIsSelectable)
            chk.setCheckState(Qt.CheckState.Checked if e.included else Qt.CheckState.Unchecked)
            chk.setData(Qt.ItemDataRole.UserRole, e.id)
            self.entry_table.setItem(r, 0, chk)
            self.entry_table.setItem(r, 1, QTableWidgetItem(e.title))
            if e.kind == "protein":
                kind = "protein"
            else:
                kind = "ligand (3D)" if e.has_3d else "ligand"
            self.entry_table.setItem(r, 2, QTableWidgetItem(kind))

            if e.kind == "protein":
                role_item = QTableWidgetItem("Protein (bg)")
                role_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.entry_table.setItem(r, 3, role_item)
                self.entry_table.removeCellWidget(r, 3)
            else:
                combo = NoScrollComboBox()
                combo.addItems([_ROLE_NONE, _ROLE_A, _ROLE_B])
                combo.setCurrentText(
                    _ROLE_A if e.role == "A" else _ROLE_B if e.role == "B" else _ROLE_NONE)
                combo.currentTextChanged.connect(
                    lambda text, eid=e.id: self._set_role(eid, text))
                self.entry_table.setItem(r, 3, QTableWidgetItem())
                self.entry_table.setCellWidget(r, 3, combo)

            atom = "—" if (e.kind == "protein" or e.atom is None) else str(e.atom)
            self.entry_table.setItem(r, 4, QTableWidgetItem(atom))
        self._refreshing = False

    def _set_role(self, eid: int, text: str) -> None:
        if self._refreshing:
            return
        entry = self._find(eid)
        if entry is None or entry.kind != "ligand":
            return
        role = "A" if text == _ROLE_A else "B" if text == _ROLE_B else None
        if role in ("A", "B"):
            # A role is exclusive: clear it from any other ligand.
            for other in self._entries:
                if other is not entry and other.role == role:
                    other.role = None
        entry.role = role
        self._refresh_table()
        self._refresh_scene()
        self._update_ready()

    def _entry_item_changed(self, item: QTableWidgetItem) -> None:
        if self._refreshing or item.column() != 0:
            return
        eid = item.data(Qt.ItemDataRole.UserRole)
        entry = self._find(int(eid)) if eid is not None else None
        if entry is None:
            return
        entry.included = item.checkState() == Qt.CheckState.Checked
        self._refresh_scene()
        self._update_ready()

    def _selected_ids(self) -> list[int]:
        ids = []
        for idx in self.entry_table.selectionModel().selectedRows():
            cell = self.entry_table.item(idx.row(), 0)
            if cell is not None:
                data = cell.data(Qt.ItemDataRole.UserRole)
                if data is not None:
                    ids.append(int(data))
        return ids

    def _delete_selected(self) -> None:
        ids = set(self._selected_ids())
        if not ids:
            self.status.setText("Select one or more rows first, then Delete Selected.")
            return
        self._entries = [e for e in self._entries if e.id not in ids]
        self._refresh_table()
        self._refresh_scene()          # also deletes the objects from PyMOL
        self._update_ready()
        self.status.setText(f"Deleted {len(ids)} entr{'y' if len(ids) == 1 else 'ies'}.")

    def _delete_all(self) -> None:
        """Empty the workspace and remove every ChemFlow object (and the pose) from PyMOL."""
        if not self._entries and not self._scene_loaded:
            self.status.setText("The workspace is already empty.")
            return
        if QMessageBox.question(
                self, "Delete all",
                f"Remove all {len(self._entries)} workspace entries (and the generated pose) "
                "from this page and from PyMOL?\n\nGenerated linkers in the results table are kept."
        ) != QMessageBox.StandardButton.Yes:
            return
        from chemflow.viz import pymol_linker

        self._entries = []
        self._scene_loaded.clear()
        server = self._session(start=False)
        if server is not None:
            try:
                pymol_linker.delete_all(server)
            except Exception as exc:
                self.status.setText(f"Workspace cleared, but PyMOL did not respond: {exc}")
        self._refresh_table()
        self._update_ready()
        self.status.setText("Workspace cleared.")

    def _remove_pose(self) -> None:
        """Remove the generated PROTAC pose (``cfl_pose``) from PyMOL."""
        from chemflow.viz import pymol_linker

        server = self._session(start=False)
        if server is None:
            self.status.setText("PyMOL is not running — nothing to remove.")
            return
        pymol_linker.delete_objects(server, [pymol_linker.POSE_NAME])
        self.table.clearSelection()
        self.status.setText("Removed the generated pose from PyMOL.")

    def _entry_context_menu(self, pos) -> None:
        from PySide6.QtWidgets import QMenu

        row = self.entry_table.rowAt(pos.y())
        if row >= 0 and not self.entry_table.selectionModel().isRowSelected(row):
            self.entry_table.selectRow(row)
        menu = QMenu(self)
        delete = menu.addAction("Delete selected")
        clear = menu.addAction("Clear picked atom")
        menu.addSeparator()
        delete_all = menu.addAction("Delete all…")
        chosen = menu.exec(self.entry_table.viewport().mapToGlobal(pos))
        if chosen is delete:
            self._delete_selected()
        elif chosen is clear:
            self._clear_atom_selected()
        elif chosen is delete_all:
            self._delete_all()

    def _clear_atom_selected(self) -> None:
        ids = set(self._selected_ids())
        changed = False
        for e in self._entries:
            if e.id in ids and e.kind == "ligand" and e.atom is not None:
                e.atom = None
                changed = True
        if changed:
            self._refresh_table()
            self._refresh_scene()
            self._update_ready()

    # -- scene -------------------------------------------------------------
    def _display_molblock(self, entry: _Entry) -> str:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = entry.mol
        if mol.GetNumConformers():
            return Chem.MolToMolBlock(mol)
        work = Chem.Mol(mol)
        try:
            AllChem.Compute2DCoords(work)
        except Exception:
            pass
        return Chem.MolToMolBlock(work)

    def _included_proteins(self) -> list[str]:
        return [e.pdb_text for e in self._entries
                if e.kind == "protein" and e.included and e.pdb_text]

    # -- PyMOL ------------------------------------------------------------
    def _refresh_pymol_status(self) -> None:
        try:
            from chemflow.viz import pymol_link

            _live, message = pymol_link.session_status()
        except Exception as exc:          # never break the page over a status line
            message = f"PyMOL status unavailable: {exc}"
        self.pymol_status.setText(message)

    def _session(self, *, start: bool):
        """Proxy to the PyMOL session, or None (with the reason in the status line).

        ``start=False`` only attaches to an already-running session, which is what the
        background pick-watcher and the silent scene refreshes use: they must never pop a
        PyMOL window up on their own. ``start=True`` launches PyMOL if needed.
        """
        from chemflow.viz import pymol_link, pymol_linker

        try:
            if start:
                server = pymol_link.ensure_session()
            elif pymol_link.is_running():
                server = pymol_link.connect()
            else:
                self._pymol_ready = False
                return None
            if not self._pymol_ready:
                pymol_linker.prepare_session(server)
                self._pymol_ready = True
                self._scene_loaded.clear()   # a fresh session has none of our objects
            return server
        except Exception as exc:
            self._pymol_ready = False
            self.pymol_status.setText(f"PyMOL: {exc}")
            return None

    def _open_pymol(self) -> None:
        self.pymol_status.setText("Starting PyMOL… (can take a few seconds)")
        self.pymol_status.repaint()
        server = self._session(start=True)
        if server is None:
            QMessageBox.warning(self, "PyMOL", self.pymol_status.text())
            return
        self._scene_loaded.clear()          # resend everything: objects may have been deleted
        self._refresh_scene(start=True, frame=True)
        self._refresh_pymol_status()

    def _reset_view(self) -> None:
        from chemflow.viz import pymol_linker

        server = self._session(start=True)
        if server is not None:
            pymol_linker.frame(server, [pymol_linker.ligand_name(e.id) for e in self._entries
                                        if e.kind == "ligand" and e.included]
                               + [pymol_linker.protein_name(e.id) for e in self._entries
                                  if e.kind == "protein" and e.included])

    def _display_molblock(self, entry: _Entry) -> str:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = entry.mol
        if mol.GetNumConformers():
            return Chem.MolToMolBlock(mol)
        work = Chem.Mol(mol)
        try:
            AllChem.Compute2DCoords(work)
        except Exception:
            pass
        return Chem.MolToMolBlock(work)

    def _refresh_scene(self, *, start: bool = False, frame: bool = False) -> None:
        """Sync PyMOL with the workspace: load what is included, drop what is not.

        New structures start PyMOL on first load (``start=True`` from the load buttons), so
        a user who just loaded a file sees it; silent refreshes after role/atom edits only
        touch a session that is already running.
        """
        from chemflow.viz import pymol_linker

        if not start and not self._entries and not self._scene_loaded:
            return
        want_pymol = start or any(e.included for e in self._entries)
        server = self._session(start=start and want_pymol)
        if server is None:
            return
        wanted = {e.id: e for e in self._entries if e.included}
        # Objects the user deleted inside PyMOL count as not loaded, so they are resent.
        present = pymol_linker.object_names(server)
        self._scene_loaded = {
            eid for eid in self._scene_loaded
            if pymol_linker.ligand_name(eid) in present or pymol_linker.protein_name(eid) in present}
        # Drop objects that were removed or hidden.
        stale = [eid for eid in self._scene_loaded if eid not in wanted]
        for eid in stale:
            pymol_linker.delete_objects(server, [pymol_linker.ligand_name(eid),
                                                 pymol_linker.protein_name(eid)])
            self._scene_loaded.discard(eid)
        added = False
        for eid, entry in wanted.items():
            if eid in self._scene_loaded:
                continue
            try:
                if entry.kind == "protein":
                    pymol_linker.load_protein(server, eid, entry.pdb_text, self._scene_dir)
                else:
                    pymol_linker.load_ligand(server, eid, self._display_molblock(entry),
                                             self._scene_dir)
            except Exception as exc:
                self.status.setText(f"Could not send {entry.title} to PyMOL: {exc}")
                continue
            self._scene_loaded.add(eid)
            added = True
        # Role colours and the picked-atom spheres are cheap; always re-apply.
        for eid, entry in wanted.items():
            if entry.kind == "ligand" and eid in self._scene_loaded:
                pymol_linker.style_ligand(server, eid, entry.role, entry.atom)
        if added or frame:
            pymol_linker.frame(server, [
                (pymol_linker.ligand_name(e.id) if e.kind == "ligand"
                 else pymol_linker.protein_name(e.id))
                for e in wanted.values() if e.id in self._scene_loaded])

    # -- picking -----------------------------------------------------------
    def _poll_picks(self, force: bool = False) -> None:
        """Read PyMOL's click selection and turn it into attachment atoms."""
        if not force and (not self.auto_pick.isChecked() or not self.isVisible()):
            return
        if not self._scene_loaded and not force:
            return
        from chemflow.viz import pymol_linker

        server = self._session(start=False)
        if server is None:
            if force:
                self.status.setText("PyMOL is not running — press “Open / connect PyMOL”.")
            return
        try:
            picks = pymol_linker.read_picks(server)
        except Exception as exc:
            # Most likely PyMOL was restarted and lost the helper: register it again on the
            # next poll, and say so instead of silently ignoring every click.
            self._pymol_ready = False
            if str(exc) != self._last_pick_problem or force:
                self._last_pick_problem = str(exc)
                self.status.setText(f"Atom picking: {exc}. Re-connecting to PyMOL…")
            return
        self._last_pick_problem = ""
        if not picks:
            if force:
                self.status.setText("Nothing selected in PyMOL — left-click an atom first.")
            return
        current = {e.id: e.atom for e in self._entries if e.kind == "ligand" and e.atom is not None}
        atoms, problems = pymol_linker.resolve_picks(picks, current)
        # Consume the selection either way so the next click starts clean and the pink
        # selection squares do not linger.
        pymol_linker.clear_selection(server)
        for eid, atom in atoms.items():
            self._on_atom_clicked(eid, atom)
            entry = self._find(eid)
            if entry is not None:
                self._log(f"Picked attachment atom {atom} on {entry.title} "
                          f"({entry.mol.GetAtomWithIdx(atom).GetSymbol()})")
        if problems:
            self.status.setText(problems[0])
        elif atoms:
            self.status.setText("Picked " + ", ".join(
                f"{self._find(eid).title} atom {atom}" for eid, atom in atoms.items()
                if self._find(eid) is not None))

    def _on_atom_clicked(self, entry_id: int, index: int) -> None:
        entry = self._find(entry_id)
        if entry is None or entry.kind != "ligand":
            return
        if index < 0 or index >= entry.mol.GetNumAtoms():
            self.status.setText(f"{entry.title}: atom {index} is not part of the molecule.")
            return
        entry.atom = index
        # If this ligand has no role yet, give it the first free warhead slot.
        if entry.role is None:
            taken = {e.role for e in self._entries if e.kind == "ligand" and e is not entry}
            if "A" not in taken:
                entry.role = "A"
            elif "B" not in taken:
                entry.role = "B"
        self._refresh_table()
        self._refresh_scene()
        self._update_ready()

    def _role_entry(self, role: str) -> _Entry | None:
        for e in self._entries:
            if e.kind == "ligand" and e.role == role:
                return e
        return None

    def _new_seed(self) -> None:
        import secrets

        self.seed_spin.setValue(secrets.randbelow(2147483646) + 1)
        self.seed_random.setChecked(False)       # use the shown value as a fixed seed

    def _suggest(self, gap: float) -> tuple[int, int]:
        """Length window for ``gap`` from the editable folded/extended reach values."""
        folded, extended = self.reach_fold.value(), self.reach_ext.value()
        if folded > extended:
            folded = extended                      # keep the pair valid while the user edits
        return suggest_length_window(gap, folded, extended)

    def _steer_params(self) -> SteerParams:
        """Every steering number as currently shown on the page."""
        k = None if self.steer_auto_k.isChecked() else float(self.steer_k.value())
        return SteerParams(
            steps=self.steer_steps.value(), batch_size=self.steer_batch.value(),
            min_steps=self.steer_min_steps.value(), stop_score=float(self.steer_stop.value()),
            sigma=float(self.steer_sigma.value()), rate=float(self.steer_rate.value()),
            steepness=k, ring_steepness=k)

    def _reward_params(self) -> RewardParams:
        """The reward terms as currently shown on the page."""
        return RewardParams(
            geometry=self.rw_geom.isChecked(), geometry_weight=float(self.rw_geom_w.value()),
            pocket=self.rw_pocket.isChecked(), pocket_weight=float(self.rw_pocket_w.value()),
            druglike=self.rw_drug.isChecked(), qed_weight=float(self.rw_qed_w.value()),
            sa_weight=float(self.rw_sa_w.value()), sa_mid=float(self.rw_sa_mid.value()),
            length_guide=self.rw_length.isChecked(), length_weight=float(self.rw_length_w.value()),
            rigidity=self.rw_rigid.isChecked(), rotb_weight=float(self.rw_rotb_w.value()),
            rotb_mid=float(self.rw_rotb_mid.value()),
            pose=PoseRewardParams(
                n_confs=self.pose_confs.value(), sigma=float(self.pose_sigma.value()),
                clash_cutoff=float(self.pose_cutoff.value())))

    def _reset_steer_defaults(self) -> None:
        d = SteerParams()
        self.steer_steps.setValue(d.steps)
        self.steer_batch.setValue(d.batch_size)
        self.steer_min_steps.setValue(d.min_steps)
        self.steer_stop.setValue(d.stop_score)
        self.steer_sigma.setValue(d.sigma)
        self.steer_rate.setValue(d.rate)
        self.steer_auto_k.setChecked(True)
        self.reach_ext.setValue(REACH_EXTENDED)
        self.reach_fold.setValue(self._mode().reach_folded)
        self.status.setText("Steering and window parameters reset to the reference defaults.")

    def _mode(self):
        return MODES.get(self.mode_combo.currentData(), PROTAC)

    def _mode_changed(self) -> None:
        mode = self._mode()
        self.mode_hint.setText(mode.description)
        if hasattr(self, "reach_fold"):
            self.reach_fold.blockSignals(True)
            self.reach_fold.setValue(mode.reach_folded)     # the mode's own folded-reach default
            self.reach_fold.blockSignals(False)
        if not self._length_manual:
            # Only follow the mode's default while the user has not typed their own range;
            # changing the design type must never throw a hand-set range away.
            self.auto_len.blockSignals(True)
            self.auto_len.setChecked(mode.auto_length)
            self.auto_len.blockSignals(False)
        self._update_ready()

    def _pose_gap(self) -> float | None:
        """Distance (A) between the two picked attachment atoms, from the loaded poses."""
        a, b = self._role_entry("A"), self._role_entry("B")
        if a is None or b is None or a.atom is None or b.atom is None:
            return None
        if not (a.has_3d and b.has_3d):
            return None

        def position(entry):
            atom = entry.mol.GetAtomWithIdx(entry.atom)
            if atom.GetAtomicNum() == 1 and atom.GetNeighbors():
                atom = atom.GetNeighbors()[0]        # a picked H stands for its parent atom
            p = entry.mol.GetConformer().GetAtomPosition(atom.GetIdx())
            return (p.x, p.y, p.z)

        try:
            return attachment_gap(position(a), position(b))
        except Exception:
            return None

    def _length_window(self) -> tuple[int | None, int | None]:
        """(min, max) linker length in bonds to enforce, or (None, None) for no limit."""
        if self._length_source() == "gap":
            return self._suggest(self._pose_gap())
        return self.min_len_spin.value() or None, self.max_len_spin.value() or None

    def _length_source(self) -> str:
        """Which window is actually applied: ``"gap"`` (derived), ``"manual"`` or ``"none"``."""
        if self.auto_len.isChecked() and self._pose_gap() is not None:
            return "gap"
        if self.min_len_spin.value() or self.max_len_spin.value():
            return "manual"
        return "none"

    def _update_length_state(self) -> None:
        if not hasattr(self, "gap_label"):
            return
        mode = self._mode()
        gap = self._pose_gap()
        self.min_len_spin.setEnabled(True)           # always editable; editing = manual mode
        self.max_len_spin.setEnabled(True)
        source = self._length_source()
        recommended = self._suggest(gap) if gap is not None else None
        if source == "gap":
            for spin, value in ((self.min_len_spin, recommended[0]), (self.max_len_spin, recommended[1])):
                spin.blockSignals(True)
                spin.setValue(value)
                spin.blockSignals(False)
        text = describe_gap(gap, mode, reach_folded=self.reach_fold.value(),
                            reach_extended=self.reach_ext.value())
        lo, hi = self.min_len_spin.value() or None, self.max_len_spin.value() or None
        if source == "gap":
            text = (f"USING the gap-based window {recommended[0]}-{recommended[1]} bonds. "
                    "Type in the min/max boxes to set your own range instead.\n") + text
        elif source == "manual":
            text = (f"USING YOUR range: {lo if lo is not None else 'no min'} to "
                    f"{hi if hi is not None else 'no max'} bonds"
                    + (f" (the gap would suggest {recommended[0]}-{recommended[1]}; tick the box "
                       "above to use that instead).\n" if recommended else ".\n")) + text
        else:
            text = "No linker length limit is applied.\n" + text
        self.gap_label.setText(text)

    def _length_toggled(self, checked: bool) -> None:
        """The user ticked/unticked 'from pose gap' (not a programmatic change)."""
        self._length_manual = not checked
        self._update_length_state()

    def _length_edited(self, _value=None) -> None:
        """The user typed a length: stop auto-deriving it from the gap and use their range."""
        self._length_manual = True
        if self.auto_len.isChecked():
            self.auto_len.setChecked(False)          # toggled -> _length_toggled
        else:
            self._update_length_state()
        self.status.setText(
            f"Linker length set by hand: {self.min_len_spin.value() or 'no min'} to "
            f"{self.max_len_spin.value() or 'no max'} bonds (0 = no limit).")

    def _warn(self, message: str, title: str = "Cannot start") -> None:
        QMessageBox.warning(self, title, message)

    def _pick_conformers(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Conformers to score", "", "Structures (*.sdf *.sd *.mol);;All files (*)")
        if path:
            self.conformer_edit.setText(path)

    def _update_sampling_state(self) -> None:
        """Only show the inputs the chosen protocol actually uses."""
        if not hasattr(self, "sampling_combo"):
            return
        on = self.fit_check.isChecked()
        protocol = self.sampling_combo.currentData()
        self.sampling_combo.setEnabled(on)
        for widget, wanted in ((self.mc_steps, "mcmm"), (self.mc_steps_label, "mcmm"),
                               (self.ccd_probe, "ccd"), (self.ccd_probe_label, "ccd")):
            # The label has to follow its field, or the panel shows a caption
            # for a control that is not there.
            widget.setVisible(protocol == wanted)
            widget.setEnabled(on and protocol == wanted)
        presampled = protocol == "presampled"
        for widget in (self.conformer_edit, self.conformer_browse):
            widget.setVisible(presampled)
            widget.setEnabled(on and presampled)
        for i in range(self.conformer_row.count()):
            item = self.conformer_row.itemAt(i).widget()
            if item is not None:
                item.setVisible(presampled)

    def _update_fit_state(self) -> None:
        """Say plainly whether the 3D pocket fit can run, and what is missing if not."""
        if not hasattr(self, "fit_state"):
            return
        self.fit_spin.setEnabled(self.fit_check.isChecked())
        self._update_sampling_state()
        if not self.fit_check.isChecked():
            self.fit_state.setText("Off — linkers are ranked by model likelihood only, and the "
                                   "result poses are flat 2D.")
            return
        a, b = self._role_entry("A"), self._role_entry("B")
        if a is None or b is None:
            self.fit_state.setText("Waiting for both warheads (Ligand A and Ligand B).")
            return
        flat = [e.title for e in (a, b) if not e.has_3d]
        if flat:
            self.fit_state.setText(
                "Not available: " + ", ".join(flat) + " has no 3D coordinates (loaded from a "
                "SMILES or a 2D file). Load a posed SDF / PDB / CIF; the fit will be skipped "
                "and results ranked by model likelihood.")
            return
        proteins = [e.title for e in self._entries
                    if e.kind == "protein" and e.included and e.pdb_text]
        if proteins:
            self.fit_state.setText("Ready: both warheads have 3D poses; clashes are checked "
                                   f"against {', '.join(proteins)}.")
        else:
            self.fit_state.setText(
                "Ready, but no protein is loaded: pose match and strain are scored; clashes "
                "with the protein are not. Load a protein (PDB / CIF) to check those too.")

    def _update_ready(self) -> None:
        self._update_fit_state()
        self._update_length_state()
        a, b = self._role_entry("A"), self._role_entry("B")
        lines = []
        for label, e in (("Ligand A", a), ("Ligand B", b)):
            if e is None:
                lines.append(f"{label}: not assigned")
            elif e.atom is None:
                lines.append(f"{label}: {e.title} — click an atom in PyMOL")
            else:
                atom = e.mol.GetAtomWithIdx(e.atom)
                incl = "" if e.included else " (not shown — tick “In”)"
                lines.append(f"{label}: {e.title}, atom {e.atom} ({atom.GetSymbol()}){incl}")
        self.sel_label.setText("\n".join(lines))
        warheads_ready = (
            a is not None and b is not None
            and a.atom is not None and b.atom is not None
            and a.included and b.included
        )
        if self.source_combo.currentIndex() == 1:
            source_ready = bool(self.library_edit.text().strip())
        else:
            source_ready = bool(self.prior_edit.text().strip())
        self.generate.setEnabled(warheads_ready and source_ready)

    # -- HPC ---------------------------------------------------------------
    def _export_job_inputs(self, folder: Path) -> tuple[Path, Path, list[Path]]:
        """Write the two warheads and any protein so a batch job can read them.

        The page holds molecules in memory, so a submitted job needs them on disk. Writing
        from the in-memory mol (rather than copying the original file) guarantees the atom
        indices the user clicked still refer to the same atoms after the job reloads them.
        """
        from rdkit import Chem

        folder.mkdir(parents=True, exist_ok=True)
        heads = []
        for entry, name in ((self._role_entry("A"), "head1"), (self._role_entry("B"), "head2")):
            path = folder / f"{name}.sdf"
            writer = Chem.SDWriter(str(path))
            writer.write(entry.mol)
            writer.close()
            heads.append(path)
        proteins = []
        for i, entry in enumerate([e for e in self._entries
                                   if e.kind == "protein" and e.included and e.pdb_text], 1):
            path = folder / f"protein{i}.pdb"
            path.write_text(entry.pdb_text, encoding="utf-8")
            proteins.append(path)
        return heads[0], heads[1], proteins

    def _submit_hpc(self, min_len, max_len, min_rings, max_rings, fit_top,
                    library: str, prior: str) -> None:
        """Write an sbatch script for the current settings and (optionally) queue it."""
        import subprocess

        from chemflow.generative.reinvent.linker import hpc as linker_hpc

        head_a, head_b = self._role_entry("A"), self._role_entry("B")
        if not (head_a.has_3d and head_b.has_3d):
            QMessageBox.warning(
                self, "3D coordinates needed",
                "Submitting to HPC writes both warheads to SDF so the job can reload them, "
                "and a ligand built from a SMILES has no coordinates to write — the job "
                "would read it back with meaningless zero coordinates.\n\n"
                "Load both warheads from a posed file (SDF / PDB / CIF), or run on this "
                "machine instead.")
            return

        paths = self._job_paths().create()
        out_dir = paths.root
        try:
            head1_file, head2_file, proteins = self._export_job_inputs(paths.inputs)
        except Exception as exc:
            QMessageBox.warning(self, "Could not write the job inputs", str(exc))
            return

        steer = self._steer_params() if self._steering_on() else None
        argv = linker_hpc.build_linker_command(
            head1_file=head1_file, atom1=head_a.atom,
            head2_file=head2_file, atom2=head_b.atom,
            out_dir=out_dir, prior=prior, library=library or None,
            reinvent_command=self.reinvent_edit.text().strip() or "reinvent",
            protein_files=proteins, num=self.num_spin.value(), fit_top=fit_top,
            device=self.device.currentText(),
            seed=(None if self.seed_random.isChecked() else self.seed_spin.value()),
            min_length=min_len, max_length=max_len,
            min_rings=min_rings, max_rings=max_rings,
            want_in_window=(self.want_spin.value() if self.rounds_check.isChecked() else 0),
            max_rounds=self.rounds_spin.value(),
            steer=steer, pose_reward=self.reward_check.isChecked(),
            sampling=(self.sampling_combo.currentData() or "etkdg"),
            conformers=(self.conformer_edit.text().strip() or None),
            warheads=("fixed" if self.pin_check.isChecked() else "superimposed"),
            mc_steps=self.mc_steps.value(), ccd_probe=self.ccd_probe.value(),
            fit_threads=self.hpc_cpus.value())

        try:
            res = linker_hpc.resolve(self.hpc_preset.currentText() or None,
                                     self._hpc_overrides())
        except KeyError as exc:
            QMessageBox.warning(self, "Unknown preset", str(exc))
            return
        notes = linker_hpc.warnings(res, steering=steer is not None, fit_top=fit_top,
                                    rounds=self.rounds_spin.value(),
                                    num_smiles=self.num_spin.value())
        job_name = paths.job_name
        script = linker_hpc.write_submit_script(argv, res, job_name=job_name,
                                                workdir=out_dir, path=paths.script,
                                                notes=notes)

        self._log(f"\n=== Submit to HPC — preset {self.hpc_preset.currentText()} ===")
        self._log(f"allocation: {res.partition or 'default'} · {res.cpus_per_task} cpu · "
                  f"{res.gpus or 0} gpu{f' ({res.gpu_type})' if res.gpu_type else ''} · "
                  f"{res.mem or 'default'} · {res.time or 'default'}")
        self._log(f"inputs written to {out_dir / 'hpc_inputs'}")
        for note in notes:
            self._log(f"NOTE: {note}")
        self._log(f"script: {script}")
        if self.hpc_script_only.isChecked():
            self.status.setText(f"Wrote {script.name} — submit it yourself with: sbatch {script.name}")
            self._log(f"Not submitted (script only). Queue it with: sbatch {script.name}")
            return
        try:
            done = subprocess.run(["sbatch", script.name], cwd=str(script.parent),
                                  capture_output=True, text=True)
        except FileNotFoundError:
            self.status.setText("sbatch not found — copy the script to the cluster and submit it.")
            self._log("sbatch not found on this machine. The script is ready; copy it to a "
                      "login node and run: sbatch " + script.name)
            return
        for line in (done.stdout + done.stderr).splitlines():
            self._log(line)
        if done.returncode == 0:
            self.status.setText(f"Submitted {script.name}. Watch {out_dir}/{job_name}_<jobid>.out")
        else:
            self.status.setText(f"sbatch failed (exit {done.returncode}) — see the console.")

    def _job_paths(self):
        """Where this job's files go: <working folder>/<job name>/."""
        from chemflow.generative.reinvent.linker.layout import job_paths

        return job_paths(self.working_directory, self.job_name_edit.text())

    def _update_job_hint(self) -> None:
        if not hasattr(self, "job_path_label"):
            return
        paths = self._job_paths()
        self.job_path_label.setText(f"→ {paths.root}")

    def _steering_on(self) -> bool:
        """True when the run should train the model first.

        Library search never steers — there is no model to train — so the mode selector is
        ignored in that case rather than silently promising something that cannot happen.
        """
        if self.source_combo.currentIndex() == 1:
            return False
        return self.gen_mode.currentIndex() == 1

    def _update_mode_visibility(self) -> None:
        """Show the steering panel only when it can do something."""
        if not hasattr(self, "steer_group"):
            return
        library_mode = self.source_combo.currentIndex() == 1
        steering = self._steering_on()
        self.steer_group.setVisible(steering)
        self.gen_mode.setEnabled(not library_mode)
        if library_mode:
            self.mode_hint_label.setText(
                "Library search takes real linkers from a file, so there is no model to train.")
        elif steering:
            self.mode_hint_label.setText(
                "Trains the model toward your window first, then samples from it.")
        else:
            self.mode_hint_label.setText(
                "Samples the model as it is and keeps what fits the window.")

    def _apply_hpc_preset(self) -> None:
        """Refill the resource fields from the selected preset (also the Reset button)."""
        if not hasattr(self, "hpc_cpus"):
            return
        try:
            from chemflow.generative.reinvent.linker import hpc as linker_hpc

            res = linker_hpc.resolve(self.hpc_preset.currentText() or None)
        except Exception:
            return
        self.hpc_partition.setText(res.partition or "")
        self.hpc_cpus.setValue(max(1, int(res.cpus_per_task or 1)))
        self.hpc_mem.setText(res.mem or "")
        self.hpc_time.setText(res.time or "")
        self.hpc_gpus.setValue(max(0, int(res.gpus or 0)))
        wanted = res.gpu_type or ""
        self.hpc_gpu_type.setCurrentText(wanted or "any")
        self.hpc_conda.setText(res.conda_env or "")
        self.hpc_account.setText(res.account or "")

    def _hpc_overrides(self) -> dict:
        """What the fields say, as a resource override on top of the preset.

        Sent as an override rather than a replacement so anything the form does not cover
        (lscratch, modules, conda_init from env/hpc.yaml) still comes from the preset.
        """
        gpu_type = self.hpc_gpu_type.currentText()
        return {
            "partition": self.hpc_partition.text().strip(),
            "cpus_per_task": self.hpc_cpus.value(),
            "mem": self.hpc_mem.text().strip(),
            "time": self.hpc_time.text().strip(),
            "gpus": self.hpc_gpus.value(),
            "gpu_type": "" if gpu_type == "any" else gpu_type,
            "conda_env": self.hpc_conda.text().strip(),
            "account": self.hpc_account.text().strip(),
        }

    def _update_run_where(self) -> None:
        if not hasattr(self, "local_box"):      # a signal may fire mid-construction
            return
        hpc = self.run_where.currentIndex() == 1
        self.local_box.setVisible(not hpc)
        self.hpc_box.setVisible(hpc)
        library_mode = self.source_combo.currentIndex() == 1
        base = "Search Library" if library_mode else "Generate Linkers"
        self.generate.setText("Submit to HPC" if hpc else base)

    # -- generate ----------------------------------------------------------
    def _generate(self) -> None:
        from chemflow.generative.reinvent.linker.designer import DesignOptions
        from chemflow.generative.reinvent.linker.fit3d import FitContext, read_pdb_heavy_atoms
        from chemflow.generative.reinvent.linker.heads import make_head

        heads = [self._role_entry("A"), self._role_entry("B")]
        if heads[0] is None or heads[1] is None:
            QMessageBox.warning(self, "Assign both warheads",
                                "Set one ligand to “Ligand A” and another to “Ligand B” "
                                "(use the Role column or just click an atom on each).")
            return
        if heads[0].atom is None or heads[1].atom is None:
            QMessageBox.warning(self, "Pick attachment atoms",
                                "Click one attachment atom on both Ligand A and Ligand B.")
            return

        library_mode = self.source_combo.currentIndex() == 1
        prior = self.prior_edit.text().strip()
        library = self.library_edit.text().strip()
        if library_mode:
            if not library or not Path(library).expanduser().is_file():
                QMessageBox.warning(self, "Missing library",
                                    "Choose a linker library file (.smi/.csv/.sdf) to search.")
                return
        elif not prior:
            QMessageBox.warning(self, "Missing prior", "Set the linkinvent.prior path first.")
            return

        protein_paths = [e.path for e in self._entries
                         if e.kind == "protein" and e.included and e.path]
        try:
            protein_xyz = read_pdb_heavy_atoms(protein_paths) if protein_paths else None
            head1 = make_head(heads[0].mol, heads[0].atom, name="head1", protein_xyz=protein_xyz)
            head2 = make_head(heads[1].mol, heads[1].atom, name="head2", protein_xyz=protein_xyz)
        except Exception as exc:
            QMessageBox.warning(self, "Cannot build attachment points", str(exc))
            return

        mode = self._mode()
        fit = None
        fit_top = self.fit_spin.value() if self.fit_check.isChecked() else 0
        if fit_top > 0:
            if head1.has_3d and head2.has_3d:
                protocol = self.sampling_combo.currentData() or "etkdg"
                conformers = None
                if protocol == "presampled":
                    from chemflow.generative.reinvent.linker.fit3d import read_conformers

                    path = self.conformer_edit.text().strip()
                    if not path:
                        self._warn("Presampled sampling needs a conformer SDF.")
                        return
                    try:
                        conformers = read_conformers(path)
                    except (OSError, ValueError) as exc:
                        self._warn(f"Could not read the conformers: {exc}")
                        return
                    if not conformers:
                        self._warn(f"No 3D conformers found in {path}.")
                        return
                fit = FitContext(head1=head1, head2=head2, protein_xyz=protein_xyz, same_frame=True,
                                 n_confs=mode.n_confs, n_reference_confs=mode.n_reference_confs,
                                 pose_tolerance=mode.pose_tolerance,
                                 protocol=protocol, conformers=conformers,
                                 warheads=("fixed" if self.pin_check.isChecked()
                                           else "superimposed"),
                                 mc_steps=self.mc_steps.value(),
                                 ccd_probe=self.ccd_probe.value(),
                                 # 1 process means the user asked for one core, so do not let
                                 # RDKit quietly use every core inside that one molecule.
                                 n_threads=1 if self.fit_threads.value() == 1 else 0)
            else:
                self.status.setText("3D fit skipped: one or both warheads lack 3D coordinates.")

        min_len, max_len = self._length_window()
        min_rings = max_rings = None
        if self.ring_check.isChecked():
            min_rings, max_rings = self.min_ring_spin.value(), self.max_ring_spin.value()
            if min_rings > max_rings:
                QMessageBox.warning(self, "Ring limit", "Ring minimum is larger than the maximum.")
                return
        if self.run_where.currentIndex() == 1:
            self._submit_hpc(min_len, max_len, min_rings, max_rings, fit_top,
                             library if library_mode else "", prior)
            return
        self.generate.setEnabled(False)
        if self._console is not None:
            self._console.append_line(f"\n=== Linker designer — {mode.label} ===")
            source = self._length_source()
            if min_len is None and max_len is None:
                self._console.append_line("Linker length window applied: none (no limit).")
            else:
                self._console.append_line(
                    f"Linker length window applied: {min_len if min_len is not None else 0}-"
                    f"{max_len if max_len is not None else 'any'} bonds "
                    f"({'YOUR range' if source == 'manual' else 'derived from the pose gap'}).")
            gap = self._pose_gap()
            if gap is not None:
                self._console.append_line(
                    f"For reference: {describe_gap(gap, mode, reach_folded=self.reach_fold.value(), reach_extended=self.reach_ext.value())}")

        if library_mode:
            self.status.setText("Searching the linker library…")
            self._log(f"Searching linker library: {library}")
            worker = _DesignWorker(head1, head2, None, [], fit, fit_top,
                                   library=(library, min_len, max_len, min_rings, max_rings,
                                            str(self._job_paths().create().sdf)))
        else:
            import secrets

            if self.seed_random.isChecked():
                seed = secrets.randbelow(2147483646) + 1
                self.seed_spin.setValue(seed)      # shown so the run can be reproduced
            else:
                seed = self.seed_spin.value()
            self._log(f"LinkInvent sampling seed: {seed}"
                      + (" (random)" if self.seed_random.isChecked() else " (fixed)"))
            reward = None
            if self._steering_on() and self.reward_check.isChecked():
                if head1.has_3d and head2.has_3d:
                    reward = self._reward_params()
                else:
                    self._log("Pose-aware reward skipped: it needs 3D poses for both ligands "
                              "(a SMILES-only ligand has none). Steering uses the length/ring "
                              "window only.")
            job = self._job_paths().create()
            opts = DesignOptions(
                reinvent_command=self.reinvent_edit.text().strip() or "reinvent", prior_file=prior,
                workdir=self.working_directory,
                out_dir=str(job.root), sdf_path=str(job.sdf),
                num_smiles=self.num_spin.value(), device=self.device.currentText(),
                min_length=min_len, max_length=max_len,
                min_rings=min_rings, max_rings=max_rings, seed=seed,
                want_in_window=(self.want_spin.value() if self.rounds_check.isChecked() else 0),
                max_rounds=self.rounds_spin.value(),
                steer=(self._steer_params() if self._steering_on() else None),
                reward=reward, protein_xyz=protein_xyz,
                fit_workers=self.fit_threads.value(),
            )
            steering = opts.steer is not None and (reward is not None or any(
                v is not None for v in (min_len, max_len, min_rings, max_rings)))
            if steering:
                self._log("Steering is on: LinkInvent will first be trained "
                          + ("with the pose-aware reward" if reward is not None
                             else "toward the window")
                          + " (this is the slow step), then sampled.")
            elif self._steering_on():
                self._log("Steering is on but there is no reward, length or ring limit to steer "
                          "toward, so LinkInvent is sampled as is.")
            self.status.setText("Running LinkInvent… (first run loads the model; please wait)")
            self._log("Starting LinkInvent…")
            worker = _DesignWorker(head1, head2, opts, [], fit, fit_top)

        self._worker = worker
        self._worker.progressed.connect(self._on_progress)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished_ok.connect(self._on_results)
        self._worker.start()

    def _log(self, line: str) -> None:
        """Write a line to the shared Activity console."""
        if self._console is not None:
            self._console.append_line(line)

    def _on_progress(self, line: str) -> None:
        self._log(line)
        self.status.setText(line[:120])
        if self._console is not None:
            self._console.set_status("Linker designer: running")

    def _on_failed(self, message: str) -> None:
        self._update_ready()
        self._log("FAILED: " + message)
        if self._console is not None:
            self._console.set_status("Linker designer: failed")
        QMessageBox.warning(self, "Linker generation failed", message)
        self.status.setText("Generation failed.")

    def _on_results(self, candidates: list, with_fit: bool) -> None:
        from chemflow.generative.reinvent.linker.designer import table_columns, table_rows

        self._update_ready()
        self._candidates = candidates
        self._with_fit = with_fit
        if not candidates:
            self._log("Finished, but no valid linkers were generated.")
            self.status.setText("No valid linkers were generated.")
            return
        if with_fit:
            # Rank by pocket fit: clash-free first, then clashing (fewest clashes, least
            # strain), then linkers that were not fitted, and last those that could not be
            # placed on both warhead poses; ties by model NLL.
            order = {"clash-free": 0, "clashes": 1, "not fitted": 2, "not evaluated": 3, "no pose": 4}

            def _fit_key(c):
                s = c.scores
                clashes = s.get("fit_clashes")
                strain = s.get("fit_strain")
                return (
                    order.get(s.get("fit_status"), 3),
                    clashes if clashes is not None else 9999,
                    strain if strain is not None else 9e9,
                    c.nll if c.nll is not None else 9e9,
                )
            candidates = sorted(candidates, key=_fit_key)
            self._candidates = candidates
        columns = table_columns(candidates, with_fit=with_fit)
        headers = ["id", "linker", "full molecule", "NLL"] + [label for _k, label, _f in columns]
        rows = table_rows(candidates, columns)
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            # table_rows gives [id, linker, NLL, *scores]; insert the full assembled
            # PROTAC SMILES right after the linker column so it is visible/copyable.
            full = [row[0], row[1], candidates[r].protac_smiles] + list(row[2:])
            for c, value in enumerate(full):
                self.table.setItem(r, c, QTableWidgetItem(value))
        self.export_btn.setEnabled(True)
        self._log(f"Done: {len(candidates)} linkers generated.")
        if self._console is not None:
            self._console.set_status("Linker designer: complete")
        ranked = "ranked by pocket fit" if with_fit else "ranked by model NLL (tick “Score 3D pocket fit” to rank by fit)"
        asked = self.num_spin.value()
        got = (f"{len(candidates)} unique valid linkers from {asked} sampled (duplicates and "
               "invalid molecules are removed)" if self.source_combo.currentIndex() == 0
               else f"{len(candidates)} PROTACs")
        extra = ""
        if with_fit:
            from collections import Counter

            counts = Counter(c.scores.get("fit_status") for c in candidates)
            extra = (f" 3D fit: {counts.get('clash-free', 0)} clash-free, {counts.get('clashes', 0)} "
                     f"clashing, {counts.get('no pose', 0)} could not be placed, "
                     f"{counts.get('not fitted', 0)} not fitted (only the best "
                     f"{self.fit_spin.value()} are). See the 'Fit note' column and the Activity console.")
        self.status.setText(f"{got}, {ranked}.{extra}")

    def _molblock_from_smiles(self, smiles: str) -> str | None:
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem

            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            AllChem.Compute2DCoords(mol)
            return Chem.MolToMolBlock(mol)
        except Exception:
            return None

    def _row_selected(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        cand = self._candidates[rows[0].row()]
        block = cand.fit_molblock
        note = f"{cand.id}: full 3D pose sent to PyMOL as 'cfl_pose'."
        if not block:
            # No 3D fit: still show the assembled molecule (flat 2D) so it can be inspected.
            block = self._molblock_from_smiles(cand.protac_smiles)
            note = (f"{cand.id}: full molecule (2D) sent to PyMOL. Tick “Score 3D pocket fit” "
                    "and regenerate for a posed 3D structure.")
        if not block:
            self.status.setText(f"{cand.id}: {cand.protac_smiles}")
            return
        from chemflow.viz import pymol_linker

        server = self._session(start=True)
        if server is None:
            self.status.setText(f"{cand.id}: {cand.protac_smiles} (PyMOL unavailable)")
            return
        try:
            self._refresh_scene()           # make sure proteins/warheads are present
            pymol_linker.show_pose(server, block, self._scene_dir)
        except Exception as exc:
            self.status.setText(f"{cand.id}: could not send to PyMOL: {exc}")
            return
        self.status.setText(note)

    def _export(self) -> None:
        from chemflow.generative.reinvent.linker.designer import export_design

        if not self._candidates:
            return
        out = QFileDialog.getExistingDirectory(self, "Export to folder", self.working_directory)
        if not out:
            return
        files = export_design(self._candidates, out, with_fit=self._with_fit)
        QMessageBox.information(self, "Exported", "Wrote:\n" + "\n".join(str(p) for p in files.values()))
