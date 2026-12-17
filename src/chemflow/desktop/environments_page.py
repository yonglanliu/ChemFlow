"""Environments module for ChemFlow Studio — install the compute conda envs.

A single place to provision the external environments ChemFlow drives, each as its
own card: pick the env, options (GPU/CUDA, recreate), and Install / Preview / Check.
Everything runs ``chemflow <tool>-env …`` through the shared Activity console.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from chemflow.desktop.widgets.forms import Card, PageHeader, PathField, action_button


@dataclass
class _EnvSpec:
    key: str                    # `chemflow install <key>`, e.g. "alchemforge"
    title: str
    description: str
    default_env: str
    gpu: bool = False           # offer a GPU/CUDA option
    recreate: bool = False      # offer a recreate option
    status_env: bool = True     # does `status` accept --env?
    extra: list[tuple[str, str]] = field(default_factory=list)  # (flag, label) toggles
    cuda_default: str = "12.6"  # prefilled CUDA version for the GPU option
    path_flag: str = ""         # optional folder option, e.g. "--dir"
    path_label: str = ""
    path_default: str = ""
    path_mode: str = "directory"   # PathField mode: "directory" for install folders,
                                   # "file" for an existing executable (licensed PyMOL)
    path_placeholder: str = ""
    path_tooltip: str = ("Where the code is cloned (put it on a disk with room — /data, "
                         "not HOME quota).")
    warmup: bool = False        # offer a "Warm-up" button (`install <key> warmup`)
    # Extra buttons beyond Install / Preview / Check, as
    # (label, subcommand, tooltip, pass_path). ``pass_path`` adds the card's path option
    # to that subcommand — only set it for subcommands that actually accept the flag.
    actions: list[tuple[str, str, str, bool]] = field(default_factory=list)


def _default_diffdock_dir() -> str:
    """<ChemFlow root>/DiffDock — a sibling of src/ (like REINVENT4/), not in HOME."""
    from pathlib import Path

    for parent in Path(__file__).resolve().parents:
        if (parent / "env" / "environment-diffdock.yaml").is_file():
            return str(parent / "DiffDock")
    return "~/DiffDock"


def _default_gnina_dir() -> str:
    """<ChemFlow root>/gnina — a sibling of src/, so the ~2 GB binary avoids HOME."""
    from pathlib import Path

    for parent in Path(__file__).resolve().parents:
        if (parent / "env" / "environment-gnina.yaml").is_file():
            return str(parent / "gnina")
    return "~/gnina"


def _default_autodock_gpu_dir() -> str:
    """<ChemFlow root>/AutoDock-GPU — a sibling of src/, like DiffDock/."""
    from pathlib import Path

    for parent in Path(__file__).resolve().parents:
        if (parent / "env" / "environment-autodock-gpu.yaml").is_file():
            return str(parent / "AutoDock-GPU")
    return "~/AutoDock-GPU"


ENVIRONMENTS = [
    _EnvSpec(
        "alchemforge", "AlchemForge — OpenFE + GROMACS",
        "Binding free energy: OpenFE (RBFE/ABFE/SepTop), OpenMM MD, and the GROMACS/PMX "
        "RBFE pipeline. Includes RDKit, Open Babel, ACPYPE, AmberTools, GROMACS (+ PMX).",
        default_env="alchemforge", gpu=True, recreate=True),
    _EnvSpec(
        "boltz", "Boltz-2 — co-folding / docking (own env)",
        "Boltz-2 with the optimized cuEquivariance triangle kernels: faster and much "
        "lighter on memory for big complexes. Its own env because the kernels need a "
        "recent PyTorch that Chai-1 forbids. Check prints the boltz path and whether "
        "the kernels import; the docking page finds this env automatically.",
        default_env="boltz", gpu=True, recreate=True),
    _EnvSpec(
        "chai", "Chai-1 — co-folding / docking (own env)",
        "Chai-1 in its own env (it pins torch<2.7, so it cannot share with Boltz-2). "
        "Point CHAI_DOWNLOADS_DIR at /data or scratch — the weights are large and "
        "download on first use.",
        default_env="chai", gpu=True, recreate=True),
    _EnvSpec(
        "diffdock", "DiffDock-L — blind docking (own env)",
        "DiffDock-L (gcorso/DiffDock) in its OWN env, separate from AlchemFold: creates the conda "
        "env from env/environment-diffdock.yaml and clones the repo. After installing, run "
        "Warm-up ONCE on a node with internet (downloads the DiffDock-L models + ESM2 weights). "
        "Then pick engine 'diffdock' on the AI docking & screening page. GPU wheels are CUDA "
        "12.1 by default (A100/L40/H200); tick GPU to choose 11.8 / 12.1 / 12.4.",
        default_env="diffdock", gpu=True, recreate=True, cuda_default="12.1",
        path_flag="--dir", path_label="DiffDock folder:", path_default=_default_diffdock_dir(),
        extra=[("--profile repo", "Use DiffDock's own environment.yml (older torch)")],
        warmup=True),
    _EnvSpec(
        "gnina", "GNINA — CNN docking (own env + binary)",
        "GNINA (a smina / AutoDock Vina fork with convolutional-neural-network scoring) "
        "in its OWN env. There is no conda package, so there are two routes. Default: "
        "download the ~2 GB release binary and wrap it with the env's CUDA 12 runtime "
        "and cuDNN 9, which the 'static' binary still links dynamically. "
        "ON HPC TICK 'Container' INSTEAD: the release binary is built on Ubuntu 22.04 "
        "(glibc 2.35) and glibc is forward-compatible only, so on RHEL/Rocky it dies "
        "with 'GLIBC_2.35 not found' — a container carries its own glibc, CUDA and "
        "cuDNN and needs only the GPU driver (apptainer/singularity must be on PATH; "
        "`module load apptainer` first). Set the folder below to a disk with room. "
        "Re-running Install repairs things WITHOUT re-downloading. Then pick engine "
        "'GNINA' on the AI docking page, or use it as the active-learning oracle. "
        "Check prints the edition, the version, and explains any startup failure.",
        default_env="gnina", gpu=True, recreate=True, cuda_default="12.8",
        path_flag="--dir", path_label="GNINA folder:", path_default=_default_gnina_dir(),
        path_mode="directory",
        path_tooltip="Where the binary or container image is stored. Put it on a disk "
                     "with room — /data or scratch, not a small HOME quota.",
        extra=[("--edition container",
                "Container (apptainer/singularity) — required on RHEL/Rocky HPC"),
               ("--no-env", "Binary only, skip the env (then nothing supplies CUDA/cuDNN)")]),
    _EnvSpec(
        "vina", "AutoDock Vina — classic docking (own env)",
        "AutoDock Vina 1.2 with Meeko for preparation, in its own small env. The cheap "
        "engine: no GPU, no model weights, a few hundred megabytes — and the one to "
        "reach for when you have a prepared receptor and a known pocket. Meeko writes "
        "the PDBQT files Vina reads (it replaced the old AutoDockTools prepare_*.py "
        "scripts); Open Babel and RDKit are there for format conversion and 3D "
        "embedding of library SMILES. Then write a configuration on the 'Docking "
        "setup' page, choosing engine Vina, and give it a box — either a centre and "
        "size or a reference ligand to derive one from. Throughput comes from running "
        "many ligands in parallel, not from a card: `search.cpu` is threads per "
        "ligand. Check prints the binary, its version, and whether Meeko imports.",
        default_env="vina", gpu=False, recreate=True),
    _EnvSpec(
        "autodock-gpu", "AutoDock-GPU — AutoDock 4 on a GPU (own env + build)",
        "AutoDock-GPU is NOT a GPU build of Vina: it is AutoDock 4's scoring "
        "function running on a card, against grid maps that autogrid4 computes "
        "beforehand — so the box is fixed when the maps are made, not in the "
        "docking config. There is no usable conda package and the work-group "
        "size is compiled in, so Install creates the env (nvcc, CUDA runtime, "
        "autogrid4, Meeko), clones ccsb-scripps/AutoDock-GPU into the folder "
        "below and runs `make DEVICE=CUDA NUMWI=64`, giving autodock_gpu_64wi. "
        "Put the folder on a disk with room. For a non-NVIDIA card build with "
        "OpenCL instead. Check lists the binaries it finds, autogrid4, Meeko "
        "and the visible GPUs.",
        default_env="autodock-gpu", gpu=False, recreate=True,
        path_flag="--dir", path_label="AutoDock-GPU folder:",
        path_default=_default_autodock_gpu_dir(), path_mode="directory",
        path_tooltip="Where the source is cloned and the binary is built.",
        extra=[("--device OCLGPU", "OpenCL build (non-NVIDIA cards)"),
               ("--numwi 128", "128 work items per block (default 64)")]),
    _EnvSpec(
        "pymol", "PyMOL — interactive pose viewer",
        "PyMOL is where docked poses are opened: the docking page's 'Open in PyMOL' button "
        "pushes each pose into a LIVE session (started automatically), so poses accumulate "
        "and you can align, measure and compare them without losing your view. "
        "Two editions: leave the box below unticked to install the free open-source build "
        "from conda-forge, or tick it if you already have a licensed (Incentive) PyMOL — "
        "then nothing is installed, ChemFlow just records the path you give and your "
        "licence, plugins and settings are left alone. Check shows which PyMOL is in use "
        "and whether a session is live; Launch starts one now. Needs a display: over SSH "
        "use 'ssh -X' or a VNC desktop.",
        default_env="pymol", gpu=False, recreate=True, status_env=False,
        extra=[("--edition licensed",
                "I have a licensed PyMOL — register it, install nothing")],
        path_flag="--pymol", path_label="Licensed PyMOL binary (optional):",
        path_default="", path_mode="file",
        path_placeholder="Browse to an existing PyMOL executable — or a PyMOL.app bundle "
                         "on macOS; leave empty to auto-detect on PATH",
        path_tooltip="Full path to an existing PyMOL executable, used with the licensed "
                     "option. Leave empty to auto-detect it on PATH. On macOS you can "
                     "select /Applications/PyMOL.app itself — ChemFlow resolves the "
                     "executable inside the bundle for you.",
        actions=[("Launch", "launch", "Start the interactive PyMOL session now "
                                      "(pymol -R). The docking page starts it on demand "
                                      "too, so this is only for checking it works.", True),
                 ("Stop", "stop", "Quit the running PyMOL session.", False)]),
    _EnvSpec(
        "rosetta", "Rosetta — PROTAC docking",
        "Classic Rosetta C++ apps (rosetta_scripts, docking_protocol, molfile_to_params) "
        "AND PyRosetta, from the RosettaCommons conda channel — one-click, no license tarball. "
        "Used for PROTAC ternary docking and KIC loop building.",
        default_env="rosetta", gpu=False, recreate=False, status_env=False),
    _EnvSpec(
        "reinvent", "REINVENT4 — generative design",
        "REINVENT4 for generative molecule / linker design.",
        default_env="reinvent", gpu=False, recreate=False, status_env=False),
]


class EnvironmentsPage(QWidget):
    """Browse and install the compute environments ChemFlow links to."""

    def __init__(self, console=None, parent=None):
        super().__init__(parent)
        self._console = console
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(34, 28, 34, 34)
        layout.setSpacing(20)
        layout.addWidget(PageHeader(
            "Environments", "Install compute environments",
            "Each heavy toolchain lives in its own conda env, linked to ChemFlow. "
            "Pick one and install — it streams to the Activity console. On a laptop "
            "leave GPU off; on HPC tick GPU and set the CUDA version."))
        layout.addWidget(self._install_all_card())
        for spec in ENVIRONMENTS:
            layout.addWidget(self._env_card(spec))
        layout.addStretch()

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(content)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    def _install_all_card(self) -> Card:
        """One-click `chemflow install all` — every environment below, in order."""
        card = Card(
            "Install everything",
            "Builds every environment on this page one after another "
            "(`chemflow install all`). A failure does not stop the rest; a summary closes "
            "the run. This can take hours and several GB — Preview first, or use the "
            "cards below to install just what you need.")
        row = QHBoxLayout()
        gpu = QCheckBox("GPU (CUDA)")
        cuda = QLineEdit("12.6")
        cuda.setMaximumWidth(70)
        recreate = QCheckBox("Recreate existing")
        row.addWidget(gpu)
        row.addWidget(QLabel("CUDA:"))
        row.addWidget(cuda)
        row.addWidget(recreate)
        row.addStretch()
        card.body.addLayout(row)

        def argv(dry: bool) -> list[str]:
            out = ["install", "all"]
            if gpu.isChecked() and cuda.text().strip():
                out += ["--cuda", cuda.text().strip()]
            if recreate.isChecked():
                out.append("--recreate")
            if dry:
                out.append("--dry-run")
            return out

        buttons = QHBoxLayout()
        install = action_button("Install all")
        install.clicked.connect(lambda _=False: self._console and self._console.run(argv(False)))
        preview = action_button("Preview commands")
        preview.clicked.connect(lambda _=False: self._console and self._console.run(argv(True)))
        listing = action_button("List available")
        listing.setToolTip("Show every environment ChemFlow can install and which already exist.")
        listing.clicked.connect(
            lambda _=False: self._console and self._console.run(["install", "list-available"]))
        for b in (install, preview, listing):
            buttons.addWidget(b)
        buttons.addStretch()
        card.body.addLayout(buttons)
        return card

    def _env_card(self, spec: _EnvSpec) -> Card:
        card = Card(spec.title, spec.description)
        state: dict = {}

        row = QHBoxLayout()
        row.addWidget(QLabel("Env name:"))
        env_name = QLineEdit(spec.default_env)
        env_name.setMaximumWidth(180)
        row.addWidget(env_name)
        state["env"] = env_name

        if spec.gpu:
            gpu = QCheckBox("GPU (CUDA)")
            row.addWidget(gpu)
            cuda = QLineEdit(spec.cuda_default)
            cuda.setMaximumWidth(70)
            row.addWidget(QLabel("CUDA:"))
            row.addWidget(cuda)
            state["gpu"], state["cuda"] = gpu, cuda
        if spec.recreate:
            recreate = QCheckBox("Recreate")
            recreate.setToolTip("Remove the env first and rebuild cleanly (else update in place).")
            row.addWidget(recreate)
            state["recreate"] = recreate
        for flag, label in spec.extra:
            box = QCheckBox(label)
            row.addWidget(box)
            state.setdefault("extra", []).append((flag, box))
        row.addStretch()
        card.body.addLayout(row)

        if spec.path_flag:
            prow = QHBoxLayout()
            prow.addWidget(QLabel(spec.path_label))
            # A browsable field, not a bare text box: these are real paths on disk and
            # typing an executable path by hand is the easiest way to get this wrong.
            path = PathField(spec.path_placeholder or spec.path_label, mode=spec.path_mode)
            if spec.path_default:
                path.setText(spec.path_default)
            path.setToolTip(spec.path_tooltip)
            prow.addWidget(path, 1)
            state["path"] = path
            card.body.addLayout(prow)

        buttons = QHBoxLayout()
        install = action_button("Install")
        install.clicked.connect(lambda _=False, s=spec, st=state: self._run(s, st, dry=False))
        preview = action_button("Preview commands")
        preview.clicked.connect(lambda _=False, s=spec, st=state: self._run(s, st, dry=True))
        check = action_button("Check")
        check.clicked.connect(lambda _=False, s=spec, st=state: self._status(s, st))
        buttons.addWidget(install)
        buttons.addWidget(preview)
        buttons.addWidget(check)
        if spec.warmup:
            warm = action_button("Warm-up")
            warm.setToolTip("First run: download the models/weights and build lookup tables. "
                            "Needs internet — run on a login/data node.")
            warm.clicked.connect(lambda _=False, s=spec, st=state: self._warmup(s, st))
            buttons.addWidget(warm)
        for label, subcommand, tooltip, pass_path in spec.actions:
            button = action_button(label)
            button.setToolTip(tooltip)
            button.clicked.connect(
                lambda _=False, s=spec, st=state, c=subcommand, p=pass_path:
                    self._action(s, st, c, p))
            buttons.addWidget(button)
        buttons.addStretch()
        card.body.addLayout(buttons)
        return card

    def _action(self, spec: _EnvSpec, state: dict, subcommand: str, pass_path: bool) -> None:
        """Run `chemflow install <key> <subcommand>` for one of the card's extra buttons."""
        if self._console is None:
            return
        argv = ["install", spec.key, subcommand]
        if pass_path and spec.path_flag and state.get("path") is not None \
                and state["path"].text().strip():
            argv += [spec.path_flag, state["path"].text().strip()]
        self._console.run(argv)

    def _install_argv(self, spec: _EnvSpec, state: dict, dry: bool) -> list[str]:
        argv = ["install", spec.key, "--env", state["env"].text().strip() or spec.default_env]
        if spec.gpu and state["gpu"].isChecked() and state["cuda"].text().strip():
            argv += ["--cuda", state["cuda"].text().strip()]
        if spec.recreate and state["recreate"].isChecked():
            argv.append("--recreate")
        for flag, box in state.get("extra", []):
            if box.isChecked():
                argv.extend(flag.split())
        if spec.path_flag and state.get("path") is not None and state["path"].text().strip():
            argv += [spec.path_flag, state["path"].text().strip()]
        if dry:
            argv.append("--dry-run")
        return argv

    def _run(self, spec: _EnvSpec, state: dict, dry: bool) -> None:
        if self._console is not None:
            self._console.run(self._install_argv(spec, state, dry))

    def _status(self, spec: _EnvSpec, state: dict) -> None:
        if self._console is None:
            return
        argv = ["install", spec.key, "status"]
        if spec.status_env:
            argv += ["--env", state["env"].text().strip() or spec.default_env]
        if spec.path_flag and state.get("path") is not None and state["path"].text().strip():
            argv += [spec.path_flag, state["path"].text().strip()]
        self._console.run(argv)

    def _warmup(self, spec: _EnvSpec, state: dict) -> None:
        if self._console is None:
            return
        argv = ["install", spec.key, "warmup", "--env", state["env"].text().strip() or spec.default_env]
        if spec.path_flag and state.get("path") is not None and state["path"].text().strip():
            argv += [spec.path_flag, state["path"].text().strip()]
        self._console.run(argv)
