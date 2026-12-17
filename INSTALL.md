# Installing ChemFlow

ChemFlow requires Python 3.11. The supported installation uses Miniforge (or
another Conda-compatible distribution) and Mamba.

**Install ChemFlow first.** ChemFlow is the base (machine-learning) environment and
the entry point for everything else. Once it is installed you use ChemFlow itself —
either the desktop **Environments** page or the `chemflow …-env install` commands — to
build the heavier compute environments (AlchemForge, AlchemFold, Rosetta). Those live
in separate conda environments because their simulation and ML dependency stacks have
different constraints.

The order is:

1. [Prerequisites](#prerequisites) and [Download ChemFlow](#download-chemflow).
2. Install the ChemFlow environment —
   [local / CPU / Apple Silicon](#local-cpu-and-apple-silicon-installation) or
   [NVIDIA GPU / HPC](#nvidia-gpu-installation-on-linux-or-hpc).
3. [Install the compute environments with ChemFlow](#install-the-compute-environments-with-chemflow)
   (AlchemForge / AlchemFold / Rosetta).

## Prerequisites

Install these before creating the environment:

- Git
- Miniforge, Mambaforge, or another Conda-compatible installation
- Mamba (recommended) or Conda
- On an HPC system, access to a supported NVIDIA driver and GPU compute node

If Conda is installed but Mamba is not, install Mamba into the base
environment:

```bash
conda install --name base --channel conda-forge mamba
```

Verify the environment manager:

```bash
conda info --base
mamba --version
```

## Download ChemFlow

```bash
git clone https://github.com/yonglanliu/ChemFlow.git
cd ChemFlow
```

Run all environment creation and update commands from the repository root.
The requirements files contain the editable ChemFlow installation, so a
separate `pip install -e .` command is normally unnecessary.

## Local, CPU, and Apple Silicon installation

Create the local environment:

```bash
mamba env create --file env/environment.yaml
mamba activate chemflow
```

The local specification installs the compiled scientific stack with Conda and
the remaining Python packages with pip.

Verify the installation:

```bash
python --version
command -v python
chemflow --help
python -c "import torch, chemprop, lightgbm; print('PyTorch:', torch.__version__)"
python -m pip check
```

Python should report version 3.11, and the Python executable should belong to
the active `chemflow` environment.

## NVIDIA GPU installation on Linux or HPC

The GPU environment installs PyTorch built for CUDA 12.6. The NVIDIA kernel
driver is supplied by the operating system or cluster and must not be replaced
inside the Conda environment.

If the cluster requires a CUDA module, load the module recommended by its
documentation. The exact module name is site-specific:

```bash
module avail cuda
module load cuda/12.6
```

Create and activate the environment:

```bash
mamba env create --file env/environment-hpc.yaml
mamba activate chemflow
```

`descriptastorus` is intentionally installed from PyPI because it is not
provided by the configured Conda channels. PyTorch and Torchvision are
installed from the CUDA 12.6 PyTorch wheel index defined in
`env/requirements-hpc-torch.txt`.

Confirm the installation on the login node:

```bash
python --version
command -v python
python -c "import torch; print(torch.__version__, torch.version.cuda)"
python -m pip check
```

Test CUDA only after obtaining a GPU allocation. For a Slurm cluster, a common
interactive request is:

```bash
srun \
  --partition=gpu \
  --gres=gpu:1 \
  --cpus-per-task=4 \
  --mem=8G \
  --time=00:10:00 \
  --pty bash
```

Partition and resource names vary between clusters. Inside the allocation,
activate ChemFlow and run its real CUDA calculation:

```bash
mamba activate chemflow
nvidia-smi
chemflow gpu-test
```

A successful test ends with:

```text
CHEMFLOW GPU TEST: PASSED
```

Select another visible GPU or increase the diagnostic workload with:

```bash
chemflow gpu-test --device 1
chemflow gpu-test --matrix-size 2048 --iterations 5
```

## Install the compute environments with ChemFlow

With the base **ChemFlow** environment installed and activated, use ChemFlow to build
the heavier compute environments. Each lives in its own conda env and is linked back
to ChemFlow.

The split is deliberate: the docking engines pin mutually incompatible Torch
versions, and the free-energy stack is kept clear of the ML dependencies so it stays
solvable on a low-memory login node. To list what can be installed, which you
already have, and the equivalent env-file recipe for each:

```bash
chemflow install list-available
```

### From the desktop (recommended)

Launch the app and open the **Environments** page (*Install compute environments*).
Each card installs one toolchain into its own conda env, links it to ChemFlow, and
streams the log to the Activity console.

```bash
chemflow-desktop
```

<p align="center">
  <img src="assets/images/chemflow-desktop-environments.png" alt="ChemFlow Desktop — Install compute environments" width="900">
</p>

- **AlchemForge — OpenFE + GROMACS** — binding free energy (OpenFE RBFE/ABFE/SepTop),
  OpenMM MD, and the GROMACS/PMX RBFE pipeline (RDKit, Open Babel, ACPYPE, AmberTools,
  GROMACS + PMX).
- **Boltz-2 / Chai-1 / DiffDock-L / GNINA** — one env per docking engine
  (their Torch pins conflict), plus **PyMOL** and **REINVENT4** cards.
- **AutoDock Vina / AutoDock-GPU** — the two classic docking engines. Vina is the
  cheap one (CPU, no weights, a few hundred megabytes); AutoDock-GPU is AutoDock 4
  on a card and is built from source, so its card has the OpenCL and work-item
  options.
- **Rosetta — PROTAC docking** — classic Rosetta C++ apps and PyRosetta from the
  RosettaCommons conda channel (no license tarball).

The **Install everything** card at the top runs `chemflow install all` (with optional
GPU/CUDA and *Recreate existing*); *Preview commands* shows what it would do and
*List available* shows which environments already exist.

For each card: set **Env name** (defaults shown); on a laptop leave **GPU (CUDA)** off,
and on an NVIDIA HPC/workstation tick **GPU (CUDA)** and set the **CUDA** version to
match the GPU partition's driver (not the login node — see
[Installing a CUDA environment from a CPU-only (login) node](#installing-a-cuda-environment-from-a-cpu-only-login-node)).
Use **Preview commands** to see what will run, **Install** to build it, **Check** to
validate an existing env, and **Recreate** to rebuild it from scratch.

### From the command line

The desktop buttons call these same commands — run them yourself if you prefer:

```bash
chemflow install list-available     # what exists, what is installed, how to install it
chemflow install all                # every environment below, one after another

chemflow install alchemforge        # AlchemForge (OpenFE + GROMACS/PMX); aliases: fe, gmx
chemflow install boltz              # Boltz-2 co-folding / docking (+ GPU kernels)
chemflow install chai               # Chai-1 co-folding / docking
chemflow install diffdock           # DiffDock-L blind docking (+ its repo)
chemflow install gnina              # GNINA CNN docking (+ its static binary)
chemflow install vina               # AutoDock Vina (CPU) + Meeko preparation
chemflow install autodock-gpu       # AutoDock 4 on a GPU, built from source (alias: adgpu)
chemflow install pymol              # PyMOL viewer for docked poses
chemflow install rosetta            # Rosetta + PyRosetta
chemflow install reinvent           # REINVENT4 generative models
chemflow install strain             # MayaChemTools (torsion strain; not a conda env)

# add --cuda <ver> for a GPU build, e.g.:
chemflow install alchemforge --cuda 12.6 --staged
```

Once an engine is installed, write its configuration with
`chemflow docking generate --engine <name> -o <file>.yaml` — each engine has its
own schema, and the file records which engine it is for, so nothing downstream
has to be told which program produced it.

**`chemflow install all`** runs each installer in turn with default options and prints
a summary at the end (a failure does not stop the others; the exit code is non-zero if
anything failed). It forwards `--cuda`, `--recreate`, `--tool` and `--dry-run` to the
installers that accept them, and takes `--only a,b` / `--skip a,b` to choose a subset:

```bash
chemflow install all --dry-run                       # preview every command
chemflow install all --cuda 12.6 --skip gnina        # GPU builds, minus GNINA
chemflow install all --only boltz,chai --stop-on-error
```

Installer-specific extras hang off the same name, after the options:
`chemflow install <name> status` (every installer), plus `warmup` / `gpu-test`
(diffdock, gnina) and `launch` / `stop` / `show` (pymol).

**One env per docking engine.** Boltz-2, Chai-1 and DiffDock-L each get their
own environment because their PyTorch requirements conflict — Chai-1 pins
torch<2.7, while Boltz-2's cuEquivariance kernels need a newer one. AlchemFold,
which writes each engine's input and collects its results, runs from the
`chemflow` env and resolves the engine executable from the engine's own env, so
you never have to activate them. The older shared `chemflow install alchemfold` is
**deprecated**; it still works for existing setups but should not be used for a
new install.

**GNINA is the exception to the pattern**, because upstream publishes no conda
or PyPI package. There are two editions, and **on HPC you want the second**.

```bash
chemflow install gnina                       # 1) release binary + this env
module load apptainer                            # 2) container (RHEL/Rocky, HPC)
chemflow install gnina --edition container
```

The **binary** edition downloads the ~2 GB release into `<ChemFlow root>/gnina`
(`--dir` to put it elsewhere) and writes a wrapper that prepends the env's
library directories to `LD_LIBRARY_PATH` for GNINA alone. That wrapper is
needed because the binary is only "static" for its own code: it still links the
CUDA 12 runtime (`libcudart.so.12`) and cuDNN 9 dynamically, so the env carries
`cuda-cudart`, `cuda-libraries` and `cudnn>=9`. Note `cuda-version` alone is a
*constraint* metapackage that installs no libraries, which is why the runtime
packages are listed explicitly.

The **container** edition pulls `docker://gnina/gnina` with
apptainer/singularity and does not use the conda env at all. Prefer it on
RHEL / Rocky / AlmaLinux — essentially every cluster, NIH Biowulf included —
because the release is built on Ubuntu 22.04 and **glibc is forward-compatible
only**, so the loader rejects it before it starts:

```
/lib64/libm.so.6: version `GLIBC_2.35' not found
```

No `LD_LIBRARY_PATH` setting or conda package can fix that; the image simply
brings its own glibc, CUDA and cuDNN, and the host supplies only the GPU driver
(`--nv`). Pull it on a login or data-transfer node — compute nodes have no
internet.

Either way the rest of ChemFlow is unchanged, because everything downstream
invokes the same wrapper (`<dir>/gnina`) rather than the binary or the image.
Check with `chemflow install gnina status`, which reports the edition and, if GNINA
will not start, explains whether the cause is a missing library or a glibc
mismatch. `chemflow install gnina gpu-test --dock` runs a few-second real docking.

**The two classic engines: Vina and AutoDock-GPU.** They are different programs,
not a CPU and a GPU build of one, and the distinction decides which you want.

```bash
chemflow install vina                          # AutoDock Vina 1.2 + Meeko (CPU)
chemflow install autodock-gpu                  # AutoDock 4 on a GPU, built from source
chemflow install autodock-gpu --numwi 128 --targets 86
chemflow install autodock-gpu --device OCLGPU  # non-NVIDIA card
```

**Vina** is the cheap one: no GPU, no model weights, a few hundred megabytes. The
env adds **Meeko**, which is what writes the PDBQT files Vina reads (it replaced
the old AutoDockTools `prepare_ligand4.py` scripts), plus RDKit and Open Babel
for 3D embedding and conversion. Upstream Vina 1.2 has no GPU build — the GPU
forks (Vina-GPU, QuickVina-GPU, Uni-Dock) are separate projects and are not
wired in. Throughput therefore comes from running many ligands in parallel, not
from a card; `search.cpu` in the docking config is threads per ligand.

**AutoDock-GPU** is the GPU implementation of **AutoDock 4**, so it uses the AD4
scoring function and reads precomputed grid maps rather than taking a box at run
time. Its env therefore carries **autogrid4** — without maps there is nothing to
dock against — along with nvcc and the CUDA runtime, because the work-group size
is compiled in: the installer clones `ccsb-scripps/AutoDock-GPU` into
`<ChemFlow root>/AutoDock-GPU` (`--dir` to move it) and runs
`make DEVICE=CUDA NUMWI=64`, giving `autodock_gpu_64wi`. Use `--numwi 128` on a
modern card, `--targets 86` to build only your compute capability, and
`--device OCLGPU` for OpenCL. AD4 and Vina energies are **not** interchangeable,
so do not compare scores across the two.

Check either with `chemflow install vina status` / `chemflow install autodock-gpu status`, which report the binary, the preparation tools and the visible GPUs.

**Viewing poses: PyMOL, not an embedded canvas.** The docking page used to render
poses in an in-app 3Dmol.js panel. That was replaced by a live PyMOL session, so
you get selections, measurements, alignment and a session you can save. ChemFlow
drives it over PyMOL's XML-RPC server (`pymol -R`, port 9123) and loads into the
window you already have open, which means poses **accumulate** — click through a
results list and compare them side by side without losing your orientation.

Two editions are supported:

```bash
chemflow install pymol                     # open-source PyMOL from conda-forge
chemflow install pymol --edition licensed --pymol /path/to/pymol
```

The licensed route installs nothing — it just records where your Incentive PyMOL
is, leaving your licence, plugins and settings alone. A configured path always
wins over the conda build. `chemflow install pymol status` shows which one is in use
and whether a session is live; `chemflow install pymol show pose.sdf -r rec.pdb`
pushes a pose from the command line.

PyMOL needs a display: over SSH use `ssh -X` or a VNC desktop, otherwise the
launch fails with a Qt/GLX error. Note that removing the 3Dmol panel does **not**
remove the Qt WebEngine dependency — the Ketcher sketcher and the OpenFE network
graph still use it.

After installing Boltz-2, `chemflow install boltz status` prints the path to put in
a docking config (or just leave it — the sibling env named `boltz` is found
automatically):

```yaml
boltz_command: "/path/to/conda/envs/boltz/bin/boltz"
no_kernels: false
```

Add `--dry-run` to print the commands without running them, and use the `status`
subcommand (e.g. `chemflow install alchemforge status`) to check whether an env is present. See
`src/alchemforge/README.md` and `tutorials/HPC_GUIDE.md` for details.

### Manual environment creation (advanced)

You can also create an environment directly from its yaml spec — for example
AlchemForge:

```bash
mamba env create -f env/environment-alchemforge.yaml            # workstation
# or, on an NVIDIA GPU cluster:
conda env create -n alchemforge -f env/environment-alchemforge-hpc.yaml
mamba activate alchemforge
python -m pip install -e . --no-deps --no-build-isolation   # link ChemFlow (editable)
python -m pip install ./pmx --no-deps --no-build-isolation  # PMX
```

`scripts/dev_install.sh` performs the linking steps for an existing `alchemforge` env.
Every installer has a spec under `env/` named after it —
`env/environment-vina.yaml`, `env/environment-autodock-gpu.yaml`,
`env/environment-rosetta.yaml` and so on (with `-hpc` variants where provided),
and the deprecated shared engine env is `env/environment-alchemfold.yaml`.

Creating one by hand gets you the environment but not the extra steps the
installer performs: AutoDock-GPU still has to be cloned and built
(`make DEVICE=CUDA NUMWI=64`), GNINA still needs its binary or container, and
DiffDock still needs its repository. `chemflow install <name> --dry-run` prints
exactly those commands if you would rather run them yourself.

## Installing a CUDA environment from a CPU-only (login) node

You do **not** need a GPU to *install* a CUDA environment (the `alchemforge`
free-energy env, or a GPU `chemflow` env). Installing and running the GPU build are
separate steps: the solve only needs conda to be told a CUDA driver exists, and the
actual GPU is required only when you run the code.

The installer handles this for you — `--cuda` sets `CONDA_OVERRIDE_CUDA`, so the GPU
builds of OpenMM and GROMACS resolve and download on a GPU-less login node:

```bash
chemflow install alchemforge --cuda 12.6 --staged
```

If you create the environment straight from the yaml instead, export the same
override yourself (there is no GPU for conda to detect):

```bash
CONDA_OVERRIDE_CUDA=12.6 conda env create -n alchemforge -f env/environment-alchemforge-hpc.yaml
```

Two things to keep in mind on a CPU login node:

- **Pin the CUDA version to the GPU partition's driver, not the login node.**
  `nvidia-smi` usually is not available on a CPU node, so you cannot read the ceiling
  locally. Use the value your cluster's GPU nodes report (run `nvidia-smi` once in a
  GPU allocation, or check the cluster docs). Choosing a CUDA newer than the GPU
  driver supports gives OpenMM `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` at run time.
- **Testing the GPU must happen in a GPU allocation.** `alchemforge gpu-test` fails
  on a CPU node because no device is present. Run it after you get a GPU:

  ```bash
  srun --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:15:00 --pty bash
  conda run -n alchemforge alchemforge gpu-test
  ```

For a genuinely CPU-only machine (no GPU anywhere), simply omit `--cuda` to install
the CPU/OpenCL stack.

## Updating an existing installation

Pull the source changes first:

```bash
git pull --ff-only
```

Update a local or CPU environment:

```bash
mamba env update \
  --name chemflow \
  --file env/environment.yaml \
  --prune
mamba activate chemflow
```

Update an NVIDIA HPC environment:

```bash
mamba env update \
  --name chemflow \
  --file env/environment-hpc.yaml \
  --prune
mamba activate chemflow
```

Then validate the installed dependencies and CLI:

```bash
python -m pip check
chemflow --help
```

## Optional model dependencies

Install optional extras only when required:

```bash
python -m pip install -e '.[chemberta]'
python -m pip install -e '.[hf-graphormer]'
python -m pip install -e '.[kermt]'
python -m pip install -e '.[data-curation]'
```

The environment specifications already include the dependencies used by the
standard bundled workflows. Extras are primarily useful for targeted or
minimal installations.
