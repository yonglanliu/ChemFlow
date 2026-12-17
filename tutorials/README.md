# Tutorials

Step-by-step guides for ChemFlow / AlchemForge workflows.

| Tutorial | What it covers |
| --- | --- |
| [Running on HPC](HPC_GUIDE.md) | Setting up and running the free-energy (OpenFE, GROMACS/PMX, OpenMM), PyRosetta and REINVENT4 workflows on a SLURM GPU cluster — environments, job submission, and GPU notes. |
| [Membrane systems for OpenFE](OPENFE_MEMBRANE_INPUT.md) | Everything for membrane free energy: the two input faults behind the step-0 `Potential energy is NaN` crash and why ABFE survives both while RBFE can't; four routes in (ChemFlow builds it, rebuild the water, `alchemforge wrap-pbc`, or assemble from Maestro parts); the automatic clash preflight; and how to read a running job, including the hours of silence that look like a hang. |
| [Configuring the 3D viewer](3D_VIEWER.md) | Setting up the AlchemFold binding-pose viewer — vendoring 3Dmol.js for offline use (`chemflow vendor-3dmol`), enabling WebGL (SwiftShader) on headless HPC nodes, loading a pose, and reading the affinity/pIC50 scores. |
| [Active learning virtual screening](ACTIVE_LEARNING_SCREENING.md) | Screening an ultra-large library (Enamine REAL, 10⁹–10¹⁰) with a Chemprop surrogate + Glide/VSW/Vina docking oracle — `chemflow active-learn` scaffold/seed/run, VSW license & host sizing, UCB acquisition, HPC resumability, and escalating hits to MM-GBSA/FEP. |
| [Compound selection](Compound_Selection.md) | Turning a screened pool into a buy list: `chemflow com_sel hit` and `lead` driven by one YAML — gates for the irreparable (pose confidence, strain, property window, PAINS vs reactive Brenk), a budget spent across four orderings with diversity enforced while filling, the three figures, and how to choose thresholds from your own distributions rather than another target's. |

| [REINVENT4 end to end](REINVENT4.md) | Installing REINVENT4 from Studio (Environments page) or the CLI, choosing and downloading priors, sampling, reinforcement learning with built-in and ChemFlow-model rewards, PROTAC **and bitopic** linker design in PyMOL (desktop and CLI), steering the generator toward a linker length with the pose-aware reward, and exporting top molecules for docking / free-energy work. |

| [REINVENT4 architecture and parameters](REINVENT4_ARCHITECTURE.md) | What REINVENT4 actually is: the encoder–decoder generator, the staged-learning loop, the DAP loss against the frozen prior, the scoring pipeline (scorers / filters / penalties, whole molecule vs linker fragment, transforms, aggregation), and a reference for every parameter. |

> Module-specific READMEs live next to their code under `src/chemflow/...` and `src/alchemforge/`.
