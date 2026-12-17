"""The YAML templates: one per engine, each shaped by what that engine needs.

Writing a generic docking schema and hiding the differences would make every
config half empty and every error message vague. These are deliberately
different files — a Vina config talks about a box and exhaustiveness, a Glide
config about a grid archive and a precision, and neither pretends to be the
other. They share only the ``engine:`` key and the ``job_name`` convention,
where everything a run produces goes under ``<workdir>/<job_name>/``.

Each template is commented with the decisions that actually cost people time:
where the box comes from, what exhaustiveness buys, why HTVS is not a cheap
SP, and which parts need a licence or a module load.
"""

from __future__ import annotations

VINA = """\
# ChemFlow docking — AutoDock Vina
#
#   chemflow docking validate {output}
#   vina --config ... (staged by the runner; see the tutorial)
#
# Vina needs a RIGID receptor and a BOX. Everything below lives under
# <workdir>/<job_name>/ so one target can hold many runs without collisions.

engine: vina
job_name: {job_name}
workdir: .

receptor:
  # PDBQT is what Vina reads. ChemFlow converts a PDB for you with Open Babel
  # when you point at one, but a hand-prepared PDBQT (correct protonation,
  # Gasteiger charges, no waters you meant to keep) is always better.
  file: {receptor}
  flexible: null          # optional PDBQT of flexible side chains
  ph: 7.4                 # protonation used when converting a PDB

ligands:
  # SDF, SMILES (.smi) or a folder of PDBQT. 3D is generated with RDKit ETKDG
  # when the input is 2D; a SMILES file therefore costs a conformer step.
  file: {ligands}
  format: auto            # auto | sdf | smi | pdbqt
  max_ligands: 0          # 0 = all

box:
  # Either give the centre and size directly ...
  center: [0.0, 0.0, 0.0]
  size: [22.0, 22.0, 22.0]   # Angstrom; 20-25 covers a typical pocket
  # ... or let the box be derived from a reference ligand already in the site.
  # When this is set, center/size above are ignored and a margin is added.
  autobox_ligand: null
  autobox_margin: 4.0

search:
  scoring: vina           # vina | vinardo | ad4
  exhaustiveness: 8       # sampling effort. 8 is the default; 16-32 for a
                          # final run on a few hundred compounds. Cost is
                          # linear, and the gain flattens quickly.
  num_modes: 9            # poses kept per ligand
  energy_range: 3.0       # kcal/mol below the best pose worth keeping
  min_rmsd: 1.0           # poses closer than this are treated as duplicates
  seed: null              # set an integer to make a run reproducible
  cpu: 8                  # Vina threads per ligand

output:
  dir: results
  poses: poses.sdf        # all kept poses, scores as SD fields
  scores: scores.csv      # one row per pose: ligand_id, mode, affinity, rmsd

slurm:
  # Omit or set enabled: false to run locally.
  enabled: false
  partition: norm
  cpus_per_task: 8
  memory: 16G
  time: "08:00:00"
  array_chunk: 500        # ligands per array task
"""

GLIDE = """\
# ChemFlow docking — Schrodinger Glide
#
#   chemflow docking validate {output}
#
# Glide needs a PREPARED GRID (the .zip that Receptor Grid Generation wrote)
# and a Schrodinger licence. The grid carries the box, the constraints and
# the receptor, so this file mostly says how hard to dock and what to keep.

engine: glide
job_name: {job_name}
workdir: .

grid:
  file: {grid}            # grid .zip from Receptor Grid Generation
  # Constraints are DEFINED IN THE GRID. Name the ones to require here; the
  # names must match what the grid holds (chemflow reads them from the .cons
  # inside the archive, and the desktop lists them as checkboxes).
  constraints: []         # e.g. [HBOND_Gln443, METAL_Zn]
  required_constraints: 0 # how many of the above a pose must satisfy (0 = all)

ligands:
  file: {ligands}         # SDF, MAE or MAEGZ
  prepare: true           # run LigPrep first (ionisation, tautomers, stereo)
  ligprep:
    ph: 7.4
    ph_tolerance: 2.0
    max_stereoisomers: 4
    epik: true            # Epik rather than Ionizer: slower, better pKa

docking:
  precision: SP           # HTVS | SP | XP
                          # HTVS is NOT a cheap SP: it prunes the same funnel
                          # much harder and is meant for triage of millions.
                          # SP for a normal screen, XP for a few thousand.
  poses_per_ligand: 1     # written out; Glide samples far more internally
  amide_mode: penal       # penal | free | fixed
  ring_conformations: flexible
  sample_nitrogen: true
  postdock_minimise: true
  scaling:
    vdw_ligand: 0.80      # soften the ligand vdW radii (Glide default)
    partial_charge_cutoff: 0.15

schrodinger:
  # `module load schrodinger` must put $SCHRODINGER on PATH, or set it here.
  schrodinger_dir: null   # null = use $SCHRODINGER
  module: schrodinger
  host: localhost         # or a queue host from your schrodinger.hosts
  subjobs: 8              # Glide splits the ligand file across these
  njobs_per_subjob: 0     # 0 = let Glide decide
  wait: true

output:
  dir: results
  poses: poses_pv.maegz   # the pose viewer file Glide writes
  sdf: poses.sdf          # converted for the rest of the pipeline
  scores: scores.csv      # docking score, gscore, emodel, per-term energies

slurm:
  enabled: false
  partition: norm
  cpus_per_task: 8
  memory: 32G
  time: "24:00:00"
  # Licences are the real limit here, not cores: count Glide tokens before
  # raising subjobs or the array width.
"""


AUTODOCK_GPU = """\
# ChemFlow docking — AutoDock-GPU
#
#   chemflow docking validate {output}
#
# AutoDock-GPU is the GPU implementation of AUTODOCK 4, not a GPU build of
# Vina: it uses the AD4 scoring function and reads precomputed GRID MAPS that
# autogrid4 writes, one per atom type, referenced by a single .maps.fld file.
# That is the step people miss — there is no box here, because the box was
# fixed when the maps were made.
#
#   receptor PDB --(Meeko mk_prepare_receptor / prepare_gpf)--> .gpf
#   .gpf        --(autogrid4)-----------------------------------> .maps.fld (+ .map)
#   ligand SDF  --(Meeko mk_prepare_ligand)---------------------> .pdbqt
#
# `chemflow install autodock-gpu` builds the engine and installs autogrid4.

engine: autodock-gpu
job_name: {job_name}
workdir: .

maps:
  # The .maps.fld autogrid4 wrote. The .map files must sit beside it.
  fld: {maps}
  # Optional: let ChemFlow run autogrid4 for you when the maps are missing.
  autogrid:
    enabled: false
    receptor_pdb: null     # receptor to derive the .gpf from
    center: [0.0, 0.0, 0.0]
    npts: [60, 60, 60]     # grid POINTS, not Angstrom: 60 x 0.375 = 22.5 A
    spacing: 0.375

ligands:
  file: {ligands}          # SDF / SMILES (converted with Meeko) or a .pdbqt folder
  format: auto
  # AutoDock-GPU does not sample macrocycle ring conformations; Meeko writes
  # them rigid for this engine. Vina 1.2 does handle them, if that matters.
  rigid_macrocycles: true
  max_ligands: 0           # 0 = all

search:
  nrun: 20                 # independent LGA runs per ligand (10-50 typical)
  heuristics: true         # derive the evaluation budget from torsion count
  autostop: true           # stop a run early once the population converges
  population_size: 150
  seed: null

gpu:
  device: 1                # --devnum, 1-based as AutoDock-GPU counts them
  numwi: 64                # work items; must match the binary you built
                           # (autodock_gpu_<numwi>wi). 64 or 128 on modern cards.
  batch: true              # one --filelist for the whole set: far faster than
                           # launching the binary per ligand

output:
  dir: results
  dlg: true                # AutoDock-GPU's native docking log, one per ligand
  sdf: poses.sdf           # converted for the rest of the pipeline
  scores: scores.csv       # ligand_id, run, binding energy (kcal/mol), cluster

slurm:
  enabled: false
  partition: gpu
  gres: "gpu:1"
  cpus_per_task: 4
  memory: 16G
  time: "08:00:00"
"""


def vina(*, job_name: str = "vina_run", receptor: str = "receptor.pdbqt",
         ligands: str = "ligands.sdf", output: str = "vina.yaml") -> str:
    return VINA.format(job_name=job_name, receptor=receptor, ligands=ligands,
                       output=output)


def autodock_gpu(*, job_name: str = "autodock_gpu_run",
                 maps: str = "receptor.maps.fld",
                 ligands: str = "ligands.sdf",
                 output: str = "autodock-gpu.yaml", **_ignored) -> str:
    return AUTODOCK_GPU.format(job_name=job_name, maps=maps, ligands=ligands,
                               output=output)


def glide(*, job_name: str = "glide_sp", grid: str = "grid.zip",
          ligands: str = "ligands.sdf", output: str = "glide.yaml") -> str:
    return GLIDE.format(job_name=job_name, grid=grid, ligands=ligands,
                        output=output)
