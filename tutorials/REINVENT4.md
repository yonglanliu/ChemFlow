# REINVENT4 in ChemFlow — end-to-end tutorial

This tutorial takes you from a clean machine to designed molecules and PROTAC
linkers: install REINVENT4 from ChemFlow Studio, download the models, sample, run
reinforcement learning (including with your own ChemFlow model as the reward),
design linkers, and export the results.

ChemFlow does not import REINVENT4. It writes a REINVENT4 settings file and runs
the `reinvent` program as a separate process, so REINVENT4 lives in its **own conda
environment** (`reinvent`). It pins `torch==2.13.0`, numpy 2, pandas 3 and a very
recent RDKit, which would break the `chemflow` environment if installed there.

```
 Studio → Environments → Install   →  conda env "reinvent"
 download priors (Zenodo)          →  REINVENT4/priors/*.prior
 chemflow generate reinvent run    →  molecules (CSV)
 chemflow generate reinvent export →  top-N SMI / CSV / 3D SDF
        ▼
 alchemfold dock  /  alchemforge rbfe
```

The module reference (every YAML key, troubleshooting table) is
`src/chemflow/generative/reinvent/README.md`. This page is the guided path.

---

## 1. Install REINVENT4

### Option A — from ChemFlow Studio

1. Open ChemFlow Studio and go to **Environments**.
2. On the **REINVENT4 — generative design** card leave the env name as `reinvent`.
3. Click **Preview commands** first. The Activity console prints what will run:

   ```
   git clone --depth 1 https://github.com/MolecularAI/REINVENT4.git <ChemFlow>/REINVENT4
   mamba create -y -n reinvent -c conda-forge python=3.11
   mamba run -n reinvent pip install -U setuptools wheel
   mamba run -n reinvent pip install -e <ChemFlow>/REINVENT4 --no-build-isolation
   mamba run -n reinvent pip install scipy
   ```

   The clone step appears only when there is no `REINVENT4/` folder yet. `mamba`
   may show as a full path; that is expected when Studio was started from the Dock
   or Finder.
4. Click **Install**, then **Check**. Check prints the detected `reinvent`
   executable; if it prints just `reinvent`, nothing was found.

Requirements: `git`, network access to GitHub and PyPI, and a few GB of disk (the
torch wheel is large). Set `CHEMFLOW_REINVENT4_DIR` to clone somewhere other than
`<ChemFlow>/REINVENT4`.

### Option B — command line

```bash
conda activate chemflow
chemflow install reinvent --dry-run     # preview
chemflow install reinvent               # run
chemflow install reinvent status
```

Useful flags: `--env NAME`, `--reinvent-src /path/to/REINVENT4` (use an existing
clone), `--tool conda|mamba`, `--build-isolation`.

### Option C — by hand

```bash
conda create -n reinvent python=3.11 -y && conda activate reinvent
git clone --depth 1 https://github.com/MolecularAI/REINVENT4.git
cd REINVENT4 && pip install -U setuptools wheel
pip install -e . --no-build-isolation && pip install scipy
which reinvent     # remember this path
```

On macOS, if `pip` fails with `AssertionError ... distutils/core.py`, prefix the
install with `SETUPTOOLS_USE_DISTUTILS=stdlib` (the Studio installer already does).
Upstream also supports `uv sync` if pip gives you trouble.

---

## 2. Download the priors

A *prior* is a pretrained generative model. They are not in the git repository;
download them from Zenodo ([https://doi.org/10.5281/zenodo.15641296](https://doi.org/10.5281/zenodo.15641296)) into
`REINVENT4/priors/`. Only download what you use.

| Prior                                                           | ChemFlow `model:` | Use                                                      |
| --------------------------------------------------------------- | ------------------- | -------------------------------------------------------- |
| `reinvent_pubchem.prior` (23.5 MB)                            | `reinvent`        | De novo design from scratch; the file for Tutorials 1–3 |
| `libinvent.prior`                                             | `libinvent`       | Add R-groups to a scaffold with attachment points        |
| `libinvent_transformer_pubchem.prior`                         | `libinvent`       | Transformer version of the above (PubChem)               |
| `linkinvent.prior`                                            | `linkinvent`      | Link two fragments (**PROTAC linkers**)            |
| `linkinvent_transformer_pubchem.prior`                        | `linkinvent`      | Transformer version of the above (PubChem)               |
| `pepinvent.prior`                                             | `pepinvent`       | Peptides, including non-natural residues                 |
| `pubchem_ecfp4_with_count_with_rank_reinvent4_dict_voc.prior` | `mol2mol`         | Optimise an existing molecule (see the module README)    |

For this tutorial you need `reinvent_pubchem.prior` and `linkinvent.prior`.
Verify a download with `md5 <file>` against the checksum on the Zenodo page.

---

## 3. Sample molecules (smoke test)

Sampling needs no score and runs on a CPU in seconds. Create `sample.yaml`:

```yaml
model: reinvent
run_type: sampling
reinvent_command: <conda-prefix>/envs/reinvent/bin/reinvent
out_dir: reinvent_output
device: cpu
seed: 42
prior_file: <ChemFlow>/REINVENT4/priors/reinvent_pubchem.prior
num_smiles: 100
unique_molecules: true
randomize_smiles: true
```

Use full paths for `reinvent_command` and `prior_file`. A commented starting file
comes from
`chemflow generate reinvent generate --model reinvent --run-type sampling -o sample.yaml`.

```bash
conda activate chemflow
chemflow generate reinvent validate sample.yaml
chemflow generate reinvent run sample.yaml --dry-run    # shows the TOML and command
chemflow generate reinvent run sample.yaml
```

`reinvent_output/sampling.csv` holds `SMILES`, `SMILES_state`, `NLL`. Expect about
96 valid molecules out of 100. If anything looks wrong, read
`reinvent_output/reinvent.log`. An `invalid hash` message there is harmless.

---

## 4. Reinforcement learning with a built-in score

RL trains a copy of the model (the *agent*) toward molecules that score well; the
prior and a diversity filter keep them realistic and varied. `rl_qed.yaml`:

```yaml
model: reinvent
run_type: staged_learning
reinvent_command: <conda-prefix>/envs/reinvent/bin/reinvent
out_dir: reinvent_rl_output
device: cpu                    # cuda:0 on an NVIDIA GPU; much faster
seed: 42
prior_file: <ChemFlow>/REINVENT4/priors/reinvent_pubchem.prior
batch_size: 64
stages:
  - chkpt_file: stage1.chkpt
    termination: simple
    max_score: 0.95
    min_steps: 10
    max_steps: 30              # a test; use 200+ for a real run
    scoring:
      type: geometric_mean
      components:
        - {name: QED, weight: 1.0}
```

```bash
chemflow generate reinvent validate rl_qed.yaml
chemflow generate reinvent run rl_qed.yaml
```

Watch the average score climb in the terminal or `reinvent.log`. If it stalls, run
more steps or check that your transform does not flatten the reward. Other
built-in components (`MolecularWeight`, `SlogP`, `TPSA`, `custom_alerts`, …) are
listed in `REINVENT4/configs/SCORING.md`. A *transform* maps a raw value onto a
0–1 score:

```yaml
- name: MolecularWeight
  weight: 0.5
  transform: {type: double_sigmoid, low: 200, high: 500,
              coef_div: 500.0, coef_si: 20.0, coef_se: 20.0}
```

---

## 5. Use your own ChemFlow model as the reward

Any model trained in ChemFlow can score the generated molecules, so RL optimises
your property (predicted logD, a classifier probability, …). Add to the RL config:

```yaml
chemflow_scorers:
  - name: logD
    model: /path/to/trained_model.pkl
    column: prediction              # or prob_class_1 for a classifier
    weight: 1.0
    python: <conda-prefix>/envs/chemflow/bin/python
    transform: {type: double_sigmoid, low: 1.0, high: 3.0,
                coef_div: 3.0, coef_si: 10.0, coef_se: 10.0}
```

`python:` must be an interpreter that can `import chemflow` (REINVENT4 itself runs
in the `reinvent` env). Always set a `transform`; without one, an extreme value such
as logD 8 would be rewarded as "better". Several scorers can be combined, each with
its own weight, and with `geometric_mean` a near-zero score on any one drags the
total down. Test the scorer alone first:

```bash
echo "CCO" | python -m chemflow.generative.reinvent.scorer --model model.pkl
```

It should print one line of JSON. This path is unit-tested but has not been run
end to end against a real RL job, so start with a short `max_steps`.

---

## 6. Design PROTAC and bitopic linkers

Pick one attachment atom on each ligand and let LinkInvent propose linkers between
them. Each linker comes back with scores. You need `linkinvent.prior`.

<p align="center">
  <img src="../assets/images/linker_pose_reward.svg" alt="Pose-aware linker design — the geometry the reward measures, scoring one molecule, the staged-learning loop, and what happens after steering" width="1000">
</p>

The geometry term superimposes each linker conformer onto **four** reference points rather
than two. Two points would test only whether the linker is the right *length*; a linker of
the right length leaving in the wrong direction would score perfectly. The extra pair fixes
both exit directions as well:

<p align="center">
  <img src="../assets/images/pose_reward_four_points.svg" alt="The four reference points: L1ref and L2ref where the linker's end atoms belong, H1ref and H2ref where the fragment's placeholder hydrogens belong, and why two points would not test direction" width="1000">
</p>

Set **Design type** first, because it changes the defaults for everything below:

* **PROTAC** — the two warheads bind *different* proteins. Linkers are long and
  flexible, and the 3D fit needs both warheads in one coordinate frame (a
  ternary-complex model) or it is skipped.
* **Bitopic inhibitor** — both pharmacophores bind the *same* protein, docked into one
  receptor. The attachment atoms sit at a fixed, usually short distance, the linker
  must thread the protein surface, and the fit uses more conformers with a looser
  pose match because docked poses are less exact than a crystal.

### In ChemFlow Studio

1. Open **PROTAC linker** in the sidebar.
2. Quick check: press **Try Example**. It loads two example warheads (pomalidomide
   and a simple aryl binder) with attachment atoms already picked, so you only need
   to supply the prior.
3. For your own molecules: **Load File…** (SDF/MOL/MOL2/PDB/SMI) or paste a SMILES
   and **Add SMILES**. Everything you load is sent to a live **PyMOL** session
   (started automatically; or press **Open / connect PyMOL**). If PyMOL is not
   installed, use the Environments page or `chemflow install pymol`.
4. In PyMOL, **left-click one atom on each warhead** (ligand atoms only; the atom
   must carry a hydrogen). The page picks the click up within a second, shows it as
   a sphere (yellow for A, magenta for B), colours that warhead's carbons (green
   for A, blue for B) and fills in the Role and Atom columns. Clicking two atoms on
   two different ligands before the page polls works too. If the auto-pick checkbox
   is off, click, then press **Use PyMOL selection now**.
5. In the right-hand panel set **REINVENT4 executable** (the `reinvent` path from
   section 1) and **linkinvent.prior**. Both can also come from the environment
   variables `REINVENT_COMMAND` and `LINKINVENT_PRIOR`.
6. Choose **Linker source**: *LinkInvent (de novo generation)* or *Linker library*
   (search a bifunctional-linker file such as Enamine). Set the number of linkers,
   the linker length range in bonds, and **3D fit top**.
7. Press **Generate Linkers**. Progress streams to the Activity console and the
   results appear in a table; select a row to load that PROTAC into PyMOL as the
   object `cfl_pose`, next to the proteins and warheads.

### From the command line

```bash
# list RDKit atom indices for each ligand
chemflow generate reinvent linker --head1-file target.sdf --head2-file e3.sdf --list-atoms

chemflow generate reinvent linker \
    --head1-file target_pose.sdf --atom1 14 \
    --head2-file e3_pose.sdf     --atom2 9 \
    --protein ternary_complex.pdb \
    --prior <ChemFlow>/REINVENT4/priors/linkinvent.prior \
    --reinvent-command <conda-prefix>/envs/reinvent/bin/reinvent \
    --num 200 --fit-top 50 -o linker_design
```

Use `--head1-smiles/--head2-smiles` for a 2D-only design, `--dry-run` to only write
the LinkInvent input line, and `--model NAME=PATH[:COLUMN]` (repeatable) to score
each complete PROTAC with a ChemFlow model.

### Reading the scores (`linker_design/linkers.csv`)

| Group           | Columns                                                   |
| --------------- | --------------------------------------------------------- |
| Linker          | length in bonds, heavy atoms, rotatable bonds, rings      |
| Whole PROTAC    | MW, cLogP, TPSA, HBD, HBA, rotatable bonds, QED, SA score |
| ChemFlow models | one column per `--model`                                |
| 3D pocket fit   | pose match, clashes, closest contact, strain              |

The 3D fit keeps both ligands at their input poses, builds conformers of the whole
PROTAC, superimposes them back, relaxes the linker with the ligands fixed, then
counts linker–protein contacts closer than 3 Å. It removes linkers that are too
short, too rigid or clash with the protein; it does not predict binding or
degradation. The fit is only meaningful when both ligands share one coordinate
frame (for example from a ternary complex). If you have two separate structures,
add `--separate-frames`; the fit is skipped but exit vectors are still checked.

### Getting the length you need (steering)

LinkInvent has **no length argument** — it samples linkers of whatever length its prior
favours, and a window can only filter afterwards. The page therefore offers two generation
modes, and the order in which to try them matters.

**Direct sampling** (the first mode) asks the model for molecules and keeps the ones that fit.
It is fast, the model is unchanged, and the yield is whatever the prior already produces. The
gap read-out gives you a window from the distance between your attachment atoms; if that
window sits in the tail of what the prior makes, this is the whole answer. Tick **Keep
resampling with new seeds until N linkers fit** so a rare window stops being a lottery on one
draw, and watch the per-round lines — if every one reads `0 in the window`, sampling will not
get there.

**Steered learning (RL)** trains the model toward the window first, then samples from it.
Choosing it reveals the steering parameters; in direct-sampling mode they stay hidden, because
RL knobs that cannot do anything are worse than no knobs. With 3D poses loaded it also uses
the pose-aware reward in the figure above: does a conformer of this linker reach from one
attachment point to the other with the right exit vectors, and does it avoid the protein. A
pre-flight probe samples the prior first and refuses in a minute if the window is nowhere near
reachable, rather than after an hour of training.

Library search never steers — there is no model to train — so the mode selector is disabled
and says so.

> **The trap, learned the hard way.** The reward also offers drug-likeness (QED, SA score) and
> rigidity guards. They exist to give the agent a gradient while the pose terms are still near
> zero — but they reward *small, simple, rigid* molecules, which is the opposite of a long
> linker. In one real case (rapamycin + a kinase inhibitor, 22.7 Å apart, needing ~20–30 bonds)
> those guards were the only live terms and the agent dutifully made linkers *shorter*: median
> 7 → 5 bonds. With them removed and the length term given full weight, the same run produced a
> median of 25 bonds with 456 of 463 linkers inside the window. The page now drops them
> automatically for targets of 12+ bonds and says so in the console. **If you add a reward term
> of your own, check it does not oppose your objective.**

Two diagnostics worth knowing. The console prints a per-term reward summary after training and
flags any term whose mean is below 0.01 as `DEAD` — a term contributing no gradient. And if the
total score never rises, open `linker_design/steer/staged_learning_1.csv` and look at the
per-component columns: a stalled run almost always has one term pinned at zero.

### Scoring molecules you already have

You do not have to generate to use the scoring and the pocket fit. Point `--molecules` at a
`.smi` or `.csv` of **complete** molecules — warhead, linker, warhead — and the whole pipeline
runs on them with no generation step:

```bash
chemflow generate reinvent linker \
    --head1-file ligand.sdf --atom1 2 \
    --head2-file rap.sdf    --atom2 13 \
    --protein protein.pdb \
    --molecules my_150_designs.smi \
    --fit-top 50 --job-name remap
```

It locates both warheads inside each molecule, deletes them to recover the linker, and from
there everything is identical to a generated run: linker length and ring counts, the
properties, the 3D pocket fit against your poses, the ranked CSV and the cumulative SDF.

The one requirement is that the molecules really were built from **these two warheads** — the
same atoms you picked. Anything that does not contain both is skipped and counted, so a
message like `12 of 150 molecules do not contain both warheads` means you have the wrong pair
loaded, not that the molecules are bad.

This is the quickest way to re-fit a previous run after changing a fit setting: feed it
`results/protacs.smi` and nothing is regenerated.

### Where the files go

Set a **Job name** (or `--job-name` on the CLI) and everything that job produces lands under
`<working folder>/<job name>/`:

```
<workdir>/<job_name>/
    inputs/        head1.sdf, head2.sdf, protein*.pdb, warheads.smi
    scripts/       <job_name>.sh                  (when submitted to SLURM)
    results/       linkers.csv, protacs.smi, sampled_linkers.sdf, protac_poses.sdf
    steer/         the RL run: its TOML, checkpoint, per-step CSV, tb_logs
    sampling.csv, reinvent.log, reinvent_sampling.toml
```

One folder holds the whole job — what went in, what was submitted, what came out — so a
campaign is a set of sibling folders rather than one directory of mixed files. The job name is
also the SLURM `--job-name`, and the page shows the resolved path beside the field as you type.

Names are sanitised to something safe as both a folder and a SLURM name, so `my run/v2` becomes
`my_run_v2`. Pointing the working folder straight at an existing job folder does not nest it
twice. `-o/--out-dir` still overrides the folder explicitly when you want it somewhere else,
and with no job name at all the historical `linker_design/` is used.

### One cumulative SDF per campaign

Every run appends its molecules to `results/sampled_linkers.sdf` automatically — sampling
rounds, re-runs, steered and unsteered, library searches. The file is the running record of
everything generated for this target, rather than something you assemble from per-run folders
by hand.

Molecules already in the file (matched on the assembled SMILES) are skipped, so re-running or
resuming never duplicates. Each record carries the id as its title plus `protac_smiles`,
`linker_smiles`, `warheads`, `nll`, every score, which prior or library it came from, and a
timestamp.

Point it elsewhere with `--sdf other.sdf`, or pass `--sdf ''` to switch it off. The dedup
reads the SDF itself rather than a sidecar index, so deleting a molecule from the file by hand
means the next run writes it again.

### Sampling protocols for the 3D fit

The fit tests 3D conformers against the two warhead poses, and there is more than one way to
produce them. `--sampling` on the CLI, a dropdown on the desktop. Three of the names follow
Schrödinger's degrader-sampling menu, since that is the vocabulary most people arrive with.

| `--sampling` | what it does | use it when |
|---|---|---|
| `etkdg` (default) | distance geometry builds the whole molecule with both warheads pinned, then MMFF minimises with those atoms fixed | ordinary cases; it is the fastest |
| `ccd` | holds both ligands at their input poses and samples **only** the linker, closing it onto ligand 2 by cyclic coordinate descent | both poses are experimental and the linker is the only unknown |
| `mcmm` | as `ccd`, but as a Monte Carlo walk between energy minima rather than independent attempts | you want the low-strain conformation, not just any closure |
| `presampled` | scores conformers you generated elsewhere | you have MacroModel, OMEGA, CREST or an MD trajectory |

**`etkdg`** is Schrödinger's CONFGEN_RDKIT. It invents the entire molecule at once from a
matrix of distance bounds. Fast and right for most work, but with ~130 of a ~150-atom
conjugate pinned the bounds become over-determined, the smoothing fails, and it returns
*nothing*. That reads like "the linker doesn't fit" and isn't.

**`ccd`** treats the problem as what it actually is: loop closure, not conformer generation.
Both anchors are facts; only the chain between them is unknown. Each attempt randomises every
linker torsion, places ligand 1 exactly on its pose (which carries the molecule into the
protein's frame), then turns the linker's torsions one at a time — each to the angle that
best moves ligand 2 towards its reference. That angle has a closed form, so there is no
search and a few passes decide it. The attempt succeeds if ligand 2 lands within the pose
tolerance. From Canutescu & Dunbrack (2003), where the problem is identical: protein backbone
fixed at both ends, sample the loop between.

<p align="center">
  <img src="../assets/images/linker_closure_ccd.svg" alt="One CCD closure — randomise the linker torsions, place ligand 1 exactly, close onto ligand 2; the closed-form rotation angle; what a run of N attempts produces" width="1000">
</p>

**`mcmm`** is Monte Carlo Multiple Minimum with closure. Plain MCMM cannot do this — with both
ligands fixed the molecule is effectively a macrocycle, and random torsion changes scatter the
far end over tens of Ångström. MacroModel handles macrocycles by breaking a ring-closure bond,
perturbing freely, and discarding samples that fail to reconnect; this does the same, using
CCD as the reconnection step and **rejecting any move that fails to close**. Because every
surviving structure is geometrically valid by construction, the Metropolis test is free to
judge *energy* — which is what makes it a search for favourable conformations rather than a
chase after a distance. Only distinct minima are kept, judged on both energy and linker RMSD.

**`presampled`** hands the hard part to a tool that is better at it. Write your conformers to
one SDF; molecules are matched by canonical SMILES, so names and atom ordering need not agree,
and one file can hold many conformers of many molecules in any order. The geometry is used
**as given** — not re-minimised — because re-minimising would replace the conformers you asked
to have scored. With `--conformers` and no `--molecules`, the SDF also supplies the molecule
list.

```bash
chemflow generate reinvent linker \
    --head1-file ligand.sdf --head2-file rap.sdf --protein protein.pdb \
    --molecules my_designs.smi \
    --sampling ccd --n-confs 200 \
    --job-name ccd_fit
```

#### Where the ligands end up: `--warheads`

`fixed` (the default) sets each warhead's atoms to its input coordinates exactly and holds
them as fixed points while the force field relaxes only the linker. `superimposed` instead
fits the whole molecule rigidly to both poses at once.

<p align="center">
  <img src="../assets/images/warhead_placement.svg" alt="--warheads: superimposed splits the error between both ligands, fixed pins them exactly and lets the linker absorb the difference" width="1000">
</p>

The difference matters more than it sounds. A single rigid transform cannot satisfy both
warheads unless the conformer's internal geometry already matches the separation and
orientation of the two sites — so it finds the least-squares compromise and **splits the
error between them**. Two ligands that were each correct in their own pocket both drift. That
is the right behaviour only if you do not trust the input poses.

You cannot have both: the molecule is one connected object, so either the warheads move or the
linker does. `fixed` chooses the linker.

In `fixed` mode `fit_pose_rmsd` keeps its meaning as the reach *before* pinning — how close
the conformer got on its own. A record with perfect-looking warheads and a large
`fit_pose_rmsd` was stretched into place, is flagged `near miss`, and should be judged on
`fit_strain`.

#### How hard to search

| flag | meaning |
|---|---|
| `--n-confs N` | conformers per molecule. With `ccd` this is the number of independent closure attempts, so it is the knob that decides coverage of the linker's conformational space. |
| `--mc-steps N` | Monte Carlo steps per molecule for `mcmm`. Each step is a perturbation, a closure and a minimisation, so cost is linear in it. |
| `--ccd-probe N` | with `ccd`, abandon a molecule after N attempts if none has closed **and** the best is still far outside tolerance. Default 10. |
| `--fit-top N` | how many *molecules* are fitted at all, best model likelihood first. Independent of the three above. |

`--n-confs` and `--fit-top` are the two most often confused. `--fit-top 20 --n-confs 200` is
twenty molecules, two hundred attempts each: breadth across the library, depth per compound.

`--ccd-probe` exists because a linker that cannot span the gap misses by a wide margin on
every attempt, so the remaining budget is wasted on it. Both conditions are required before
giving up: a linker landing just outside tolerance is one lucky start from succeeding, and
discarding those would be exactly the wrong economy. **Set `--ccd-probe` equal to `--n-confs`
to switch the early stop off**, which is worth doing while you are still establishing whether
a protocol works on your system.

#### Is the linker long enough?

Two checks answer this, and they catch different things.

Before any sampling, a chain of *n* bonds cannot span more than about 1.6 Å per bond even
fully extended. If your attachment atoms are further apart than that, the linker is rejected
with the arithmetic rather than after 200 failed closures. But that bound is generous — no
real chain is fully extended — so a 15-bond linker nominally reaches 28 Å, passes, and then
fails every closure.

So the run also reports where closures actually start working:

```
closure by linker length (bonds: closed/tried)
  18: 0/4  21: 0/6  24: 3/5  27: 4/4
every linker of 24 bonds or more closed and every shorter one failed:
this is a LENGTH problem, so widen the window rather than sampling harder.
```

That verdict appears only on a clean break. Failures scattered across all lengths get a
different message, because then reach is not what is deciding and widening the window would
waste your time. Note that `clashes` counts as **closed** here: reaching both poses and then
bumping the protein is not a length failure.

When the table does point at length, the fix is in generation rather than in the fit — raise
the length window, or search a library of long linkers such as PEGs. Steering cannot invent
length it was never sampling.

### Which file has the pose

Two SDFs come out of a run and they are not interchangeable:

| file | coordinates | use it for |
|---|---|---|
| `results/protac_poses.sdf` | the **protein frame** — the warheads sit exactly on the poses you supplied | opening next to the receptor, measuring, minimising, docking downstream |
| `results/sampled_linkers.sdf` | the campaign record | chemistry: SMILES, scores, provenance, what has been generated so far |

A molecule only gets 3D coordinates if the 3D fit produced a conformer that could be
superimposed on both warheads. That superposition is what puts it in the protein's frame.
A conformer generated without it is a perfectly valid molecule in an **arbitrary** frame —
load it next to the receptor and it floats somewhere in space, or collapses into it. So
`sampled_linkers.sdf` only ever writes real in-frame coordinates (`posed_3d = yes`); anything
unfitted goes in as a flat depiction marked `posed_3d = no` rather than a 3D structure that
looks placed and is not.

`protac_poses.sdf` is deliberately permissive: it includes near-misses as well as accepted
fits, because a linker whose warheads land 1.4 Å off is often worth minimising rather than
discarding. Every record carries `fit_status` and `fit_pose_rmsd` (the warhead RMSD of the
written conformer, in Å), plus `fit_clashes` and `fit_strain`, so filter in your viewer:
`fit_status = ok` for clean fits, or sort on `fit_pose_rmsd` to see how far the rest missed.

### Running it on HPC (SLURM)

Steering is hours of GPU work and a large 3D fit is hours of CPU, so neither belongs on a
login node. Add `--submit` to the command you would have run anyway:

```bash
chemflow generate reinvent linker \
    --head1-file ligand.sdf --atom1 2 \
    --head2-file rap.sdf    --atom2 13 \
    --protein protein.pdb \
    --prior priors/linkinvent.prior \
    --reinvent-command <conda-prefix>/envs/reinvent/bin/reinvent \
    --min-length 20 --max-length 30 \
    --num 500 --want-in-window 50 --fit-top 50 \
    -o linker_design \
    --submit --hpc-preset linker-gpu --job-name rapa_linker
```

That writes `linker_design/rapa_linker.sh` and queues it. The script re-runs the *same*
command on the compute node with the submit flags removed, so there is no second code path
that can drift from the interactive one. Use `--dry-run-submit` to see the script without
queueing it, and `--list-hpc-presets` to see what is available:

| Preset | For |
|---|---|
| `linker-gpu` | steering + sampling + fit — the default |
| `linker-gpu-a100` | same, with the card pinned |
| `linker-cpu` | no steering: sampling from a prior or a saved `.chkpt`, plus the fit |
| `linker-fit-heavy` | a large `--fit-top`, or very flexible linkers |
| `linker-long-steer` | a target far from the prior: two days of RL |
| `linker-smoke` | prove the wiring cheaply |

Any field can be overridden per run with `--cpus`, `--mem`, `--walltime`, `--gpus`,
`--gpu-type`, `--partition`, `--account` and `--conda-env`. Site-wide defaults belong in
`env/hpc.yaml` under a `linker:` section, which is also where a `conda_init` path goes if
`conda` is not already on the PATH of a batch job.

Submission checks the allocation against the run and prints what will bite, before queueing:
steering requested with no GPU, a GPU sitting idle because there is no steering, a big
`--fit-top` on few cores, or a walltime too short to finish a training run. These are notes,
not refusals — the job still goes in.

There is no array here and nothing to cap: the workflow is one blocking driver, so it is a
single long job.

**From the desktop.** The page has a **Host** selector with its own options for each target.

*localhost* exposes **Device** (`cpu` / `cuda:0` / `mps`) and **CPU threads for the 3D fit** —
0 means every core, which is what you want on your own machine and impolite on a shared login
node.

*HPC (SLURM)* swaps in the allocation: a **preset**, a **job name**, and editable
**Partition · CPUs · Mem · Walltime · GPUs · GPU type · Conda env · Account**. Choosing a
preset refills those fields; editing them afterwards overrides that preset for this run only,
and **Reset to preset** puts them back. The fields are sent as an override rather than a
replacement, so anything the form does not show — `lscratch`, `modules`, `conda_init` from
`env/hpc.yaml` — still comes from the preset. The CPU count is also passed as `--fit-threads`
so the 3D fit uses the cores you asked for rather than every core on the node.

**Generate Linkers** becomes **Submit to HPC**. The page writes both warheads and any protein
into `linker_design/hpc_inputs/`, builds the equivalent command from exactly the settings on
screen, renders the script and submits it, echoing the allocation and any warnings to the
Activity console. Tick **Write script only** when the machine running Studio is not a login
node, then copy the script across and `sbatch` it yourself.

Submitting needs 3D coordinates for both warheads. A ligand built from a SMILES has no
coordinates to write, and the job would read it back with meaningless zeros — so the page
refuses rather than producing a run whose poses are nonsense.

### Start from a PDB complex




```bash
chemflow generate reinvent prepare --pdb 5T35 --list
chemflow generate reinvent prepare --pdb 5T35 \
    --ligand <RESNAME1>:<CHAIN> --ligand <RESNAME2>:<CHAIN> -o complex_prep
```

This writes `complex_prep/protein.pdb` and one SDF per ligand. Check the extracted
ligands, since PDB files carry no bond orders. A PROTAC that is one residue must be
split at the linker first (for example in PyMOL).

---

## 7. Export and hand off

```bash
chemflow generate reinvent export reinvent_rl_output/staged_learning_1.csv \
    --top 100 --min-score 0.6 --sdf -o results/top_molecules
```

This writes `top_molecules.smi`, `top_molecules.csv` (`id,smiles,score`) and, with
`--sdf`, a 3D SDF (RDKit embedding plus MMFF). IDs run `gen0001`, `gen0002`, … in
score order. The 3D structures are ligand-only starting points; `UFFTYPER`
warnings mean one molecule fell back to a simpler force field, so inspect it.

Next steps: dock with `alchemfold dock ...`, or run free-energy work with
`alchemforge rbfe ...`.

---

## 8. Troubleshooting

| Symptom                                                   | Fix                                                                                                                                     |
| --------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| Install: "neither mamba nor conda found"                  | Install Miniforge, or run Studio from a terminal where `conda` works. Studio also checks the usual install folders and `$CONDA_EXE` |
| Install: "REINVENT4 source not found" / clone fails       | Check `git` and network; or clone yourself and pass `--reinvent-src`                                                                |
| `distutils/core.py` assertion                           | Run with `SETUPTOOLS_USE_DISTUTILS=stdlib`                                                                                            |
| `REINVENT4 executable not found: 'reinvent'`            | Set `reinvent_command` to the path from `which reinvent` in the `reinvent` env, or run **Check**                            |
| `ModuleNotFoundError: scipy`                            | `conda activate reinvent && pip install scipy`                                                                                        |
| `prior_file not found`                                  | Download the prior (section 2) and use a full path                                                                                      |
| `model 'X' requires smiles_file`                        | Add `smiles_file:` for libinvent, linkinvent, mol2mol, pepinvent                                                                      |
| "exited without an error code but produced no result CSV" | REINVENT4 logged an error and stopped; read `<out_dir>/reinvent.log`                                                                  |
| `chemflow: command not found`                           | You are in the `reinvent` env; `conda activate chemflow`                                                                            |
| RL score does not improve                                 | More steps, relax `max_score`, or fix the transform                                                                                   |

If an install fails, the first error line in the Activity console is what to look
at. The usual suspects are a network error on the torch download, or a missing
`git`.

> **Status.** Only the de novo `reinvent` model has been run end to end. The
> libinvent, linkinvent, mol2mol and pepinvent settings and the ChemFlow-scorer
> reward path are tested at the settings level, so treat your first run of each as
> a test.
