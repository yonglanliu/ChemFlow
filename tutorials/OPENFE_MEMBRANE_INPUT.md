# Membrane systems for OpenFE

---

## **Two Routes**

## Route A — Prepare the System with ChemFlow

* Build a new membrane system. ChemFlow extends OpenMM Modeller’s membrane-building functionality by trimming excess membrane regions in the XY plane, substantially reducing system size. It then applies a defined, multistage relaxation and equilibration protocol to prepare the system for relative binding free energy (RBFE) calculations.
* Use an existing, equilibrated membrane. ChemFlow solvates the protein–membrane system, then performs two stages of relaxation: NVT followed by NPT. The assembled system should be checked for equilibration before RBFE calculations.

### Standalone: the same build + relax from the CLI

The pipeline runs without an RBFE job. Every step takes its config as a **positional
argument**, and each has the same `validate` / `stage` / `run` trio — `validate`
checks the YAML without touching OpenMM, `stage` writes a runner script you can
submit to SLURM, `run` executes it now.

**1. Generate the configs.** Both are fully commented, ready to edit:

```bash
chemflow openmm modeling generate membrane --input-pdb receptor.pdb --ligand ligands.sdf --lipid POPC   # -> membrane_build.yaml

chemflow openmm modeling generate relax                          # -> membrane_relax.yaml

chemflow openmm modeling generate md --system-type membrane      # -> md.yaml (optional)
```

- **`receptor.pdb`** contains the protein and all bound ligands.
- **`ligands.sdf`** contains all ligand structures and serves as the template for generating their force-field parameters.

**2. Build the trimmed bilayer:**

```bash
chemflow openmm modeling build-membrane validate membrane_build.yaml

chemflow openmm modeling build-membrane run      membrane_build.yaml
```

**3. Relax it** — the staged, restrained ladder:

```bash
chemflow openmm modeling relax-membrane validate membrane_relax.yaml

chemflow openmm modeling relax-membrane run      membrane_relax.yaml
```

**Or chain them in one shot**, wiring each step's output into the next. This one
takes flags rather than a positional, and writes both PDB and mmCIF (the mmCIF is
what you hand to OpenFE):

```bash
chemflow openmm modeling assemble validate --build membrane_build.yaml --relax membrane_relax.yaml

chemflow openmm modeling assemble run      --build membrane_build.yaml --relax membrane_relax.yaml
# add --md md.yaml to continue into production MD
```

For a long build on a cluster, `stage` instead of `run` writes the runner script to
submit:

```bash
chemflow openmm modeling build-membrane stage membrane_build.yaml

chemflow openmm modeling relax-membrane stage membrane_relax.yaml
```

### Custom dimensions — a smaller box than `addMembrane` gives

```yaml
# membrane_build.yaml
build:
  lipid_type: POPC          # POPC POPE DLPC DLPE DMPC DOPC DPPC
  scale_factor: 0.6         # XY shrink of the solute while lipids are placed
  x_padding: 1.0            # nm beyond the protein in X, each side
  y_padding: 1.0            # nm, Y
  z_padding: 1.0            # nm, water above/below the bilayer
  membrane_center_z: 0.0  # nm, the bilayer midplane in YOUR frame
  # boxsize: [8.0, 8.0, 10.0]     # nm — set the dimensions explicitly instead
  # box_vectors: [[8,0,0],[0,8,0],[0,0,10]]
```

**`membrane_center_z` is not optional.** The protein must also be OPM-oriented (bilayer normal along Z) if set the value as 0.0.

---

## Route B — fix an existing equilibrated system

### B1 — rebuild the water

1. **Strip bulk water**, keeping a thin shell — e.g. delete waters more than 3 Å from
   the solute. This discards exactly the population carrying the overlaps while
   keeping structural waters near the protein.
2. **Re-solvate and re-ionise:**

   ```bash
   chemflow openmm modeling build-membrane run membrane_build.yaml
   ```
3. **Re-equilibrate with restraints** — NVT then NPT, restraining protein, ligands
   and cofactors, so fresh water packs around a fixed solute without disturbing the
   binding pose:

   ```bash
   chemflow openmm modeling relax-membrane run membrane_relax.yaml
   ```

### B2 — one command: `alchemforge wrap-pbc`

Point it straight at the **`.mae`** if you have one: a Maestro `.mae` carries
explicit bonds *and* the chorus box, so neither `--box…` nor `--guess-bonds` is
needed.

```bash
conda activate alchemforge     # needs openmm; .mae reading also needs $SCHRODINGER

alchemforge wrap-pbc complex.mae complex_wrapped.cif --center protein
```

From a CIF/PDB with no bonds and no box, supply the box and perceive bonds:

```bash
alchemforge wrap-pbc complex.cif complex_wrapped.cif \
    --box-from-cms jobname-out.cms \
    --center protein --guess-bonds
```

**Where the box comes from** — pick one:

- `--box-from-cms jobname-out.cms` — reads the box, tilt included, straight from the
  `.cms` via `$SCHRODINGER/run`. No hand-copied numbers. Easiest.
- `--box9-ang "…"` — the nine chorus-box values yourself (Å, row-major `a,b,c`).
- *nothing* — a `CRYST1`/`_cell` in the input is read automatically. **But** a
  Maestro/Desmond export usually has none, and `CRYST1` cannot store Desmond's
  lab-frame tilt — only the `.cms` has that. For a tilted box use one of the above.

Either `.cms` route rotates the coordinates into the box frame and writes the output
axis-aligned, so your `complex_box_vectors` are just the three edge **lengths**.

Reading Desmond's box directly, if you want to see it:

```bash
$SCHRODINGER/run python3 -c "
from schrodinger.application.desmond.packages import topo
_, cms = topo.read_cms('jobname-out.cms')
print(cms.box)     # 9 numbers, row-major a,b,c (Angstrom)
"
# [122.13, 2.57, -8.64, -2.77, 124.12, -2.21, 9.77, 2.69, 138.76]
```

**Read the printout:**

```
molecules: 71234  (6210 multi-atom, 210337/216337 atoms carry bonds)
rotated coordinates into the box frame (box was tilted 3.6 deg off the axes)
centered 'protein' group (6180 atoms) at the box centre
box (nm):          [12.246, 12.417, 13.913]  <- use these as complex_box_vectors
bonds re-joined:   5417  (molecules that were split across a face)
largest molecule extent (nm): [8.21, 7.94, 9.03]
atoms outside box: before 38.0%  ->  after 0.00%
wrote complex_wrapped.cif
```

- **`bonds re-joined:` > 0** confirms molecules were split across a face.
- **`largest molecule extent` < box on every axis.** If it instead *errors* that a
  molecule is bigger than the box, connectivity is missing — see Troubleshooting.

### B3 — all-Schrödinger

**Center and wrap.** Centering is a lattice-preserving shift, unlike alignment:

```bash
$SCHRODINGER/run trj_center.py jobname-out.cms jobname_trj centered -asl "protein"
```

(GUI: Trajectory panel → settings → Center on ASL `protein`, enable Wrap.) If the
protein straddles the Z boundary afterwards, that still means center on `protein` —
not on the membrane.

**Extract the frame.** `-align-asl ""` is essential; the default aligns each frame
onto the input CMS, which is a rotation and reintroduces the tilt:

```bash
# frame 68 (0-based), no alignment, whole system
$SCHRODINGER/run trj2mae.py centered-out.cms centered_trj frame68 \
    -s 68:69:1 -extract-asl "all" -align-asl ""
#   (GUI player is 1-based: GUI frame 68 == index 67 -> use -s 67:68:1)

$SCHRODINGER/utilities/structconvert frame68*.mae* frame68.cif
```

---

## Route C — assemble from separately exported pieces

For a Maestro system that won't load at all: exported to one PDB, the water
hydrogens are missing or inconsistent, ions and solvent are bookkept differently,
and the combined topology confuses `ProteinMembraneComponent.from_pdb_file`.

**Export the pieces** from Maestro:

- `protein.pdb` — protein only
- `membrane.pdb` — lipids only
- `sol.pdb` — water + ions; **delete the water hydrogens**, export as `sol_noh.pdb`
- `cofactors.sdf` — cofactors (optional)

Cofactors stay an SDF: OpenFE treats them as `SmallMoleculeComponent`s, so they are
**not** merged into the complex PDB. Point `cofactor_sdf` at them separately.

**One command** does the hydrogen repair and the merge:

```bash
conda run -n alchemforge python -m chemflow.fe.openfe.membrane_assembly \
    --protein protein.pdb \
    --membrane membrane.pdb \
    --solvent sol_noh.pdb \
    --output complex.pdb
```

Writes `fixed_sol.pdb` (hydrogens re-added) and `complex.pdb` (merged), keeping the
`CRYST1` box from the inputs when present. Useful flags: `--fixed-solvent PATH`,
`--ph 7.0`, `--solvent-has-hydrogens` (skip PDBFixer).

<details>
<summary>Equivalent by hand</summary>

```bash
pdbfixer sol_noh.pdb --output=fixed_sol.pdb --add-atoms=all
```

```python
from openmm.app import Modeller, PDBFile

protein = PDBFile("protein.pdb")
lipids  = PDBFile("membrane.pdb")
water   = PDBFile("fixed_sol.pdb")

modeller = Modeller(protein.topology, protein.positions)
modeller.add(lipids.topology, lipids.positions)
modeller.add(water.topology, water.positions)

with open("complex.pdb", "w") as f:
    PDBFile.writeFile(modeller.topology, modeller.positions, f)
```

Load with `openmm.app.PDBFile` rather than OpenFE's reader — it avoids OpenFE's
protein-only sanitisation of the lipid and solvent files.

</details>

A system assembled this way has still never been equilibrated as a whole. Run it
through **B1 steps 2–3** before using it for RBFE.

---

## Verify before you submit

**In VMD.** Load the structure, then Extensions → Tk Console:

```tcl
package require pbctools
pbc set {122.46 124.17 139.13 90 90 90} -all   ;# box in ANGSTROM (= complex_box_vectors * 10)
pbc box
```

---

## Point OpenFE at it and regenerate the JSON

```yaml
# rbfe.yaml
protein_pdb: complex_wrapped.cif                 # mmCIF is accepted
membrane_system: true
complex_box_vectors: [12.246, 12.417, 13.913]    # nm; the lengths wrap-pbc printed
cofactor_sdf: cofactors.sdf                      # optional
surface_tension: 0.0                             # bar·nm, tensionless
```

```bash
chemflow openfe rbfe validate rbfe.yaml
chemflow openfe rbfe generate rbfe.yaml   # REBUILDS json/ with the new coordinates
# then resubmit quickrun
```
