# Compound selection

Choosing which compounds to buy or to progress, from a screened pool. This is
the last step of a virtual screen and the first step of real chemistry, so it
is worth doing deliberately: the list written here is the one the project
spends money and months on.

The module covers both ends of that decision with one engine and one
configuration file:

| command                   | the question it answers                             |
| ------------------------- | --------------------------------------------------- |
| `chemflow com_sel hit`  | after a screen, which compounds do we buy and test? |
| `chemflow com_sel lead` | from the confirmed hits, which do we progress?      |

**Hit selection** combines hard-constraint filtering with multi-parameter
ranking while keeping the list chemically diverse. **Lead selection** runs the
same machinery with lead-like numbers — a tighter window, no fragments, more
of the budget where two scoring methods agree, and a stricter diversity rule.
They differ in numbers, not in machinery, and every number lives in the YAML.

Where it sits in the pipeline:

```
docking (Glide / Boltz2 /Chai-1/ DiffDock-L / GNINA / Vina)
   └─ chemflow strain            measure pose strain        → strain.sdf
       └─ chemflow properties    RDKit properties + alerts  → annotated.sdf
           └─ chemflow com_sel hit|lead   gates, tiers, diversity → the list
```

Each earlier step only annotates. Only `com_sel` removes anything — a
threshold is a decision about a particular pool, and the decisions belong in
one place where they are recorded together and counted.

---

## Prerequisites

- The **chemflow** conda env (RDKit; matplotlib for the figures). See `INSTALL.md`.
- An SDF of **docked poses**, or a CSV/TSV with a SMILES column.
- Ideally annotated first — the richer the input, the more the gates can do:
  - `chemflow strain poses.sdf --out strain.sdf` → `strain_local_kcal`
  - `chemflow properties strain.sdf --csv props.csv --out annotated.sdf` →
    MW, cLogP, TPSA, HBD/HBA, QED, Murcko scaffold, PAINS and Brenk alerts
  - GNINA rescoring adds `CNNscore`, `CNNaffinity`, `CNN_VS`, `CNNvariance`
- Nothing is mandatory: a gate whose column is missing is simply not applied,
  and a tier whose metric is missing can be re-pointed in the config.

---

## 1. Quick start

```bash
# a configuration you can read and edit
chemflow com_sel generate --mode hit -o hit.yaml

# point it at your poses and run
chemflow com_sel hit --config hit.yaml --poses annotated.sdf

# or skip the file for a one-off
chemflow com_sel hit --poses annotated.sdf -n 200 --figures
```

The run says what it read, what each gate removed, how the budget was spent
and where everything went:

```
44,143 records read from annotated.sdf
  38,483 compounds after keeping the best pose of each
  gates removed:
     29,000  CNNscore
      2,063  strain
        ...
4,455 eligible compounds -> picking 200
  potency         80 of 80
  consensus       60 of 60
  efficiency      30 of 30
  series          30 of 30
  total          200        (193 scaffolds)
```

Everything lands in `output.dir`:

| file                                                          | what it is                                           |
| ------------------------------------------------------------- | ---------------------------------------------------- |
| `selected.csv`                                              | the list, best first, with every score and property  |
| `selected.sdf`                                              | the same compounds as poses, tagged `selected_for` |
| `all_compounds.csv`                                         | every compound considered, with its gate verdict     |
| `report.txt`                                                | the summary above, as text                           |
| `config.used.yaml`                                          | exactly what ran, so the result is reproducible      |
| `distributions.png`, `panels.png`, `chemical_space.png` | when `figures.enabled`                             |

---

## 2. The configuration file

`chemflow com_sel generate` writes it with comments. Five sections.

### input

```yaml
input:
  poses: annotated.sdf        # SDF of docked poses, or a CSV/TSV with SMILES
  smiles_column: null         # tables only; guessed when omitted
  best_pose_per_compound: true
  rank_poses_by: cnn_vs       # which pose of a compound to keep
```

Docking output routinely holds several poses per ligand — one real file here
had thirteen for a single compound. Left alone, the top of a ranking fills
with one molecule wearing different hats and the list is shorter than it
looks, so the engine collapses to one row per compound first. `rank_poses_by`
knows that `docking_score` and `strain` are better when lower and everything
else when higher.

### gates

```yaml
gates:
  min_cnnscore: 0.8
  max_cnnvariance: 1.0
  max_docking_score: null     # null = not checked
  max_strain: 5.0
  max_mw: 500.0
  max_clogp: 5.0
  max_tpsa: 120.0
  max_hbd: null
  min_qed: null
  drop_pains: true
  drop_reactive: true         # the reactive Brenk class only
  drop_brenk: false           # every Brenk match (strict)
```

**A gate is for the irreparable**: a pose you cannot believe, impossible
strain, a reactive group, a property far outside what the project can carry.
Potency, size and lipophilicity are optimisable, so they belong in the
ranking — gate them and you throw away compounds a chemist would have fixed
in one round.

**PAINS and Brenk are different claims.** PAINS is empirical: substructures
that come up active again and again, often by interference, so a match is a
reason to plan a counter-screen rather than proof the compound is useless.
Brenk is prospective medicinal chemistry, and ChemFlow splits it: `reactive`
(acid halide, aldehyde, Michael acceptor, epoxide, quinone, thiol …)
threatens the measurement and is worth removing; `flag` (aniline, nitro,
catechol, long chain) is a developability note worth keeping at this stage.
In catalogue space `drop_brenk: true` deletes roughly a third of the library
over anilines alone, which is why it is off by default.

### selection

```yaml
selection:
  n: 200
  shares:
    potency: 0.40
    consensus: 0.30
    efficiency: 0.15
    series: 0.15
  primary_metric: cnn_vs
  consensus_metrics: [docking_score, cnnaffinity]
  efficiency_min_heavy: 18    # 0 lets the efficiency tier buy fragments
  series_min_members: 5
  max_similarity: 0.65        # ECFP4 Tanimoto, against compounds already picked
  max_per_scaffold: 3
  top_up: true
```

### figures

```yaml
figures:
  enabled: true
  distributions: true         # every gated score BEFORE the gates — read first
  panels: true                # pool against picks
  chemical_space: true        # clusters, a 2D map, coverage bars
  cluster_cutoff: 0.6         # Butina DISTANCE (1 − Tanimoto)
  dpi: 200
  formats: [png, pdf]
```

`--figures` / `--no-figures` override it for a single run.

### output

```yaml
output:
  dir: prioritization
  csv: selected.csv
  sdf: selected.sdf
  all_compounds_csv: all_compounds.csv
  report: report.txt
```

**Precedence**: built-in defaults < preset (`hit` or `lead`) < your YAML <
command-line flags. The subcommand chooses the preset, so
`chemflow com_sel lead --config hit.yaml` applies lead numbers to anything
the file does not state explicitly.

---

## 3. How the budget is spent

The gated compounds are ranked **four times**, and the budget is filled from
each ordering in turn.

| tier           | ordering                                                           | what it buys                      |
| -------------- | ------------------------------------------------------------------ | --------------------------------- |
| `potency`    | `primary_metric`, by default CNN_VS                              | the model's best guess            |
| `consensus`  | rank sum of docking score and CNN affinity                         | compounds two methods agree about |
| `efficiency` | affinity per heavy atom, above `efficiency_min_heavy`            | room to grow                      |
| `series`     | best member of each scaffold family with ≥ `series_min_members` | analogues you can order next week |

**Why four and not one.** On a real 8,440-compound pool the top 70 by CNN_VS
and the top 70 by ligand efficiency shared *zero* compounds. Two defensible
orderings of the same data disagreed completely; sorting once and cutting
bets the whole plate on one of them being right.

Consensus uses a **rank sum**, not a sum of values: a kcal/mol score and a pK
live on different scales, so adding them would let whichever has the wider
range dominate. Ranks are scale-free and shrug off outliers.

Walking an ordering, a compound is skipped when it was already taken, when
its Murcko scaffold is full (`max_per_scaffold`), or when it is more than
`max_similarity` Tanimoto to something already picked. Diversity is enforced
*while* filling, not checked afterwards.

### When a tier runs dry

A small pool may hold almost no scaffold family, so `series` finds nothing.
With `top_up: true` the unused slots are redistributed **in proportion to the
shares**, and those picks are labelled `potency+`, `consensus+` and so on:

```
  series           2 of 15
  top-up          13        (a tier ran out; redistributed by share —
                             potency +8, consensus +3, efficiency +2)
```

They are counted separately in `selected.csv` and in the figure legends
("potency (40+8 top-up)"), so a budget that could not be honoured says so
rather than looking like a bug. `top_up: false` gives a short list instead.

---

## 4. Choosing the thresholds

Do not carry thresholds between targets. Run once with figures and read
`distributions.png`: every gated score over the pool *before* any gate, with
the median dashed, your threshold solid, the keep side shaded, and the
survivor count in the legend.

Why it matters, from a real pair of runs. The same `min_cnnscore: 0.8` that
kept most of a PDE4B pool kept 7% of the next target's, because that run's
CNNscore distribution had a median of 0.41 rather than 0.91:

| gate                | left  | removed          |
| ------------------- | ----- | ---------------- |
| CNNscore ≥ 0.8     | 2,828 | **35,655** |
| CNN variance ≤ 1.0 | 2,755 | 73               |
| strain ≤ 5         | 692   | **2,063**  |
| MW ≤ 500           | 691   | 1                |
| cLogP ≤ 5          | 659   | 32               |
| TPSA ≤ 120         | 642   | 17               |
| no PAINS            | 637   | 5                |
| no reactive Brenk   | 632   | 5                |

Two gates did everything; the other six cost 60 compounds between them. Two
rules follow.

**Pose confidence is relative.** Take the threshold from your own
distribution — the top quartile is a reasonable starting point — not from a
number that worked elsewhere.

**A flat strain cutoff is a flexibility filter.** Strain grows with rotatable
bonds (measured here: ≈0.4 kcal/mol per bond with a distance-dependent
dielectric), so one flat number rejects floppy molecules rather than strained
ones. Either set it well above the median or leave strain to the ranking.

---

## 5. Reading the figures

**`distributions.png`** — where your thresholds fall and what each one costs.
Read this before trusting any list.

**`panels.png`** — pool against picks on six axes: the score plane, potency
against efficiency, size, lipophilicity, strain, scaffold occupancy. Panel A
is the clearest argument for the tiered budget — the tiers occupy visibly
different regions of the score plane, so any single ranking would have bought
one corner of it. Watch panel D: the potency tier drifts lipophilic, and if
the picks' median cLogP sits well above the pool's, move budget from potency
to consensus.

**`chemical_space.png`** — Butina clusters with the picks on top in tier
colours, beside bars showing how much of each large cluster was bought. The
empty grey regions are the honest weakness of the list. The embedding prefers
UMAP, then t-SNE, and falls back to classical MDS (PCoA), which needs nothing
extra and is deterministic; its axes are abstract coordinates, so distances
mean something and the axes do not.

---

## 6. Hit versus lead

Same engine, different numbers:

|                                              | hit               | lead              |
| -------------------------------------------- | ----------------- | ----------------- |
| `n`                                        | 200               | 50                |
| `min_cnnscore`                             | 0.8               | 0.85              |
| `max_cnnvariance`                          | 1.0               | 0.5               |
| `max_strain`                               | 5.0               | 4.0               |
| `max_mw` / `max_clogp` / `max_tpsa`    | 500 / 5 / 120     | 450 / 4 / 100     |
| `max_hbd`, `min_qed`                     | —                | 3, 0.5            |
| shares (potency/consensus/efficiency/series) | 40 / 30 / 15 / 15 | 30 / 40 / 15 / 15 |
| `efficiency_min_heavy`                     | 18                | 22                |
| `series_min_members`                       | 5                 | 3                 |
| `max_similarity`                           | 0.65              | 0.55              |
| `max_per_scaffold`                         | 3                 | 2                 |

The reasoning: at the lead stage the properties have to be carried rather
than merely tolerated, nothing fragment-sized is worth progressing, a lead
should look good to more than one method, and related compounds should be
grouped rather than bought twice.

---

## 7. The desktop

Open **Compound Selection** in `chemflow-desktop`. The page has two routes
and they complement each other.

**Interactive**, in cards 1–5: load a table or an SDF, predict ADMET and
RDKit properties, add PAINS/Brenk alerts and torsion strain, set hard
constraints by hand ("stage 1"), score with a **desirability MPO** over the
objectives you choose ("stage 2"), then cluster, map and pick with a
diversity rule. Click any point to see the structure, its radar plot and its
properties, or push the pose to PyMOL. Use this to understand a dataset.

**Reproducible**, in card 6 — *Prioritisation workflow (hit / lead)*: a mode
switch, the compound count, the output folder, a figures checkbox, and
**Load YAML / Save YAML** next to **Run**. This drives the identical engine
as the CLI, so a run started in the GUI and one started in a terminal produce
the same files, and the YAML you save here is the one you hand to the
cluster.

---

## 8. From Python

```python
from chemflow.selection.prioritize import config, run

cfg = config.load("hit.yaml")        # file over preset, then validated
cfg["selection"]["n"] = 96           # one plate
result = run(cfg)

print(result.text)                   # the same summary the CLI prints
print(len(result.picked), "compounds")
print(result.source["Z1234567"])     # which tier bought it
```

`Result` carries `rows` (everything read), `gated`, `picked`, `source`,
`census`, `outputs` and `figure_stats`. The pieces are usable on their own:
`prioritize.pool.read`, `pool.apply_gates`, `tiers.pick`,
`report.write_csv`, `figures.distributions`.

The interactive machinery is separate and also importable:
`chemflow.selection.engine` has `apply_constraints`, `score_mpo` (desirability
MPO), `cluster_and_embed` and `diversity_pick`.

---

## 9. Troubleshooting

**Only a few hundred compounds pass the gates.** Read the census the run
prints, then `distributions.png`. One gate is almost always responsible, and
it is usually `min_cnnscore` carried over from another target.

**The tier ratio does not match my shares.** A tier ran out of eligible
compounds and the remainder was redistributed — look for the `top-up` line
and the `+` suffixes. Usually `series`, when the gated pool has no scaffold
family left; relax the gates or lower `series_min_members`.

**The same compound appears twice.** It should not: deduplication is on by
default and the output SDF is matched by record number rather than title, so
only the pose the decision was made on is written. If you do see it, check
whether the two records really have different IDs — some catalogues sell one
molecule under two codes. `all_compounds.csv` shows both.

**Fewer candidates than the budget.** The run says so and writes a short
list; it never invents compounds. Loosen a gate or lower `n`.

**No `cnn_vs` column.** It is derived from `CNNscore × CNNaffinity` when both
exist. With neither, point `primary_metric` at something your file has —
`docking_score` works — and adjust `consensus_metrics` to match.

**Predicted numbers.** CNN_VS, ligand efficiency and LLE are built on a
*predicted* affinity. They order compounds within one run; they are not
values to quote. The report says so at the bottom, deliberately.

---

## See also

- [`chemflow strain`](../src/chemflow/selection/strain.py) — pose strain, annotate-only; the cutoff belongs in `com_sel`
- [`chemflow properties`](../src/chemflow/selection/properties.py) — RDKit properties, PAINS and Brenk alerts
- [Active learning virtual screening](ACTIVE_LEARNING_SCREENING.md) — the screen that produces the pool
- `tests/test_prioritize.py` — the behaviour described here, asserted
