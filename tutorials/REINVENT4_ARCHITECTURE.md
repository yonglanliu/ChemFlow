# REINVENT4 architecture and every parameter

<p align="center">
  <img src="../assets/images/reinvent4_architecture.svg" alt="REINVENT4 architecture — inputs, the encoder–decoder generator, one staged-learning step, and outputs" width="1000">
</p>

Everything here was read from the source in `REINVENT4/reinvent/`
(`runmodes/RL/learning.py`, `runmodes/RL/reward.py`, `scoring/scorer.py`,
`scoring/aggregators/means.py`, `models/linkinvent/networks/`, `configs/staged_learning.toml`),
not from memory. Where a default comes from REINVENT4's own example config it is marked **[ref]**.

---

## 1. The five run types

REINVENT4 is one program with five modes, chosen by `run_type` at the top of the TOML:

| `run_type` | What it does | Needs a score? |
|---|---|---|
| `sampling` | Generate molecules from a model and stop. | No |
| `staged_learning` | Reinforcement learning: train a copy of the model to score well. | Yes |
| `transfer_learning` | Fine-tune a model on a SMILES dataset to shift its style. | No (needs data) |
| `scoring` | Score a list of SMILES you supply; no generation. | Yes |
| `enumeration` | Enumerate a library from the input fragments. | No |

ChemFlow exposes `sampling` and `staged_learning`. The rest you would run with a hand-written TOML.

---

## 2. What the model actually is

A *prior* file (`linkinvent.prior`) is a PyTorch checkpoint holding network weights plus the
vocabularies. It is not a database of linkers; nothing is looked up at run time.

For **LinkInvent version 1** (the `linkinvent.prior` you downloaded) the network is an
encoder–decoder RNN. The warhead pair `head1|head2` is tokenised into integer ids with the input
vocabulary, embedded, and read by a **bidirectional LSTM encoder** (creation defaults: 3 layers,
512 dimensions, dropout 0; the forward and backward directions are summed). An **LSTM decoder**
then writes the linker one token at a time, using scaled dot-product **attention** over the
encoder states, through a linear layer and a softmax over the output vocabulary. Sampling is
multinomial, so the same input gives different linkers on different random seeds.

The `*_transformer_pubchem` priors are **version 2**: same inputs and outputs, a Transformer
instead of the LSTMs. The de novo `reinvent` prior has no encoder at all — a plain RNN (GRU or
LSTM) that writes a molecule from nothing.

Two consequences worth holding onto:

**There is no length argument.** Nothing in the sampling path accepts "give me 6-bond linkers".
The length distribution is a property of the weights. Only training (RL or transfer learning)
changes it; everything else is filtering after the fact.

**The vocabulary is fixed inside the prior.** A token the prior never saw during its own training
cannot appear in the output, no matter what you reward.

Each sampled sequence comes back with its **NLL** = −log P(sequence | warheads). Low NLL means
the model considers that linker likely. It is the model's own opinion and says nothing about
whether the molecule is any good.

---

## 3. One staged-learning step, in order

The loop lives in `runmodes/RL/learning.py::optimize`. Per step:

**① Sample.** The agent generates `batch_size` linkers for the warhead line.

**② Assemble and validate.** Each linker is joined to the two warheads into a complete molecule.
RDKit then labels every row `VALID`, `INVALID` (will not parse) or `DUPLICATE` (seen already in
this run). Both become masks that follow the batch through scoring.

**③ Score.** See section 6. One number per molecule, 0 to 1.

**④ Diversity filter** (optional). Molecules whose Murcko scaffold has already been rewarded
`bucket_size` times get their score cut, which pushes the agent off a scaffold it is over-using.

**⑤ Loss against the prior.** The agent and the **frozen prior** each compute the likelihood of
the very sequences that were just sampled. With the default DAP strategy:

```
augmented_LL = prior_LL + sigma * score
loss         = (augmented_LL - agent_LL)^2      # mean over the batch
```

So the target is "what the prior thought, shifted upward in proportion to how good this molecule
scored". The prior never changes; it is the anchor that keeps output looking like real chemistry.
Molecules whose score is `NaN` are dropped before the loss — not treated as zero.

**⑥ Update.** Backpropagate and take one Adam step at learning rate `rate`. Only the agent's
weights move.

Then the terminator is consulted and the loop repeats.

---

## 4. Top-level and `[parameters]`

| Key | Default | Meaning |
|---|---|---|
| `run_type` | — | One of the five modes above. |
| `device` | `cuda:0` **[ref]** | `cpu`, `cuda:0`, `mps`. RL is far faster on a GPU. |
| `tb_logdir` | none | Directory for TensorBoard logs. Omit to skip. |
| `json_out_config` | none | Writes the fully resolved config to JSON — useful to confirm what actually ran. |
| `seed` | none | Random seed. Same seed + same inputs = identical output. |

Sampling `[parameters]`:

| Key | Default | Meaning |
|---|---|---|
| `model_file` | — | The prior (or a `.chkpt` from a finished RL run). |
| `smiles_file` | — | Warhead pairs, one `head1\|head2` per line. |
| `output_file` | — | Where the result CSV goes. |
| `num_smiles` | 1000 | Molecules to generate **per input line**. You get back fewer — see `unique_molecules`. |
| `unique_molecules` | true | Deduplicate inside REINVENT. The main reason 200 requested becomes ~120 returned. |
| `randomize_smiles` | true | Randomise the atom order of the input SMILES; adds variety for the same warheads. |
| `sample_strategy` | `multinomial` | `multinomial` (random, varied) or `beamsearch` (deterministic, top-scoring). |
| `temperature` | 1.0 | Mol2Mol only. Above 1 = wilder, below 1 = more conservative. |

Staged-learning `[parameters]`:

| Key | Default | Meaning |
|---|---|---|
| `prior_file` | — | The anchor. **Never trained.** |
| `agent_file` | = prior | What gets trained. Point at a `.chkpt` to continue a previous run. |
| `smiles_file` | — | The warhead pairs. |
| `batch_size` | 64 **[ref]** | Molecules scored per step. Bigger = steadier gradient, slower step. |
| `summary_csv_prefix` | `staged_learning` | Prefix for the per-step result CSVs. |
| `use_checkpoint` | false | Restore the diversity-filter memory from `agent_file`. |
| `purge_memories` | false | Wipe diversity memories between stages. |
| `randomize_smiles` | true | As above. |
| `tb_isim` | false | Log iSIM batch similarity to TensorBoard (needs the `iSIM` package). |

---

## 5. `[learning_strategy]`, `[diversity_filter]`, `[[stage]]`

### `[learning_strategy]`

| Key | Default | Meaning |
|---|---|---|
| `type` | `dap` **[ref]** | The only supported strategy. Others exist in the code but warn as deprecated. |
| `sigma` | 128 **[ref]** | How hard the score pulls the agent away from the prior. Too high: the agent chases the score and output drifts into strange chemistry. Too low: it stays prior-like and barely learns. |
| `rate` | 0.0001 **[ref]** | Adam learning rate. Raise to ~0.0005 if the mean score barely moves. |

### `[diversity_filter]` (optional — delete the section to disable)

| Key | Default | Meaning |
|---|---|---|
| `type` | `IdenticalMurckoScaffold` **[ref]** | Also `IdenticalTopologicalScaffold`, `ScaffoldSimilarity`, `PenalizeSameSmiles`. |
| `bucket_size` | 25 **[ref]** | After this many rewarded molecules on one scaffold, further ones score 0. |
| `minscore` | 0.4 **[ref]** | Only memorise molecules scoring above this. |
| `minsimilarity` | 0.4 **[ref]** | For `ScaffoldSimilarity` only. |
| `penalty_multiplier` | 0.5 **[ref]** | For `PenalizeSameSmiles` only. |

A warning for narrow objectives: if only a handful of distinct molecules can satisfy your reward,
this filter will zero them once the bucket fills and erase the signal you are training on.
ChemFlow turns it off during linker steering for exactly that reason.

### `[[stage]]`

Stages are a list, so the brackets are doubled. Several stages run in sequence, each with its own
score — that is "curriculum learning".

| Key | Default | Meaning |
|---|---|---|
| `chkpt_file` | — | Where this stage's trained agent is saved. Reusable as `agent_file`. |
| `termination` | `simple` **[ref]** | `simple` stops on score; a plateau terminator also exists. |
| `max_score` | 0.6 **[ref]** | Stop once the **batch-average** score reaches this. Not a per-molecule threshold. |
| `min_steps` | 25 **[ref]** | Never stop before this many steps. The exact test is `step > min_steps and score >= max_score`. |
| `max_steps` | 100 **[ref]** | Hard ceiling on steps for this stage. |

---

## 6. Scoring — `[stage.scoring]`

`scoring/scorer.py` splits components into three kinds that behave differently:

**Scorers** produce a number, which a transform maps to 0–1, and which carries a weight into the
aggregation. These are the components you normally think of.

**Filters** (`CustomAlerts`, `ReactionFilter`) are hard 0/1 and carry no weight. A hit forces the
molecule's whole score to 0.

**Penalties** (e.g. `MatchingSubstructure`) multiply the aggregated total.

So: `total = aggregate(weighted transformed scorers) × penalties`, with filters having already
zeroed anything they caught.

### Whole molecule versus linker

This routing matters and is easy to miss. Any component whose type begins with `fragment` is
handed **the linker alone**; everything else gets **the complete assembled molecule**. That is why
`FragmentEffectiveLength` measures your linker while `MolecularWeight` measures the whole PROTAC.
For LinkInvent, `runmodes/RL/linkinvent.py` passes the fragments explicitly for this purpose.

### Each endpoint

| Key | Meaning |
|---|---|
| `name` | Label shown in the output CSV. |
| `weight` | Relative importance. Weights are **normalised** across all endpoints, so only ratios matter. |
| `params` | Component-specific settings (SMARTS lists, model paths, executables). |
| `transform` | Maps the raw value onto 0–1. Omit it at your peril — a raw molecular weight of 487 would swamp a QED of 0.8. |

### Transforms

| Type | Shape | Typical use |
|---|---|---|
| `sigmoid` | low → high, rising | "bigger is better" |
| `reverse_sigmoid` | falling | "smaller is better", e.g. SA score |
| `double_sigmoid` | peak inside `[low, high]` | "in this window", e.g. a length or weight range |
| `step`, `left_step`, `right_step` | hard 0/1 | strict cutoffs |
| `exponential_decay` | decaying | soft one-sided preference |
| `value_mapping` | lookup | categorical outputs |

`double_sigmoid` takes `low`, `high`, `coef_div`, `coef_si`, `coef_se`; the effective steepness is
`coef_si / coef_div` per unit. The shipped example uses `low 200, high 500, coef_div 500,
coef_si 20` — about 12 orders of magnitude across the window, which is the ratio ChemFlow copies
when it builds a length window for you.

### Aggregation

| `type` | Behaviour |
|---|---|
| `geometric_mean` (= `custom_product`) | Any term near zero drags the total to zero. Use when **every** criterion must hold. |
| `arithmetic_mean` (= `custom_sum`) | Terms trade off; a strong term can carry a weak one. |

`geometric_mean` is the default and the right choice for most design problems. Internally scores
are clamped to 1e-8 so a single zero does not make the whole product vanish numerically.

### `ExternalProcess` — your own scorer

The escape hatch, and how ChemFlow plugs in both trained models and the pose-aware linker reward.
REINVENT4 launches `executable args`, writes one SMILES per line to stdin, and reads
`{"version": 1, "payload": {"<property>": [...]}}` from stdout. Parameters: `executable`, `args`,
`property`. One executable per component, so several custom scores means several components.

---

## 7. Reading a running job

Each step reports to the CSV, to TensorBoard, and to the terminal:

| Quantity | What it should do | What it means if it doesn't |
|---|---|---|
| mean score | rise toward `max_score` | Flat from step 1: almost nothing scores above 0 — the objective is unreachable, or a `geometric_mean` term is pinned at 0. Raise `rate`, widen the objective, or check each component separately. |
| fraction valid | stay high | Falling: the agent is drifting into nonsense. Lower `sigma`. |
| fraction duplicate | stay low | Rising: mode collapse onto a few molecules. A diversity filter, or stop earlier. |
| prior NLL vs agent NLL | diverge slowly | A large gap means the agent has wandered far from realistic chemistry. Lower `sigma`. |

The single most useful habit: open `staged_learning_1.csv` and look at the **per-component**
columns, not just the total. A stalled run almost always has one component stuck at zero.

---

## 8. How ChemFlow's YAML maps onto this

ChemFlow writes the TOML for you; the mapping is one-to-one.

| ChemFlow YAML | REINVENT4 TOML |
|---|---|
| `model: linkinvent` | picks the prior type and the sampler |
| `run_type` | `run_type` |
| `prior_file`, `agent_file`, `smiles_file`, `device`, `seed` | same keys under `[parameters]` |
| `num_smiles`, `batch_size` | same |
| `stages:` | `[[stage]]` blocks |
| `stages[].scoring.components[]` | `[[stage.scoring.component.<Name>]]` + `endpoint` |
| `chemflow_scorers:` | one `ExternalProcess` component each |
| `parameters_extra:` | merged verbatim into `[parameters]` |

To see exactly what ran, read the generated TOML — its path is printed in the Activity console at
the start of every run — or set `json_out_config`.

---

## 9. What this architecture cannot do

It has no notion of a protein, a pose, or three-dimensional space. Everything it knows about your
objective arrives through the score, which is why geometry and pocket awareness have to be
supplied as an `ExternalProcess` component rather than configured.

It cannot be constrained, only rewarded. There is no way to forbid an output; you can only make it
score badly, and RL will still spend samples exploring there.

And it optimises the score you wrote, not the goal you meant. A reward with a loophole will be
found. The guards (QED, SA score, alerts) and the prior anchor exist to narrow those loopholes,
not to close them.
