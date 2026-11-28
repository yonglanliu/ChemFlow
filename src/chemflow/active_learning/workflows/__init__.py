"""The stages of the active-learning loop, one module each.

The loop in :mod:`chemflow.active_learning.workflow` is the orchestrator; the work
of each stage lives here, so a stage can be read, tested and changed on its own:

    chemical_library  vendor presets: shard globs and column layout
    seed              round 0 — the draw, your own compounds, SDF/CSV conversion
    oracles           docking engines: what each needs, writes, and leaves behind
    ml_train          the Chemprop config a round trains from
    ml_predict        scoring the library and reading what came back
    fetch_batch       turning those predictions into the next batch to dock
    acquisition       the ranking rules (UCB, greedy, Thompson, diversity cap)
    utils             config loading, shard paths, record and label IO

Schrodinger-specific pieces (the VSW wrapper, its .inp, the grid reader) live in
:mod:`chemflow.active_learning.glide`.
"""
