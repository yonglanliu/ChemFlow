"""Everything Schrodinger-specific: the Glide/VSW wrappers and their inputs.

    grid.py            read a grid .zip — the constraints it was built with
    vsw_template.inp   the VSW input: LigPrep -> SampleRings -> PostLigPrep -> SP
    vsw_dock.sh        the VSW oracle wrapper (renders the template, runs vsw
                       -WAIT, parses the poses to id,score)
    glide_template.in  the plain Glide SP docking input
    glide_dock.sh      the Glide oracle wrapper: LigPrep then Glide SP directly,
                       no VSW driver — same arguments and same id,score output
    extract_scores.py  pull GlideScores out of a pose-viewer file
    vsw_monitor.py     watch a running VSW job

Both wrappers take the same positional arguments — batch, grid, out, Glide cpus,
LigPrep cpus, constraints, how many are required — so switching engine in the
config does not change the command's shape.

The .inp/.in/.sh/.py files here are DATA, copied into a job folder by
`chemflow active-learn scaffold`; only grid.py is imported.
"""
