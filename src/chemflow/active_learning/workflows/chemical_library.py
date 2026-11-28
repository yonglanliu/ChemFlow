# Library presets: pick a vendor to get its default shard glob + column layout, or
# "custom" to use the explicit library_shards / smiles_column / id_column you set.
# Paths are the on-disk layout under screen_db/ (Enamine REAL ships .cxsmiles.bz2).
#   - enamine_real : screen_db/enamine_real/*.cxsmiles.bz2  (SMILES col 0, id col 1)
#   - zinc20       : screen_db/zinc20/*.smi                  (SMILES col 0, zinc_id col 1)
_LIBRARY_PRESETS = {
    "enamine_real": {"library_shards": "screen_db/enamine_real/*.cxsmiles.bz2",
                     "smiles_column": 0, "id_column": 1},
    "zinc20":       {"library_shards": "screen_db/zinc20/*.smi",
                     "smiles_column": 0, "id_column": 1},
    "custom":       {},
}