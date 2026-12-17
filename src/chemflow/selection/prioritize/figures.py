"""Figures for a hit-selection run: property panels and a chemical-space map.

Both answer the question a buy list should be able to answer out loud — where
in the pool did the picks come from, and what did they miss.

``panels``          pool against picks: the score plane, potency against
                    efficiency, size, lipophilicity, strain, and how many
                    compounds share a scaffold.
``chemical_space``  Butina clusters of the gated pool with the picks drawn on
                    top in tier colours, beside a bar chart of how much of
                    each large cluster was bought. The empty grey regions are
                    the honest weakness of any selection.

matplotlib and numpy only. The embedding prefers UMAP, then scikit-learn's
t-SNE, and falls back to classical MDS (PCoA) on the Tanimoto distances, which
needs nothing extra and is deterministic — its axes are abstract coordinates,
so distance is meaningful but the axes themselves mean nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

TIER_COLOUR = {"potency": "#2f5d8a", "consensus": "#3f8a7d",
               "efficiency": "#b4823a", "series": "#8a5a7d"}
TIER_LABEL = {"potency": "potency", "consensus": "consensus",
              "efficiency": "efficiency (LE)", "series": "series rep"}
POOL_GREY = "#d2d8de"
PICK_INK = "#1f3b57"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#94a3b8",
                         "axes.labelcolor": "#334155", "text.color": "#1f2933",
                         "xtick.color": "#64748b", "ytick.color": "#64748b",
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _values(rows: Sequence[dict], field: str):
    import numpy as np

    return np.array([r.get(field) if r.get(field) is not None else np.nan
                     for r in rows], dtype=float)


def _save(fig, stem: Path, dpi: int, formats: Sequence[str]) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for suffix in formats or ["png"]:
        path = stem.with_suffix("." + suffix.lstrip("."))
        fig.savefig(path, dpi=dpi)
        out.append(path)
    return out


def _tier_groups(picked: Sequence[dict], source: dict):
    """Group by tier, keeping top-ups countable.

    A tier that ran dry has its slots redistributed, and those picks are
    labelled ``potency+``. They are drawn in the tier's colour — they came
    from that ordering — but counted separately in the legend, so a 40/30/15/15
    budget that came out 53/30/15/2 shows why on the figure instead of looking
    like a bug.
    """
    groups: dict[str, list[dict]] = {}
    extra: dict[str, int] = {}
    for row in picked:
        label = source.get(row["id"], "") or "other"
        tier = label.rstrip("+")
        groups.setdefault(tier, []).append(row)
        if label.endswith("+"):
            extra[tier] = extra.get(tier, 0) + 1
    return groups, extra


def _legend(tier: str, rows: Sequence[dict], extra: dict) -> str:
    added = extra.get(tier, 0)
    base = len(rows) - added
    label = TIER_LABEL.get(tier, tier)
    return f"{label} ({base}+{added} top-up)" if added else f"{label} ({len(rows)})"


# ----------------------------------------------------- score distributions
#: what to show, in order, when the column exists: (field, label, colour)
DISTRIBUTIONS = (
    ("docking_score", "docking score (kcal/mol)", "#2f5d8a"),
    ("cnnscore", "GNINA CNNscore (pose quality, 0–1)", "#3f8a7d"),
    ("cnn_vs", "CNN_VS (CNNscore × CNNaffinity)", "#2f5d8a"),
    ("cnnaffinity", "GNINA CNNaffinity (pK)", "#3f8a7d"),
    ("strain", "pose strain (kcal/mol)", "#b4823a"),
    ("mw", "molecular weight", "#8a5a7d"),
    ("clogp", "cLogP", "#8a5a7d"),
    ("tpsa", "TPSA (Å²)", "#8a5a7d"),
    ("qed", "QED", "#64748b"),
)

#: which gate, if any, cuts each field, and on which side
GATE_OF = {"docking_score": ("max_docking_score", "le"),
           "cnnscore": ("min_cnnscore", "ge"),
           "cnnvariance": ("max_cnnvariance", "le"),
           "strain": ("max_strain", "le"),
           "mw": ("max_mw", "le"),
           "clogp": ("max_clogp", "le"),
           "tpsa": ("max_tpsa", "le"),
           "qed": ("min_qed", "ge")}


def distributions(rows: Sequence[dict], gates: dict, stem: str | Path, *,
                  dpi: int = 200, formats: Sequence[str] = ("png",),
                  bins: int = 60, title: str = "") -> list[Path]:
    """What the pool looks like BEFORE the gates, with each gate drawn on it.

    This is the figure to read first. A threshold that is sensible on one
    target can sit at the 93rd percentile on the next — the only way to know
    is to see the distribution and where your line falls, together with how
    many compounds survive it.
    """
    import numpy as np

    plt = _style()
    present = [(field, label, colour) for field, label, colour in DISTRIBUTIONS
               if np.isfinite(_values(rows, field)).sum() > 1]
    if not present:
        return []
    columns = min(3, len(present))
    layers = (len(present) + columns - 1) // columns
    fig, axes = plt.subplots(layers, columns,
                             figsize=(4.9 * columns, 3.3 * layers), squeeze=False)

    for index, (field, label, colour) in enumerate(present):
        ax = axes[index // columns][index % columns]
        values = _values(rows, field)
        values = values[np.isfinite(values)]
        ax.hist(values, bins=bins, color=colour, edgecolor="white", linewidth=0.3)
        median = float(np.median(values))
        ax.axvline(median, color="#c0392b", lw=1.3, ls="--",
                   label=f"median {median:.2f}")
        key, how = GATE_OF.get(field, (None, None))
        limit = gates.get(key) if key else None
        if limit is not None:
            limit = float(limit)
            kept = int((values >= limit).sum() if how == "ge" else (values <= limit).sum())
            ax.axvline(limit, color="#1f2933", lw=1.6)
            ax.axvspan(*(( limit, values.max()) if how == "ge" else (values.min(), limit)),
                       color="#1f2933", alpha=0.06)
            ax.plot([], [], color="#1f2933", lw=1.6,
                    label=f"gate {'≥' if how == 'ge' else '≤'} {limit:g} "
                          f"→ {kept:,} ({kept / len(values):.0%})")
        ax.set_xlabel(label)
        ax.set_ylabel("compounds")
        ax.legend(fontsize=8.5, frameon=False)

    for empty in range(len(present), layers * columns):
        axes[empty // columns][empty % columns].set_axis_off()

    fig.suptitle(title or f"Score and property distributions, {len(rows):,} compounds",
                 x=0.012, ha="left", fontsize=14, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    paths = _save(fig, Path(stem), dpi, formats)
    plt.close(fig)
    return paths


# ------------------------------------------------------------------ panels
def panels(pool: Sequence[dict], picked: Sequence[dict], source: dict,
           stem: str | Path, *, dpi: int = 200,
           formats: Sequence[str] = ("png",), title: str = "") -> list[Path]:
    import numpy as np

    plt = _style()
    groups, extra = _tier_groups(picked, source)
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.4))

    def scatter(ax, xf, yf, xlabel, ylabel, heading):
        xs, ys = _values(pool, xf), _values(pool, yf)
        if not np.isfinite(xs).any() or not np.isfinite(ys).any():
            ax.set_axis_off()
            ax.set_title(f"{heading}\n(no {xf if not np.isfinite(xs).any() else yf} "
                         "in this file)", loc="left", fontsize=10,
                         fontweight="semibold", color="#94a3b8")
            return
        ax.scatter(xs, ys, s=7, c=POOL_GREY, lw=0,
                   rasterized=True, label=f"pool ({len(pool):,})")
        for tier in ("series", "efficiency", "consensus", "potency"):
            rows = groups.get(tier)
            if not rows:
                continue
            ax.scatter(_values(rows, xf), _values(rows, yf), s=24,
                       c=TIER_COLOUR[tier], lw=0.4, edgecolors="white",
                       label=_legend(tier, rows, extra), zorder=3)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(heading, loc="left", fontsize=11, fontweight="semibold")

    def overlay(ax, field, xlabel, heading, bins=28):
        a = _values(pool, field)
        b = _values(picked, field)
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if not len(a) or not len(b):
            ax.set_axis_off()
            return
        edges = np.histogram_bin_edges(np.concatenate([a, b]), bins=bins)
        ax.hist(a, bins=edges, density=True, color=POOL_GREY, label="pool")
        ax.hist(b, bins=edges, density=True, histtype="step", lw=1.8,
                color=PICK_INK, label="picks")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("density")
        ax.set_title(heading, loc="left", fontsize=11, fontweight="semibold")
        ax.text(0.98, 0.94, f"median {np.median(a):.2f} → {np.median(b):.2f}",
                transform=ax.transAxes, ha="right", fontsize=8.5, color="#475569",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2.0))

    scatter(axes[0][0], "docking_score", "cnnaffinity",
            "docking score (kcal/mol)", "CNN affinity (pK)",
            "A  do the two scores agree?")
    axes[0][0].legend(fontsize=8, frameon=False, loc="best")
    scatter(axes[0][1], "cnn_vs", "ligand_efficiency",
            "CNN_VS", "ligand efficiency (pK / heavy atom)",
            "B  potency vs efficiency")
    overlay(axes[0][2], "heavy_atoms", "heavy atoms", "C  size", bins=20)
    overlay(axes[1][0], "clogp", "cLogP", "D  lipophilicity")
    axes[1][0].legend(fontsize=8.5, frameon=False)
    overlay(axes[1][1], "strain", "pose strain (kcal/mol)", "E  strain")

    ax = axes[1][2]
    pool_counts: dict[str, int] = {}
    pick_counts: dict[str, int] = {}
    for row in pool:
        pool_counts[row["scaffold"]] = pool_counts.get(row["scaffold"], 0) + 1
    for row in picked:
        pick_counts[row["scaffold"]] = pick_counts.get(row["scaffold"], 0) + 1

    def shares(counts):
        buckets = [sum(1 for v in counts.values() if v == n) for n in (1, 2, 3)]
        buckets.append(sum(1 for v in counts.values() if v > 3))
        total = sum(buckets) or 1
        return np.array(buckets) / total * 100

    x = np.arange(4)
    ax.bar(x - 0.19, shares(pool_counts), 0.38, color=POOL_GREY, label="pool scaffolds")
    ax.bar(x + 0.19, shares(pick_counts), 0.38, color=PICK_INK, label="picked scaffolds")
    ax.set_xticks(x)
    ax.set_xticklabels(["1", "2", "3", ">3"])
    ax.set_xlabel("compounds sharing one Murcko scaffold")
    ax.set_ylabel("% of scaffolds")
    ax.set_title("F  scaffold occupancy", loc="left", fontsize=11, fontweight="semibold")
    ax.legend(fontsize=8.5, frameon=False)

    fig.suptitle(title or f"{len(picked):,} compounds selected from {len(pool):,} gated",
                 x=0.012, ha="left", fontsize=14, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    paths = _save(fig, Path(stem), dpi, formats)
    plt.close(fig)
    return paths


# ----------------------------------------------------------- chemical space
def _matrix(rows: Sequence[dict]):
    import numpy as np

    size = 2048
    data = np.zeros((len(rows), size), dtype=bool)
    for index, row in enumerate(rows):
        fp = row.get("fp")
        if fp is None:
            continue
        try:
            bits = fp.GetOnBits()
        except AttributeError:
            bits = fp
        for bit in bits:
            data[index, int(bit) % size] = True
    return data


def tanimoto_matrix(bits):
    import numpy as np

    counts = bits.sum(1).astype(np.float32)
    inter = (bits.astype(np.float32) @ bits.astype(np.float32).T)
    union = counts[:, None] + counts[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.where(union > 0, inter / union, 0.0).astype(np.float32)
    np.fill_diagonal(sim, 1.0)
    return sim


def butina(sim, cutoff: float):
    """Taylor-Butina clustering; ``cutoff`` is a DISTANCE (1 - Tanimoto)."""
    import numpy as np

    neighbours = sim >= (1.0 - cutoff)
    order = np.argsort(-neighbours.sum(1), kind="stable")
    labels = np.full(sim.shape[0], -1, dtype=int)
    next_id = 0
    for index in order:
        if labels[index] != -1:
            continue
        members = np.where(neighbours[index] & (labels == -1))[0]
        labels[members] = next_id
        next_id += 1
    return labels


def embed(sim, seed: int = 0):
    import numpy as np

    distance = (1.0 - sim).astype(np.float64)
    np.fill_diagonal(distance, 0.0)
    try:
        import umap

        return umap.UMAP(metric="precomputed", random_state=seed,
                         n_neighbors=25, min_dist=0.25).fit_transform(distance), "UMAP"
    except Exception:
        pass
    try:
        from sklearn.manifold import TSNE

        return TSNE(metric="precomputed", init="random", random_state=seed,
                    perplexity=30).fit_transform(distance), "t-SNE"
    except Exception:
        pass
    squared = distance ** 2
    n = squared.shape[0]
    centring = np.eye(n) - np.ones((n, n)) / n
    gram = -0.5 * centring @ squared @ centring
    values, vectors = np.linalg.eigh(gram)
    top = np.argsort(values)[::-1][:2]
    return vectors[:, top] * np.sqrt(np.maximum(values[top], 0)), "PCoA"


def chemical_space(pool: Sequence[dict], picked: Sequence[dict], source: dict,
                   stem: str | Path, *, cutoff: float = 0.6, dpi: int = 200,
                   formats: Sequence[str] = ("png",),
                   max_compounds: int = 6000) -> tuple[list[Path], dict]:
    """Cluster map plus coverage bars. Returns the paths and a few statistics."""
    import numpy as np

    rows = list(pool)
    picked_ids = {r["id"] for r in picked}
    if len(rows) > max_compounds:          # keep every pick, sample the rest
        keep = [r for r in rows if r["id"] in picked_ids]
        others = [r for r in rows if r["id"] not in picked_ids]
        step = max(1, len(others) // max(1, max_compounds - len(keep)))
        rows = keep + others[::step]

    plt = _style()
    bits = _matrix(rows)
    sim = tanimoto_matrix(bits)
    labels = butina(sim, cutoff)
    coords, method = embed(sim)
    sizes = np.bincount(labels)
    is_pick = np.array([r["id"] in picked_ids for r in rows])
    big = np.where(sizes >= 5)[0]
    covered = sum(1 for c in big if is_pick[labels == c].any())

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14.5, 7),
                                 gridspec_kw={"width_ratios": [1.45, 1]})
    ax.scatter(coords[~is_pick, 0], coords[~is_pick, 1], s=9, c=POOL_GREY, lw=0,
               rasterized=True,
               label=f"gated pool, not picked ({int((~is_pick).sum()):,})")
    groups, extra = _tier_groups([r for r in rows if r["id"] in picked_ids], source)
    index_of = {r["id"]: i for i, r in enumerate(rows)}
    for tier in ("series", "efficiency", "consensus", "potency"):
        members = [index_of[r["id"]] for r in groups.get(tier, []) if r["id"] in index_of]
        if members:
            ax.scatter(coords[members, 0], coords[members, 1], s=30,
                       c=TIER_COLOUR[tier], lw=0.5, edgecolors="white",
                       label=_legend(tier, groups.get(tier, []), extra), zorder=3)
    ax.set_xlabel(f"{method} 1")
    ax.set_ylabel(f"{method} 2")
    ax.set_title(f"Chemical space, {method} of ECFP4 Tanimoto distances",
                 loc="left", fontsize=11.5, fontweight="semibold")
    ax.legend(fontsize=9, frameon=False, loc="best")

    shown = big[np.argsort(-sizes[big])][:30]
    taken = [int(is_pick[labels == c].sum()) for c in shown]
    y = np.arange(len(shown))
    bx.barh(y, sizes[shown], color=POOL_GREY, label="cluster members")
    bx.barh(y, taken, color=PICK_INK, label="picked")
    bx.set_yticks(y)
    bx.set_yticklabels([f"C{c}" for c in shown], fontsize=7.5)
    bx.invert_yaxis()
    bx.set_xlabel("compounds")
    bx.set_title(f"30 largest clusters — {covered} of {len(big)} clusters (≥5) have a pick",
                 loc="left", fontsize=10.5, fontweight="semibold")
    bx.legend(fontsize=9, frameon=False)

    fig.suptitle(f"{len(picked):,} picks inside {len(rows):,} compounds, "
                 f"{len(sizes):,} Butina clusters at {cutoff} distance",
                 x=0.012, ha="left", fontsize=14, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    paths = _save(fig, Path(stem), dpi, formats)
    plt.close(fig)
    stats = {"clusters": int(len(sizes)), "populated": int(len(big)),
             "covered": int(covered), "embedding": method,
             "plotted": len(rows)}
    return paths, stats
