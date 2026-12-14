"""Is the gap real? Resample whole searches and recompute the equal-chance gap."""
import numpy as np


def gap_interval(df, score, band_a="25-34", band_b="45+", k=10, n_boot=1000, seed=0):
    """95% range of equal_chance(band_a) - equal_chance(band_b), resampling searches."""
    d = df.assign(score=score)
    d["rank"] = d.groupby("search_id")["score"].rank(ascending=False, method="first")
    q = d[d["truly_qualified"] == 1].assign(top=lambda x: x["rank"] <= k)
    per = q.groupby(["search_id", "age_band"])["top"].agg(["sum", "count"]).unstack(fill_value=0)
    hits, counts = per["sum"][[band_a, band_b]].to_numpy(), per["count"][[band_a, band_b]].to_numpy()
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(n_boot):
        i = rng.integers(0, len(per), len(per))
        r = hits[i].sum(0) / counts[i].sum(0)
        gaps.append(r[0] - r[1])
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return float(lo), float(hi)
