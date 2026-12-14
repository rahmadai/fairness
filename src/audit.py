"""Data audit helpers, meant to be stepped through at breakpoints."""
import pandas as pd

from src import data, features


def equal_skill_pairs(df, max_young_age=26, min_old_age=35):
    """Pairs in the same search with the same skills, where the younger one was contacted and the older one was not."""
    ok = df[(df["years_experience"] >= 3) & (df["distance_km"] <= 20) & df["certificates"].notna()]
    young = ok[(ok["age"] <= max_young_age) & (ok["contacted"] == 1)]
    old = ok[(ok["age"] >= min_old_age) & (ok["contacted"] == 0)]
    pairs = young.merge(old, on=["search_id", "certificates"], suffixes=("_young", "_old"))
    pairs = pairs[(pairs["skill_match_score_old"] >= pairs["skill_match_score_young"])
                  & (pairs["skill_match_score_old"] - pairs["skill_match_score_young"] <= 0.05)]
    cols = ["search_id", "query_young", "certificates"] + [f"{c}_{s}" for s in ("young", "old")
            for c in ("candidate_id", "age", "skill_match_score", "years_experience", "distance_km", "truly_qualified", "contacted")]
    return pairs[cols].sort_values("skill_match_score_old", ascending=False)


def contact_rates(df):
    return df.groupby("age_band").agg(truly_qualified=("truly_qualified", "mean"), contacted=("contacted", "mean"),
                                      n=("candidate_id", "size"))


def proxy_correlations(df):
    return features.build(df).corrwith(df["age"]).round(2).sort_values()


if __name__ == "__main__":
    df = data.load()
    rates = contact_rates(df)                    # breakpoint 1: same qualification rate, much lower contact rate at 35+
    pairs = equal_skill_pairs(df)                # breakpoint 2: one concrete equal-skill pair
    proxies = proxy_correlations(df)             # breakpoint 3: age comes back through other features
    pd.set_option("display.width", 200)
    print(rates.round(3), "\n")
    print(pairs.head(3).T, "\n")
    print(proxies)
