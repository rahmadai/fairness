"""Load the search impressions with candidate fields, and split by time."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
BANDS = ["18-24", "25-34", "35-44", "45+"]


def load():
    cand = pd.read_csv(DATA / "candidates.csv")
    srch = pd.read_csv(DATA / "searches.csv", parse_dates=["searched_at"])
    imp = pd.read_csv(DATA / "impressions.csv")
    df = imp.merge(cand, on="candidate_id").merge(srch[["search_id", "query", "searched_at"]], on="search_id")
    df["age_band"] = pd.cut(df["age"], [0, 24, 34, 44, 200], labels=BANDS).astype(str)
    return df.sort_values(["searched_at", "search_id"], kind="stable").reset_index(drop=True)


def time_split(df, test_share=0.2):
    """The last 20% of searches (by time) are the test set: the model never sees the future."""
    cut = df["searched_at"].quantile(1 - test_share)
    return df[df["searched_at"] < cut], df[df["searched_at"] >= cut]
