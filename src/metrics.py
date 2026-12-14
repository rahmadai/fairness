"""Ranking quality: NDCG@10 per search, against any 0/1 label column."""
import numpy as np

DISC = 1 / np.log2(np.arange(2, 12))


def ndcg10(df, score, label):
    out = []
    for idx in df.groupby("search_id", sort=False).indices.values():
        rel = df[label].to_numpy()[idx]
        if rel.sum() == 0:
            continue                                   # no positive: NDCG undefined, skip the search
        got = rel[np.argsort(-score[idx], kind="stable")][:10]
        ideal = np.sort(rel)[::-1][:10]
        out.append((got * DISC[:len(got)]).sum() / (ideal * DISC[:len(ideal)]).sum())
    return float(np.mean(out))
