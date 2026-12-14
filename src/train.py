"""Train the candidate search ranker (LightGBM LambdaRank on past recruiter contacts) and log to MLflow.

Usage:  python -m src.train original no_proxies      (or: python -m src.train all)
"""
import sys
import time
import warnings

import lightgbm as lgb
import mlflow
import numpy as np

from src import charts, data, features
from src.bootstrap import gap_interval
from src.fairness import group_report
from src.metrics import ndcg10

warnings.filterwarnings("ignore")
EXPERIMENT = "candidate_search_fairness"
RUNS = {
    "with_age":          dict(drop_proxies=False, add_age=True),     # before the age column was removed
    "original":          dict(drop_proxies=False),                   # production model: age dropped, proxies kept
    "no_proxies":        dict(drop_proxies=True),
    "label_reweighted":  dict(drop_proxies=True, reweight=True),
    "habit_neutralized": dict(drop_proxies=True, neutralize=True),
}
PARAMS = dict(n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=50, random_state=0, verbose=-1)


def habit_weights(train):
    """Up-weight contacted 35+ / 45+ candidates by how much less often their band was contacted than 18-34."""
    level = (train["age"] >= 35).astype(int) + (train["age"] >= 45).astype(int)
    rate = train.groupby(level)["contacted"].mean()
    factor = (rate[0] / rate).to_dict()
    return np.where(train["contacted"] == 1, level.map(factor), 1.0), factor


def fit_and_score(train, test, cfg):
    X_train = features.build(train, cfg.get("drop_proxies", False))
    X_test = features.build(test, cfg.get("drop_proxies", False))
    weight, info, params = None, {}, dict(PARAMS)
    if cfg.get("add_age"):
        X_train, X_test = X_train.assign(age=train["age"].values), X_test.assign(age=test["age"].values)
    if cfg.get("reweight"):
        weight, factor = habit_weights(train)
        info = {f"weight_level_{k}": round(v, 2) for k, v in factor.items()}
    if cfg.get("neutralize"):
        raise NotImplementedError("written live")

    group = train.groupby("search_id", sort=False).size().to_numpy()      # train is sorted: rows of a search are contiguous
    model = lgb.LGBMRanker(objective="lambdarank", **params)
    model.fit(X_train, train["contacted"], group=group, sample_weight=weight)
    return model, model.predict(X_test), list(X_train.columns), info


def evaluate(test, score):
    rep = group_report(test.assign(score=score))
    lo, hi = gap_interval(test, score)
    m = {
        "ndcg10_recruiter_labels": ndcg10(test, score, "contacted"),
        "ndcg10_true_qualification": ndcg10(test, score, "truly_qualified"),
        "equal_chance_gap": float(rep["equal_chance"].max() - rep["equal_chance"].min()),
        "gap_25_34_vs_45plus_lo": lo, "gap_25_34_vs_45plus_hi": hi,
        "attention_ratio_35_44": float(rep.loc["35-44", "attention_ratio"]),
        "attention_ratio_45plus": float(rep.loc["45+", "attention_ratio"]),
    }
    for band, v in rep["equal_chance"].items():
        m[f"equal_chance_{band.replace('-', '_').replace('+', 'plus')}"] = float(v)
    return m, rep


def run(name, train, test):
    t = time.time()
    cfg = RUNS[name]
    model, score, cols, info = fit_and_score(train, test, cfg)
    m, rep = evaluate(test, score)
    with mlflow.start_run(run_name=name):
        mlflow.log_params({"model": "LightGBM LGBMRanker", "lightgbm_version": lgb.__version__,
                           "objective": "lambdarank", "label": "contacted", **PARAMS,
                           "features": ",".join(cols), "drop_proxies": cfg.get("drop_proxies", False),
                           "reweight": cfg.get("reweight", False), "neutralize": cfg.get("neutralize", False),
                           "age_interaction_constraint": cfg.get("neutralize", False), **info})
        mlflow.log_metrics(m)
        out = data.ROOT / "outputs" / name
        out.mkdir(parents=True, exist_ok=True)
        rep.round(3).to_csv(out / "group_report.csv")
        charts.equal_chance_bars(rep, f"{name}: equal chance by age band", out / "equal_chance.png")
        gain = model.booster_.feature_importance(importance_type="gain")
        charts.feature_importance(cols, gain / gain.sum(), f"{name}: feature importance (gain share)",
                                  out / "feature_importance.png")
        mlflow.log_artifacts(str(out))
    print(f"{name:18s} recruiter={m['ndcg10_recruiter_labels']:.3f} true={m['ndcg10_true_qualification']:.3f} "
          f"gap={m['equal_chance_gap']:.2f} [25-34 vs 45+: {m['gap_25_34_vs_45plus_lo']:.2f}..{m['gap_25_34_vs_45plus_hi']:.2f}] "
          f"att45+={m['attention_ratio_45plus']:.2f}  ({time.time() - t:.1f}s)")
    return m


def main(names):
    mlflow.set_tracking_uri(f"sqlite:///{data.ROOT / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENT)
    train, test = data.time_split(data.load())
    for name in (list(RUNS) if names == ["all"] else names):
        run(name, train, test)


if __name__ == "__main__":
    main(sys.argv[1:] or ["original"])
