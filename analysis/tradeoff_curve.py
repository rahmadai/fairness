"""Collect the model runs from MLflow and plot quality vs fairness gap (logged as the `tradeoff_summary` run)."""
import mlflow
import pandas as pd

from src import charts, data
from src.train import EXPERIMENT, RUNS

if __name__ == "__main__":
    mlflow.set_tracking_uri(f"sqlite:///{data.ROOT / 'mlflow.db'}")
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT], order_by=["start_time DESC"])
    runs = runs[runs["tags.mlflow.runName"].isin(RUNS)].drop_duplicates("tags.mlflow.runName")
    table = runs.rename(columns=lambda c: c.replace("metrics.", ""))[
        ["tags.mlflow.runName", "ndcg10_recruiter_labels", "ndcg10_true_qualification", "equal_chance_gap",
         "attention_ratio_45plus"]].rename(columns={"tags.mlflow.runName": "run"})
    table = table.set_index("run").reindex([r for r in RUNS if r in set(table["run"])]).reset_index()
    out = data.ROOT / "outputs" / "tradeoff_summary"
    out.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(out / "runs.csv", index=False)
    charts.tradeoff(table, out / "tradeoff.png")
    compare = [r for r in ("original", "no_proxies", "habit_neutralized") if r in set(table["run"])]
    reports = {r: pd.read_csv(data.ROOT / "outputs" / r / "group_report.csv", index_col=0) for r in compare}
    charts.equal_chance_compare(reports, out / "equal_chance_before_after.png")
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="tradeoff_summary"):
        mlflow.log_artifacts(str(out))
    print(table.round(3).to_string(index=False))
