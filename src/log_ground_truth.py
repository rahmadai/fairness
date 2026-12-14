"""Log the planted ground truth and the audit charts to MLflow as the `ground_truth` run."""
import mlflow

import generate_data as G
from src import audit, charts, data
from src.train import EXPERIMENT

if __name__ == "__main__":
    mlflow.set_tracking_uri(f"sqlite:///{data.ROOT / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENT)
    mlflow.set_experiment_tag("mlflow.experimentKind", "custom_model_development")   # open in the Model training view
    df = data.load()
    out = data.ROOT / "outputs" / "ground_truth"
    out.mkdir(parents=True, exist_ok=True)
    rates = audit.contact_rates(df)
    rates.round(3).to_csv(out / "contact_rates_by_band.csv")
    charts.label_bias_bars(rates, out / "label_bias.png")
    charts.proxy_bars(audit.proxy_correlations(df), out / "age_proxies.png")
    with mlflow.start_run(run_name="ground_truth"):
        mlflow.log_params({"seed": G.SEED, "bias_age_35plus": G.BIAS_35, "bias_age_45plus_extra": G.BIAS_45,
                           "recruiter_noise_sd": G.NOISE, "contacts_per_search": G.TOP_CONTACT,
                           "true_score": "2.0*skill + 0.6*min(exp,3)/3 + 0.4*certificates - 0.5*(distance>20)",
                           "truly_qualified": "top 30% of true_score per search"})
        for band, r in rates.iterrows():
            key = band.replace("-", "_").replace("+", "plus")
            mlflow.log_metric(f"qualified_rate_{key}", r["truly_qualified"])
            mlflow.log_metric(f"contact_rate_{key}", r["contacted"])
        mlflow.log_artifacts(str(out))
    print(rates.round(3))
