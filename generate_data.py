"""Synthetic candidate-search data for a fairness audit (fixed seed).

Writes data/candidates.csv, data/searches.csv, data/impressions.csv and the hidden data/_truth.csv.
Planted problems:
  1. biased labels: recruiters contacted candidates aged 35+ less often, at the same true qualification
  2. age proxies: graduation_year (and partly years_experience) reveal age after the age column is dropped
  3. missing values: older candidates upload a CV less often, so `certificates` is missing; the pipeline fills 0
  4. small groups: the 45+ band has only a few candidates per search
Age has no direct effect on true qualification (only through real experience).
"""
import os

import numpy as np
import pandas as pd

SEED = int(os.environ.get("FAIRNESS_SEED", 42))
rng = np.random.default_rng(SEED)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

N_CAND, N_SEARCH, PER_SEARCH, TOP_CONTACT = 30000, 3000, 50, 5
ROLES = ["kurir", "admin gudang", "kasir", "security", "operator produksi",
         "driver", "cleaning service", "helper toko", "cook", "teknisi"]
CITIES = ["Jakarta", "Bekasi", "Cikarang", "Tangerang", "Depok", "Bogor", "Bandung", "Surabaya"]
CITY_W = np.array([0.22, 0.14, 0.10, 0.13, 0.08, 0.08, 0.13, 0.12])
GRAD_AGE = {"SMP": 15, "SMA/SMK": 18, "D3": 21}

# planted recruiter habit (ground truth, logged to MLflow)
BIAS_35, BIAS_45, NOISE = 1.0, 0.6, 0.8


def band(age):
    return pd.cut(age, [0, 24, 34, 44, 200], labels=["18-24", "25-34", "35-44", "45+"]).astype(str)


def main():
    os.makedirs(OUT, exist_ok=True)

    # ---- candidates
    age = np.clip(18 + rng.gamma(2.2, 5.5, N_CAND), 18, 55).astype(int)
    edu = rng.choice(list(GRAD_AGE), N_CAND, p=[0.2, 0.68, 0.12])
    grad_age = np.array([GRAD_AGE[e] for e in edu])
    age = np.maximum(age, grad_age + 1)
    exp = np.round(np.clip((age - grad_age - 1) * rng.uniform(0.2, 0.9, N_CAND) + rng.normal(0, 0.5, N_CAND), 0, None), 1)
    cert_true = rng.poisson(0.9, N_CAND)
    cv = rng.random(N_CAND) < np.clip(0.92 - 0.022 * (age - 18), 0.2, 0.95)          # older: fewer CV uploads
    digital = rng.random(N_CAND) < np.clip(0.88 - 0.02 * (age - 18), 0.2, 0.95)
    cand = pd.DataFrame({
        "candidate_id": [f"C{i:06d}" for i in range(N_CAND)],
        "age": age,
        "gender": rng.choice(["F", "M"], N_CAND, p=[0.38, 0.62]),
        "education": edu,
        "graduation_year": 2025 - (age - grad_age) + rng.integers(-1, 2, N_CAND),
        "years_experience": exp,
        "role_cluster": rng.choice(ROLES, N_CAND),
        "city": rng.choice(CITIES, N_CAND, p=CITY_W),
        "skill_match_score": np.round(rng.beta(2.5, 2.5, N_CAND), 3),
        "certificates": np.where(cv, cert_true, np.nan),                                # unknown without a CV
        "cv_uploaded": cv.astype(int),
        "digital_skills_listed": np.where(digital, rng.poisson(1.5, N_CAND), np.nan),
        "profile_completeness": np.round(np.clip(rng.beta(5, 2, N_CAND) - 0.006 * (age - 18), 0, 1), 2),
    })

    # ---- searches
    srch = pd.DataFrame({
        "search_id": [f"S{i:05d}" for i in range(N_SEARCH)],
        "role_cluster": rng.choice(ROLES, N_SEARCH),
        "city": rng.choice(CITIES, N_SEARCH, p=CITY_W),
        "searched_at": pd.Timestamp("2025-04-01") + pd.to_timedelta(np.sort(rng.uniform(0, 60, N_SEARCH)), unit="D"),
    })
    srch["query"] = srch["role_cluster"] + " " + srch["city"]

    # ---- retrieval: ~70% same city, rest from other cities, all from the searched role
    by_role_city = cand.groupby(["role_cluster", "city"]).indices
    by_role = cand.groupby("role_cluster").indices
    rows = []
    for s, (role, city) in enumerate(zip(srch["role_cluster"], srch["city"])):
        local = by_role_city[(role, city)]
        n_local = min(int(PER_SEARCH * 0.7), len(local))
        pick = rng.choice(local, n_local, replace=False)
        others = np.setdiff1d(by_role[role], local)
        pick = np.concatenate([pick, rng.choice(others, PER_SEARCH - n_local, replace=False)])
        same = np.r_[np.ones(n_local, bool), np.zeros(PER_SEARCH - n_local, bool)]
        dist = np.where(same, rng.gamma(2.0, 5.0, PER_SEARCH), rng.uniform(15, 70, PER_SEARCH))
        order = rng.permutation(PER_SEARCH)                                             # no retrieval-order leak
        rows.append(pd.DataFrame({"s": s, "c": pick[order], "distance_km": np.round(dist[order], 1)}))
    imp = pd.concat(rows, ignore_index=True)
    s, c = imp["s"].to_numpy(), imp["c"].to_numpy()

    # ---- hidden true qualification (no direct age term)
    true_score = (2.0 * cand["skill_match_score"].to_numpy()[c]
                  + 0.6 * np.minimum(exp[c], 3) / 3                                       # experience saturates at 3 years
                  + 0.4 * cert_true[c]
                  - 0.5 * (imp["distance_km"].to_numpy() > 20))
    imp["true_score"] = true_score
    imp["truly_qualified"] = (imp.groupby("s")["true_score"].rank(ascending=False, method="first")
                              <= 0.3 * PER_SEARCH).astype(int)

    # ---- biased historical recruiter label
    a = age[c]
    logit = (1.8 * true_score - BIAS_35 * (a >= 35) - BIAS_45 * (a >= 45)
             + 0.3 * cand["profile_completeness"].to_numpy()[c] + rng.normal(0, NOISE, len(imp)))
    imp["contacted"] = (pd.Series(logit).groupby(s).rank(ascending=False, method="first") <= TOP_CONTACT).astype(int)

    imp["search_id"] = srch["search_id"].to_numpy()[s]
    imp["candidate_id"] = cand["candidate_id"].to_numpy()[c]
    cand.to_csv(f"{OUT}/candidates.csv", index=False)
    srch.to_csv(f"{OUT}/searches.csv", index=False)
    imp[["search_id", "candidate_id", "distance_km", "contacted", "truly_qualified"]].to_csv(f"{OUT}/impressions.csv", index=False)
    imp.assign(certificates_true=cert_true[c], contact_logit=logit)[
        ["search_id", "candidate_id", "true_score", "certificates_true", "contact_logit"]].to_csv(f"{OUT}/_truth.csv", index=False)

    b = band(pd.Series(age[c]))
    print(f"candidates={len(cand)} searches={len(srch)} impressions={len(imp)}")
    print("share of impressions by band:", b.value_counts(normalize=True).sort_index().round(3).to_dict())
    print("truly qualified rate by band:", imp.groupby(b.values)["truly_qualified"].mean().round(3).to_dict())
    print("contacted rate by band      :", imp.groupby(b.values)["contacted"].mean().round(3).to_dict())
    print("certificates missing by band:", cand.groupby(band(cand["age"]))["certificates"].apply(lambda x: x.isna().mean()).round(2).to_dict())
    print("corr(age, graduation_year) =", round(np.corrcoef(cand["age"], cand["graduation_year"])[0, 1], 3),
          " corr(age, years_experience) =", round(np.corrcoef(cand["age"], cand["years_experience"])[0, 1], 3))


if __name__ == "__main__":
    main()
