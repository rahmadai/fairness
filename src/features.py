"""Model features. The `age` column is never a ranking feature."""
ORIGINAL = ["graduation_year", "years_experience", "skill_match_score", "certificates",
            "digital_skills_listed", "cv_uploaded", "profile_completeness", "distance_km"]
AGE_PROXIES = []
EXPERIENCE_CAP = None


def build(df, drop_proxies=False):
    X = df[ORIGINAL].copy()
    if drop_proxies:
        X = X.drop(columns=AGE_PROXIES)
        X["years_experience"] = X["years_experience"].clip(upper=EXPERIENCE_CAP)
    return X
