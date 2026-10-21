import numpy as np
import pandas as pd


def transform(X):
    X = X.copy()
    if "release_year" in X.columns and "user_age" in X.columns:
        year = pd.to_numeric(X["release_year"], errors="coerce")
        age = pd.to_numeric(X["user_age"], errors="coerce")
        X["age_at_release"] = age - (1998.0 - year)
    else:
        X["age_at_release"] = np.nan
    return X