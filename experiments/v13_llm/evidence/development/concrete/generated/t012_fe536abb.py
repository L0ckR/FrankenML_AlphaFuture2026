import numpy as np
import pandas as pd


def transform(X):
    """Add the row-wise water-to-binder (total cementitious materials) ratio.

    water_to_binder_ratio = water / max(cement + blast_furnace_slag + fly_ash, 1.0)

    All quantities are per-row constants; no cross-row information is used.
    """
    X = X.copy()

    cement = pd.to_numeric(X["cement"], errors="coerce").astype(float)
    slag = pd.to_numeric(X["blast_furnace_slag"], errors="coerce").astype(float)
    fly_ash = pd.to_numeric(X["fly_ash"], errors="coerce").astype(float)
    water = pd.to_numeric(X["water"], errors="coerce").astype(float)

    binder = cement + slag + fly_ash
    denom = np.maximum(binder.to_numpy(dtype=float), 1.0)

    ratio = water.to_numpy(dtype=float) / denom
    ratio = np.where(np.isfinite(ratio), ratio, 0.0)

    X["water_to_binder_ratio"] = ratio.astype(float)

    return X
