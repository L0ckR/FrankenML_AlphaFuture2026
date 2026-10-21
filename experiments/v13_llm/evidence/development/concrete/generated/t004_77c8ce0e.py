import numpy as np
import pandas as pd


def transform(X):
    df = X.copy()

    drop_cols = [c for c in ("row_id", "strength_mpa") if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    def num(name):
        if name in df.columns:
            a = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
        else:
            a = np.zeros(len(df), dtype=float)
        return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)

    cement = num("cement")
    slag = num("blast_furnace_slag")
    fly = num("fly_ash")
    water = num("water")
    sp = num("superplasticizer")
    coarse = num("coarse_aggregate")
    fine = num("fine_aggregate")
    age = num("age_days")

    binder = cement + slag + fly
    total_agg = coarse + fine
    solids = binder + total_agg
    paste = binder + water + sp

    def div(a, b):
        out = np.zeros(len(a), dtype=float)
        m = b > 0.0
        out[m] = a[m] / b[m]
        return out

    age_c = np.maximum(age, 0.0)
    w_b = div(water, binder)
    log_age = np.log1p(age_c)
    sqrt_age = np.sqrt(age_c)

    df["water_to_binder_ratio"] = w_b
    df["water_to_solids"] = div(water, solids)
    df["aggregate_to_binder"] = div(total_agg, binder)
    df["slag_fraction"] = div(slag, binder)
    df["fly_ash_fraction"] = div(fly, binder)
    df["superplasticizer_to_binder"] = div(sp, binder)
    df["binder_to_paste_total"] = div(binder, paste)
    df["log_age"] = log_age
    df["sqrt_age"] = sqrt_age
    df["wb_ratio_x_log_age"] = w_b * log_age

    return df
