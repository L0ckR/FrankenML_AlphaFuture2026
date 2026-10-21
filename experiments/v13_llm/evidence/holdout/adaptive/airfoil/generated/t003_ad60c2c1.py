import numpy as np
import pandas as pd


def transform(X):
    # Row-wise displacement-thickness Strouhal number feature
    # (Brooks-Hodgson trailing-edge scaling): St = f * delta / U.
    df = X.copy()
    f = np.asarray(df["frequency_hz"], dtype=float)
    d = np.asarray(df["suction_displacement_thickness"], dtype=float)
    u = np.asarray(df["free_stream_velocity"], dtype=float)
    st = (f * d) / u
    # All inputs are strictly positive (f >= 200 Hz, delta >= 4e-4 m,
    # U >= 31.7 m/s), so log10 is well defined; the guard only keeps the
    # output finite if a pathological value ever appeared.
    st = np.where(np.isfinite(st) & (st > 0.0), st, 1e-12)
    df["log10_strouhal"] = np.log10(st)
    return df