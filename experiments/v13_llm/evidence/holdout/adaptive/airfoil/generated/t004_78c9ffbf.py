import numpy as np
import pandas as pd


def transform(X):
    # Row-wise physics features for airfoil self-noise (Brooks-Pope-Marcolini scaling).
    # Purely elementwise: each output row depends only on that input row.
    df = X.copy()
    eps = 1e-12   # fallback denominator for nonpositive values
    nu = 1.5e-5   # air kinematic viscosity (literal constant)

    def num_col(name):
        if name in df.columns:
            return np.asarray(pd.to_numeric(df[name], errors="coerce"), dtype=float)
        return np.full(len(df), np.nan)

    def safe_div(num, den):
        # Replace nonpositive denominators with eps; propagate NaN inputs.
        num = np.asarray(num, dtype=float)
        den = np.asarray(den, dtype=float)
        d = np.where(den > 0, den, eps)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            out = num / d
        return np.where(np.isnan(num) | np.isnan(den), np.nan, out)

    def safe_log10(a):
        # log10 only where the argument is > 0, otherwise NaN.
        a = np.asarray(a, dtype=float)
        pos = a > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            lg = np.log10(np.where(pos, a, 1.0))
        return np.where(pos, lg, np.nan)

    f = num_col("frequency_hz")
    alpha = num_col("attack_angle_deg")
    c = num_col("chord_length_m")
    u = num_col("free_stream_velocity")
    delta = num_col("suction_displacement_thickness")

    # 1) proven parent feature: Strouhal number St = f*delta/U
    df["log10_strouhal"] = safe_log10(safe_div(f * delta, u))
    # 2) chord Reynolds number Re_c = U*c/nu
    df["log10_re_chord"] = safe_log10(u * c / nu)
    # 3) thickness Reynolds number Re_d = U*delta/nu
    df["log10_re_thickness"] = safe_log10(u * delta / nu)
    # 4) reduced frequency k = f*c/U
    df["log10_reduced_freq"] = safe_log10(safe_div(f * c, u))
    # 5) thickness-to-chord ratio delta/c
    df["thickness_ratio"] = safe_div(delta, c)
    # 6) geometry-scaled angle of attack alpha*c/delta
    df["scaled_angle"] = alpha * safe_div(c, delta)

    return df
