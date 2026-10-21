import numpy as np
import pandas as pd


def transform(X):
    """Add a row-wise 'ellipse perimeter excess' ratio.

    p_ell is the Ramanujan perimeter of a smooth ellipse sharing the bean's
    own major/minor axis lengths (full diameters, hence the pi/2 factor):
        p_ell = (pi/2) * (3*(a+b) - sqrt((3a+b)*(a+3b)))
    The new column is Perimeter / p_ell, which cancels out size and aspect
    ratio and isolates boundary roughness/indentation. Fallback value is 1.0
    whenever p_ell is not a positive finite number (or Perimeter is not
    finite). Uses only row-wise arithmetic on Perimeter, MajorAxisLength and
    MinorAxisLength; all original columns are preserved.
    """
    out = X.copy()

    a = pd.to_numeric(out["MajorAxisLength"], errors="coerce").to_numpy(dtype=float)
    b = pd.to_numeric(out["MinorAxisLength"], errors="coerce").to_numpy(dtype=float)
    per = pd.to_numeric(out["Perimeter"], errors="coerce").to_numpy(dtype=float)

    root = np.sqrt(np.maximum((3.0 * a + b) * (a + 3.0 * b), 0.0))
    p_ell = (np.pi / 2.0) * (3.0 * (a + b) - root)

    ok = np.isfinite(p_ell) & (p_ell > 0.0)
    denom = np.where(ok, p_ell, 1.0)
    ratio = np.where(ok & np.isfinite(per), per / denom, 1.0)

    out["EllipsePerimeterExcess"] = ratio
    return out
