import pandas as pd
import numpy as np


def transform(X):
    """Row-wise feature transform.

    Adds one derived column:
      glazed_area = glazing_area * surface_area
    (estimated absolute glazed envelope area). All original columns,
    row order and index are preserved. Each output row depends only on
    that row's own values and literal constants.
    """
    out = X.copy()

    ga = pd.to_numeric(out["glazing_area"], errors="coerce")
    sa = pd.to_numeric(out["surface_area"], errors="coerce")

    # Row-wise product of the glazing fraction and total surface area.
    glazed = ga * sa

    # Guard against non-finite results (inputs are finite per profile,
    # but keep the output finite in all cases).
    glazed = np.where(np.isfinite(glazed), glazed, np.nan)
    glazed = pd.Series(glazed, index=out.index, dtype=float)
    glazed = glazed.fillna(0.0)

    out["glazed_area"] = glazed
    return out
