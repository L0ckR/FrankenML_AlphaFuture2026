import pandas as pd


def transform(X):
    out = X.copy()
    low = out["content"].astype(object).str.lower()
    out["url_like_cnt"] = low.str.count(r'https?://|www\.|\.com|\.net|\.org|\.tv|/user').fillna(0).astype(float)
    out["handle_like_cnt"] = low.str.count(r'\b(?=[a-z0-9]*[a-z])(?=[a-z0-9]*[0-9])[a-z0-9_]{5,}\b').fillna(0).astype(float)
    out["bracket_cnt"] = low.str.count(r'\[|\]').fillna(0).astype(float)
    return out
