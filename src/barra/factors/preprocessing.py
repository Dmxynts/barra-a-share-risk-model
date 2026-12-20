"""Cross-sectional MAD winsorization, cap-weighted standardization, and orthogonalization."""

from __future__ import annotations

import numpy as np


def mad_winsorize(x: np.ndarray, scale: float = 5.2) -> np.ndarray:
    """Clip cross-sectional outliers beyond median +/- scale * MAD."""
    out = x.astype(np.float64, copy=True)
    valid = np.isfinite(out)
    if valid.sum() < 3:
        return out
    vals = out[valid]
    med = np.median(vals)
    mad = np.median(np.abs(vals - med))
    if mad <= 1e-12:
        return out
    lo = med - scale * mad
    hi = med + scale * mad
    out[valid] = np.clip(vals, lo, hi)
    return out


def cap_weighted_standardize(x: np.ndarray, mv: np.ndarray) -> np.ndarray:
    """Standardize using cap-weighted mean and equal-weighted std (Barra convention)."""
    out = np.full_like(x, np.nan, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(mv) & (mv > 0)
    if valid.sum() < 3:
        return out
    xv = x[valid]
    wv = mv[valid]
    w_sum = wv.sum()
    if w_sum <= 0:
        return out
    mu_cap = float(np.dot(wv, xv) / w_sum)
    std_eq = float(np.std(xv, ddof=1))
    if std_eq <= 1e-12:
        out[valid] = 0.0
        return out
    out[valid] = (xv - mu_cap) / std_eq
    return out


def clean_descriptor(x: np.ndarray, mv: np.ndarray, mad_scale: float = 5.2) -> np.ndarray:
    """Apply MAD winsorization followed by cap-weighted standardization."""
    return cap_weighted_standardize(mad_winsorize(x, scale=mad_scale), mv)


def impute_by_industry(x: np.ndarray, industries: np.ndarray) -> np.ndarray:
    """Fill missing factor values with same-industry mean (fallback to 0.0)."""
    out = x.astype(np.float64, copy=True)
    missing = ~np.isfinite(out)
    if not np.any(missing):
        return out
    global_mean = float(np.nanmean(out)) if np.any(np.isfinite(out)) else 0.0
    for ind in np.unique(industries[missing]):
        ind_mask = industries == ind
        valid_ind = ind_mask & np.isfinite(out)
        fill_val = float(np.mean(out[valid_ind])) if np.any(valid_ind) else global_mean
        out[ind_mask & missing] = fill_val
    return out


def orthogonalize_to_factors(
    target: np.ndarray, basis: np.ndarray, mv: np.ndarray, mad_scale: float = 5.2
) -> np.ndarray:
    """Cap-weighted WLS residual of `target` against [1, basis], then re-standardize."""
    if basis.ndim == 1:
        basis_2d = basis[:, None]
    else:
        basis_2d = basis

    valid = (
        np.isfinite(target)
        & np.all(np.isfinite(basis_2d), axis=1)
        & np.isfinite(mv)
        & (mv > 0)
    )
    out = np.full_like(target, np.nan, dtype=np.float64)
    if valid.sum() <= basis_2d.shape[1] + 2:
        return out

    y = target[valid]
    X = np.column_stack([np.ones(valid.sum(), dtype=np.float64), basis_2d[valid]])
    w = mv[valid] / mv[valid].sum()
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw
    coef, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = y - X @ coef
    out[valid] = resid
    return clean_descriptor(out, mv, mad_scale=mad_scale)


def combine_descriptors(
    descriptors: list[tuple[np.ndarray, float]],
    mv: np.ndarray,
    industries: np.ndarray,
    mad_scale: float = 5.2,
) -> np.ndarray:
    """Standardize each descriptor, blend with dynamic non-null weights, impute & re-standardize."""
    standardized = [clean_descriptor(d, mv, mad_scale=mad_scale) for d, _ in descriptors]
    weights = np.array([w for _, w in descriptors], dtype=np.float64)

    n = len(mv)
    num = np.zeros(n, dtype=np.float64)
    den = np.zeros(n, dtype=np.float64)
    for arr, w in zip(standardized, weights):
        ok = np.isfinite(arr)
        num[ok] += w * arr[ok]
        den[ok] += w

    blended = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    blended = impute_by_industry(blended, industries)
    return clean_descriptor(blended, mv, mad_scale=mad_scale)
