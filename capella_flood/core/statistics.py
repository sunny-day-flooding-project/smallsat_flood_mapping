"""Statistics used by the stage 3 figures.

Where this fits
---------------
* :func:`sensitivity_indices`: variance decomposition of the score over
  the sweep (figure 3, stage 3a).
* :func:`roc_auc`: separability of flooded and dry pixels (figures 7 and
  12, stages 3c and 3d).
* :func:`firth_logistic_fit`: detection probability against feature size
  (figure 8, stage 3c).
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Array math.
import numpy as np
# Ranks for the AUC.
from scipy import stats


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
def sensitivity_indices(y, factors):
    """Compute first-order and total sensitivity indices on a grid.

    Parameters
    ----------
    y : numpy.ndarray
        Response per grid point.
    factors : dict
        Parameter name -> value per grid point.

    Returns
    -------
    dict
        ``{name: (first_order, total)}``. First order:
        ``Var(E[y | x_i]) / Var(y)``; total: ``E[Var(y | x_~i)] / Var(y)``
        (the share of variance that disappears when every *other*
        parameter is fixed). Exact on a full-factorial grid with equal
        weights.

    References
    ----------
    .. [1] Sobol', I. M. (2001). Math. Comput. Simul. 55, 271-280
    .. [2] Saltelli, A. et al. (2008). Global Sensitivity Analysis: The
           Primer. Wiley (ch. 4)
    """
    # Finite responses only.
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    y = y[ok]
    total_var = y.var()
    out = {}
    for name in factors:
        x = np.asarray(factors[name])[ok]
        # A constant response has nothing to explain.
        if total_var == 0:
            out[name] = (0.0, 0.0)
            continue
        # E[y | x_i]: mean response for each value of the parameter.
        _, inv, counts = np.unique(x, return_inverse=True,
                                   return_counts=True)
        means = np.bincount(inv, weights=y) / counts
        # Variance of those means, as a share of the total variance.
        first = float(np.sum(counts * (means - y.mean()) ** 2)
                      / y.size / total_var)
        # Groups in which every *other* parameter is fixed.
        others = [np.asarray(factors[o])[ok] for o in factors if o != name]
        if others:
            key = np.unique(np.column_stack(others), axis=0,
                            return_inverse=True)[1].ravel()
            n_g = np.bincount(key)
            m_g = np.bincount(key, weights=y) / n_g
            # Sum of squares within each group = variance left when the
            # other parameters are fixed.
            within = np.bincount(key, weights=(y - m_g[key]) ** 2)
            total = float(within.sum() / y.size / total_var)
        else:
            # A single parameter explains alone what it explains in total.
            total = first
        out[name] = (first, total)
    return out


# --------------------------------------------------------------------------
# 7. Separability of the flood index
# --------------------------------------------------------------------------
def roc_auc(pos, neg, direction="high"):
    """Compute the area under the ROC curve of two samples.

    The AUC is the probability that the index of a positive pixel is more
    flood-like than that of a negative one. Ties count one half
    (Mann-Whitney U / (n_pos * n_neg)).

    Parameters
    ----------
    pos, neg : array_like
        Index values of the positive (observed) and negative (background)
        pixels; NaN is ignored.
    direction : {"high", "low"}, default "high"
        Whether flood-like means high or low index values.

    Returns
    -------
    float
        AUC in ``[0, 1]``; NaN if a sample is empty.

    References
    ----------
    .. [1] Hanley, J. A., McNeil, B. J. (1982). Radiology 143(1), 29-36
    """
    # Finite values only.
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    # Mann-Whitney U from the rank sum of the positives (average ranks
    # for ties).
    ranks = stats.rankdata(np.concatenate([pos, neg]))
    u = ranks[:pos.size].sum() - pos.size * (pos.size + 1) / 2
    a = u / (pos.size * neg.size)
    # For "low", flood-like means smaller values.
    return float(a if direction == "high" else 1 - a)


# --------------------------------------------------------------------------
# 8. Detection against feature size
# --------------------------------------------------------------------------
def firth_logistic_fit(x, y, n, iters=200):
    """Fit a bias-reduced (Firth) logistic regression of y/n on x.

    Parameters
    ----------
    x : array_like
        Predictor (e.g. log10 feature area).
    y : array_like
        Successes (maps that detect the feature).
    n : array_like
        Trials (maps considered).
    iters : int, default 200
        Maximum Newton iterations.

    Returns
    -------
    numpy.ndarray
        ``(intercept, slope)``; finite even under complete separation.

    References
    ----------
    .. [1] Firth, D. (1993). Biometrika 80(1), 27-38
    .. [2] Heinze, G., Schemper, M. (2002). Stat. Med. 21(16), 2409-2419
    """
    # Design matrix [1, x].
    X = np.column_stack([np.ones(len(x)), np.asarray(x, float)])
    y, n = np.asarray(y, float), np.asarray(n, float)
    beta = np.zeros(2)
    for _ in range(iters):
        # Fitted probabilities (clipped logits avoid overflow).
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        # Binomial weights and the Fisher information.
        w = n * p * (1 - p)
        info = X.T @ (X * w[:, None]) + 1e-12 * np.eye(2)
        inv = np.linalg.inv(info)
        # Leverages (diagonal of the hat matrix).
        h = w * np.einsum("ij,jk,ik->i", X, inv, X)
        # Newton step on the Firth-modified score.
        step = inv @ (X.T @ (y - n * p + h * (0.5 - p)))
        # Damp the first iterations.
        norm = np.abs(step).max()
        if norm > 5:
            step *= 5 / norm
        beta += step
        if norm < 1e-9:
            break
    return beta
