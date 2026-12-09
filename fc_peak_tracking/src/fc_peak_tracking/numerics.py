"""Numerical primitives.

Implemented in NumPy so the package runs identically where SciPy is absent
(the target platform here has NumPy/pandas/matplotlib only).  SciPy is used for
cross-checking in the unit tests, not as a runtime requirement.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Savitzky-Golay
# ---------------------------------------------------------------------------
def savgol_coeffs(window: int, polyorder: int) -> np.ndarray:
    if window % 2 == 0:
        raise ValueError("Savitzky-Golay window must be odd")
    if polyorder >= window:
        raise ValueError("polyorder must be smaller than the window")
    half = window // 2
    x = np.arange(-half, half + 1, dtype=float)
    A = np.vander(x, polyorder + 1, increasing=True)
    # smoothing coefficients = first row of pseudo-inverse
    return np.linalg.pinv(A)[0]


def savgol_filter(y: np.ndarray, window: int, polyorder: int, mask: np.ndarray | None = None) -> np.ndarray:
    """Savitzky-Golay smoothing with edge handling and optional point mask.

    ``mask`` marks usable samples; unusable samples (NaN, gaps) are replaced by
    linear interpolation before filtering so that gaps do not bleed into the
    fit, and are set back to NaN afterwards.
    """
    y = np.asarray(y, dtype=float)
    out = np.full_like(y, np.nan)
    if y.size < 3:
        return y.copy()
    window = min(window if window % 2 == 1 else window - 1, y.size if y.size % 2 == 1 else y.size - 1)
    if window <= polyorder:
        return y.copy()
    usable = np.isfinite(y) if mask is None else (np.isfinite(y) & mask)
    if usable.sum() < polyorder + 2:
        return y.copy()
    if not usable.all():
        idx = np.arange(y.size)
        filled = np.interp(idx, idx[usable], y[usable])
    else:
        filled = y.copy()
    c = savgol_coeffs(window, polyorder)
    half = window // 2
    padded = np.concatenate([filled[half:0:-1], filled, filled[-2:-half - 2:-1]])
    smooth = np.convolve(padded, c[::-1], mode="valid")
    out[usable] = smooth[usable]
    return out


# ---------------------------------------------------------------------------
# Peak finding (SciPy-equivalent semantics, deterministic)
# ---------------------------------------------------------------------------
def _plateau_midpoints(y: np.ndarray) -> np.ndarray:
    """Indices of flat-top maxima, SciPy-style (midpoint of the plateau)."""
    n = y.size
    idx = []
    i = 0
    while i < n - 1:
        if y[i] == y[i + 1]:
            j = i
            while j + 1 < n and y[j + 1] == y[i]:
                j += 1
            if (i == 0 or y[i - 1] < y[i]) and (j == n - 1 or y[j + 1] < y[j]):
                idx.append((i + j) // 2)
            i = j + 1
        else:
            i += 1
    return np.asarray(idx, dtype=int)


def _candidate_maxima(y: np.ndarray) -> np.ndarray:
    if y.size < 3:
        return np.zeros(0, dtype=int)
    inner = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] > y[2:])) + 1
    # plateau handling: a run of equal values that then decreases
    edge = np.concatenate([[0], inner, [y.size - 1]]) if inner.size else np.array([0, y.size - 1])
    return np.unique(np.concatenate([_plateau_midpoints(y), inner]))


def _prominence(y: np.ndarray, peaks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prominence and base positions for interior maxima (SciPy semantics)."""
    n = y.size
    prom = np.zeros(peaks.size)
    left_base = np.zeros(peaks.size, dtype=int)
    right_base = np.zeros(peaks.size, dtype=int)
    for k, p in enumerate(peaks):
        h = y[p]
        # left: descend until a point higher than the peak, tracking the lowest level
        l = p
        minL = h
        while l > 0 and y[l - 1] <= h:
            l -= 1
            if y[l] < minL:
                minL = y[l]
        # right
        r = p
        minR = h
        while r < n - 1 and y[r + 1] <= h:
            r += 1
            if y[r] < minR:
                minR = y[r]
        # prominence = height above the higher of the two lowest contours
        base = max(minL, minR)
        prom[k] = max(h - base, 0.0)
        left_base[k] = l
        right_base[k] = r
    return prom, left_base, right_base


def find_peaks(y: np.ndarray, prominence: float | None = None, width: bool = True,
               rel_height: float = 0.5) -> dict:
    """Find local maxima with SciPy-compatible prominence semantics.

    Returns a dict with ``peaks`` (indices), ``prominences``, ``left_bases``,
    ``right_bases``, ``widths``, ``left_ips``, ``right_ips``.  Edge maxima are
    not reported (same as SciPy).
    """
    y = np.asarray(y, dtype=float)
    if y.size < 3 or not np.all(np.isfinite(y)):
        return {"peaks": np.zeros(0, int), "prominences": np.zeros(0), "left_bases": np.zeros(0, int),
                "right_bases": np.zeros(0, int), "widths": np.zeros(0), "left_ips": np.zeros(0),
                "right_ips": np.zeros(0)}
    peaks = _candidate_maxima(y)
    peaks = peaks[(peaks > 0) & (peaks < y.size - 1)]
    if peaks.size == 0:
        return {"peaks": peaks, "prominences": np.zeros(0), "left_bases": np.zeros(0, int),
                "right_bases": np.zeros(0, int), "widths": np.zeros(0), "left_ips": np.zeros(0),
                "right_ips": np.zeros(0)}
    prom, lb, rb = _prominence(y, peaks)
    if prominence is not None:
        keep = prom >= prominence
        peaks, prom, lb, rb = peaks[keep], prom[keep], lb[keep], rb[keep]
    widths = np.zeros(peaks.size)
    lips = np.zeros(peaks.size)
    rips = np.zeros(peaks.size)
    if width and peaks.size:
        for k, p in enumerate(peaks):
            half = y[p] - rel_height * prom[k]
            i = p - 1
            while i > lb[k] and y[i] > half:
                i -= 1
            left_ip = float(i)
            if i < p and y[i] <= half < y[i + 1]:
                left_ip = i + (half - y[i]) / (y[i + 1] - y[i])
            i = p + 1
            while i < rb[k] and y[i] > half:
                i += 1
            right_ip = float(i)
            if i > p and y[i] <= half < y[i - 1]:
                right_ip = i - (half - y[i]) / (y[i - 1] - y[i])
            lips[k] = left_ip
            rips[k] = right_ip
            widths[k] = right_ip - left_ip
    order = np.argsort(peaks)
    return {"peaks": peaks[order], "prominences": prom[order], "left_bases": lb[order],
            "right_bases": rb[order], "widths": widths[order], "left_ips": lips[order],
            "right_ips": rips[order]}


# ---------------------------------------------------------------------------
# Interpolation
# ---------------------------------------------------------------------------
def pchip_interp(x: np.ndarray, y: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """Monotone shape-preserving cubic (Fritsch-Carlson), extrapolation disabled."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xi = np.asarray(xi, float)
    n = x.size
    h = np.diff(x)
    delta = np.diff(y) / h
    d = np.zeros(n)
    if n == 2:
        d[:] = delta[0]
    else:
        for k in range(1, n - 1):
            if delta[k - 1] * delta[k] <= 0:
                d[k] = 0.0
            else:
                w1 = 2 * h[k] + h[k - 1]
                w2 = h[k] + 2 * h[k - 1]
                d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
        d[0] = ((2 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
        if np.sign(d[0]) != np.sign(delta[0]):
            d[0] = 0.0
        elif np.sign(delta[0]) != np.sign(delta[1]) and abs(d[0]) > 3 * abs(delta[0]):
            d[0] = 3 * delta[0]
        d[-1] = ((2 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
        if np.sign(d[-1]) != np.sign(delta[-1]):
            d[-1] = 0.0
        elif np.sign(delta[-1]) != np.sign(delta[-2]) and abs(d[-1]) > 3 * abs(delta[-1]):
            d[-1] = 3 * delta[-1]
    k = np.clip(np.searchsorted(x, xi, side="right") - 1, 0, n - 2)
    t = (xi - x[k]) / h[k]
    t2 = t * t
    t3 = t2 * t
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    out = h00 * y[k] + h10 * h[k] * d[k] + h01 * y[k + 1] + h11 * h[k] * d[k + 1]
    out = np.where((xi < x[0]) | (xi > x[-1]), np.nan, out)
    return out


# ---------------------------------------------------------------------------
# Asymmetric least squares baseline (pentadiagonal solver)
# ---------------------------------------------------------------------------
def _solve_banded_5(band: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Solve W x = d for a symmetric positive definite pentadiagonal matrix.

    ``band`` has shape (5, n): row 0 = W[i, i-2], row 1 = W[i, i-1],
    row 2 = W[i, i], row 3 = W[i, i+1], row 4 = W[i, i+2] (unused entries are
    ignored).  Banded Cholesky, O(n).
    """
    n = d.size
    if n == 0:
        return np.zeros(0)
    w0 = band[2]           # W[i, i]
    w_dn1 = band[1]        # W[i, i-1]  (== W[i-1, i])
    w_dn2 = band[0]        # W[i, i-2]  (== W[i-2, i])
    L2 = np.zeros(n)       # L[i, i-2]
    L1 = np.zeros(n)       # L[i, i-1]
    Ld = np.zeros(n)       # L[i, i]
    for i in range(n):
        s2 = w0[i] - L1[i] * L1[i] - L2[i] * L2[i]
        if not np.isfinite(s2) or s2 <= 0:
            s2 = max(abs(s2), 1e-12) if np.isfinite(s2) else 1e-12
        Ld[i] = np.sqrt(s2)
        if i + 1 < n:
            L1[i + 1] = (w_dn1[i + 1] - L2[i + 1] * L1[i]) / Ld[i]
        if i + 2 < n:
            L2[i + 2] = w_dn2[i + 2] / Ld[i]
    y = np.zeros(n)
    for i in range(n):
        acc = d[i]
        if i >= 1:
            acc -= L1[i] * y[i - 1]
        if i >= 2:
            acc -= L2[i] * y[i - 2]
        y[i] = acc / Ld[i]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        acc = y[i]
        if i + 1 < n:
            acc -= L1[i + 1] * x[i + 1]
        if i + 2 < n:
            acc -= L2[i + 2] * x[i + 2]
        x[i] = acc / Ld[i]
    return x


def asymmetric_least_squares(y: np.ndarray, smoothness: float, asymmetry: float,
                             iterations: int = 25, mask: np.ndarray | None = None) -> np.ndarray:
    """Eilers asymmetric least squares baseline.  ``asymmetry`` small -> baseline below peaks."""
    y = np.asarray(y, float)
    n = y.size
    if n < 3:
        return y.copy()
    m = np.ones(n) if mask is None else mask.astype(float)
    yv = np.where(np.isfinite(y), y, 0.0)
    finite = np.isfinite(y)
    w = finite.astype(float) * m
    # (D^T D) for second differences, banded: [0]=+1, [1]=-4, [2]=6, [3]=-4, [4]=+1
    Pband = np.zeros((5, n))
    Pband[2, :] = 6.0
    Pband[1, :-1] = -4.0
    Pband[3, 1:] = -4.0
    Pband[0, :-2] = 1.0
    Pband[4, 2:] = 1.0
    # boundary rows of D contain only one / two second differences
    if n >= 2:
        Pband[2, 0] = 1.0
        Pband[2, n - 1] = 1.0
    if n >= 3:
        Pband[2, 1] = 5.0
        Pband[2, n - 2] = 5.0
    z = yv.copy()
    for _ in range(iterations):
        band = smoothness * Pband
        band[2, :] += w
        z = _solve_banded_5(band, w * yv)
        w = np.where(finite, np.where(yv > z, asymmetry, 1.0 - asymmetry), 0.0) * m
    return z


# ---------------------------------------------------------------------------
# Robust statistics & misc
# ---------------------------------------------------------------------------
def mad_sigma(r: np.ndarray) -> float:
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return float("nan")
    med = np.median(r)
    return float(1.4826 * np.median(np.abs(r - med)))


def huber(z: float, delta: float) -> float:
    a = abs(z)
    if a <= delta:
        return 0.5 * z * z
    return delta * (a - 0.5 * delta)


def centered_cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a - a.mean()
    b = b - b.mean()
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), 0.0, 1.0))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), 0.0, 1.0))


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open [start, stop) runs where mask is True."""
    m = np.asarray(mask, bool)
    if m.size == 0:
        return []
    d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    starts = np.flatnonzero(d == 1)
    stops = np.flatnonzero(d == -1)
    return [(int(s), int(e)) for s, e in zip(starts, stops)]


def trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """Trapezoidal integral, compatible with NumPy 1.x and 2.x."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    if y.size < 2:
        return 0.0
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))
