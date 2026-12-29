"""Olasilik kalibrasyonu ve triyaj esikleri. Yalnizca dogrulama verisiyle cagrilir."""
import numpy as np
from scipy.optimize import minimize, minimize_scalar


def softmax(z):
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def fit_temperature(z, y):
    f = lambda t: -np.log(softmax(z / np.exp(t))[np.arange(len(y)), y] + 1e-12).mean()
    return float(np.exp(minimize_scalar(f, bounds=(-2, 2), method="bounded").x))


def fit_platt(z, y):
    """Ikili model icin: logit farki -> a*d + b."""
    d = z[:, 1] - z[:, 0]
    s = 2 * y - 1
    f = lambda q: np.logaddexp(0, -s * (q[0] * d + q[1])).mean() + 1e-4 * (q[0] - 1) ** 2
    return [float(v) for v in minimize(f, [1.0, 0.0]).x]


def apply(z, cal):
    if "platt" in cal:
        a, b = cal["platt"]
        p = 1 / (1 + np.exp(-(a * (z[:, 1] - z[:, 0]) + b)))
        return np.stack([1 - p, p], 1)
    return softmax(z / cal["temperature"])


def thresholds(risk, pos, sens=0.95, spec=0.90):
    """low: duyarlilik >= sens saglayan en yuksek esik. high: ozgulluk >= spec saglayan en dusuk esik."""
    from sklearn.metrics import roc_curve  # yalniz egitim ortaminda gerekli
    fpr, tpr, t = roc_curve(pos, risk, drop_intermediate=False)
    low = t[np.argmax(tpr >= sens)]
    ok = np.where(1 - fpr >= spec)[0]
    high = t[ok[-1]]
    low, high = sorted((float(min(low, 1)), float(min(high, 1))))
    return dict(low=low, high=high)


def ece(p, y, bins=10):
    conf, hit = p.max(1), p.argmax(1) == y
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(conf[b == k].mean() - hit[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any()))
