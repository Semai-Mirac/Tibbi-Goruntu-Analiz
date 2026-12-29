import numpy as np
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, f1_score, log_loss, roc_auc_score)

from .calibrate import softmax  # noqa: F401


def compute(task, p, y, source=None):
    """p: olasiliklar (N, C). chest AUROC'u kaynak basina hesaplanip ortalanir:
    birlesik AUROC, 'hangi set' bilgisini ogrenen bir modeli odullendirirdi."""
    out = dict(logloss=log_loss(y, p, labels=range(p.shape[1])),
               bal_acc=balanced_accuracy_score(y, p.argmax(1)),
               macro_f1=f1_score(y, p.argmax(1), average="macro"))
    risk = p[:, list(task.positive)].sum(1)
    pos = np.isin(y, task.positive)
    if source is not None and task.name == "chest":
        per = {s: roc_auc_score(pos[source == s], risk[source == s]) for s in np.unique(source)}
        out.update({f"auroc_{s}": v for s, v in per.items()})
        out["auroc"] = float(np.mean(list(per.values())))
    else:
        out["auroc"] = roc_auc_score(pos, risk)
    if task.name == "retina":
        out["qwk"] = cohen_kappa_score(y, p.argmax(1), weights="quadratic")
    return {k: float(v) for k, v in out.items()}
