"""Compute all held-out scores using a single, explicit label order."""

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .data_loader import LABELS


def evaluate(y_true, y_pred):
    ids = list(range(len(LABELS)))
    if not len(y_true) or (set(y_true) | set(y_pred)) - set(ids):
        raise ValueError("Supply nonempty vectors of labels from 0 through 5.")
    scores = {"accuracy": float(accuracy_score(y_true, y_pred))}
    for avg in ["macro", "weighted", None]:
        p, r, f, n = precision_recall_fscore_support(
            y_true, y_pred, labels=ids, average=avg, zero_division=0
        )
        if avg:
            scores.update(
                {f"{avg}_precision": float(p), f"{avg}_recall": float(r), f"{avg}_f1": float(f)}
            )
        else:
            scores["per_class"] = {
                label: dict(
                    precision=float(p[i]), recall=float(r[i]), f1=float(f[i]), support=int(n[i])
                )
                for i, label in enumerate(LABELS)
            }
    scores["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=ids).tolist()
    return scores
