"""Plain-Python classification metrics (no scikit-learn dependency)."""
from typing import Optional

ERROR_LABEL = "error"  # used when the classifier produced no label


def confusion_matrix(y_true: list[str], y_pred: list[Optional[str]], labels: list[str]) -> dict:
    """Nested dict: matrix[true_label][predicted_label] = count.

    Predicted columns include ERROR_LABEL for runs where classification failed.
    """
    cols = labels + [ERROR_LABEL]
    matrix = {t: {p: 0 for p in cols} for t in labels}
    for t, p in zip(y_true, y_pred):
        matrix[t][p if p in labels else ERROR_LABEL] += 1
    return matrix


def per_class_metrics(y_true: list[str], y_pred: list[Optional[str]], labels: list[str]) -> dict:
    out = {}
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(1 for t in y_true if t == label),
        }
    return out


def accuracy(y_true: list, y_pred: list) -> float:
    if not y_true:
        return 0.0
    return round(sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true), 4)


def macro_f1(per_class: dict) -> float:
    if not per_class:
        return 0.0
    return round(sum(m["f1"] for m in per_class.values()) / len(per_class), 4)


def rate(flags: list[bool]) -> float:
    return round(sum(flags) / len(flags), 4) if flags else 0.0


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile; pct in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, round(pct / 100 * len(ordered) + 0.5) - 1))
    return round(ordered[k], 1)
