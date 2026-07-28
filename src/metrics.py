from __future__ import annotations

import numpy as np


def confusion_matrix_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, inference_ms: float) -> dict[str, float | int | dict[str, int]]:
    counts = confusion_matrix_counts(y_true, y_pred)
    tp = counts["tp"]
    tn = counts["tn"]
    fp = counts["fp"]
    fn = counts["fn"]
    total = max(tp + tn + fp + fn, 1)

    accuracy = (tp + tn) / total
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    false_positive_rate = fp / max(fp + tn, 1)
    false_negative_rate = fn / max(fn + tp, 1)
    error_rate = (fp + fn) / total

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "false_positive_rate": round(false_positive_rate, 4),
        "false_negative_rate": round(false_negative_rate, 4),
        "error_rate": round(error_rate, 4),
        "inference_ms_per_tx": round(inference_ms, 4),
        "confusion_matrix": counts,
    }


def format_percent(value: float) -> str:
    return f"{value * 100:.2f}%"

