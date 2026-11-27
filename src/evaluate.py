"""Evaluation helpers."""
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "F1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def confusion(y_true, y_pred, labels):
    return confusion_matrix(y_true, y_pred, labels=labels).tolist()


def report_dict(y_true, y_pred, labels):
    return classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
