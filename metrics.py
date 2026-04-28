from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, classification_report, confusion_matrix

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, matthews_corrcoef,
    confusion_matrix, classification_report
)
import datetime
import numpy as np

def evaluate(y_test, y_pred, y_prob=None):
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        # --- Metadata ---
        "timestamp": datetime.datetime.now().isoformat(),

        # --- Test Set Classification Metrics ---
        "accuracy":round(accuracy_score(y_test, y_pred), 4),
        "precision":round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1":round(f1_score(y_test, y_pred, zero_division=0), 4),
        "mcc":round(matthews_corrcoef(y_test, y_pred), 4),

        "true_positives":int(tp),
        "true_negatives":int(tn),
        "false_positives":int(fp),
        "false_negatives":int(fn),

        "up_precision":round(precision_score(y_test, y_pred, pos_label=1, zero_division=0), 4),
        "down_precision":round(precision_score(y_test, y_pred, pos_label=0, zero_division=0), 4),
    }
    # --- AUC ---
    if y_prob is not None:
        metrics["roc_auc"] = round(roc_auc_score(y_test, y_prob), 4)

    return metrics