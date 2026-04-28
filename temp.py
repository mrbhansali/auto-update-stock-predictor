
import sqlite3


def get_history():
    conn = sqlite3.connect("results/metrics.db")
    cur = conn.cursor()
    rows = conn.execute(
        "SELECT * "
        "FROM runs ORDER BY id DESC "
    ).fetchall()
    return [
        {"id": r[0], "accuracy": r[2], "precision": r[3], "recall": r[4], "f1": r[5], "mcc": r[6], "roc_auc": r[7], "up_precision": r[8], "down_precision": r[9], "true_positives": r[10], "true_negatives": r[11], "false_positives": r[12], "false_negatives": r[13], "total_params": r[14]}
        for r in reversed(rows)
    ]

dict = get_history()

for i,entry in enumerate(dict):
    print(f"===Entry {i+1}===")
    print(entry)