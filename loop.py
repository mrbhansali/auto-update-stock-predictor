from pathlib import Path
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")
import subprocess
import sys
import re
import ast
import sqlite3
from google import genai
from groq import Groq
import datetime
from features import extract_features

TRAIN = "new.py"
PROGRAM = "program.md"
NEW = "new.py"
FEATURE_PROGRAM = "feature_program.md"
FEATURE = "features.py"
#==============Data===================
def generate_target(df):
    target_df = df.copy()
    target_df['next_day_close'] = target_df['Close'].shift(-1)
    target_df['target'] = (target_df['next_day_close'] > target_df['Close']).astype(int)
    target_df = target_df.replace([np.inf, -np.inf], np.nan)
    return target_df.dropna()

def make_data(df):
    features = extract_features(df)
    data_with_target = generate_target(features).iloc[:,5:]
    data_with_target.to_csv('processed_data.csv', index=False)
    return
#================SQLite3========================
#______SAVE metrics to database______
def save_to_sqlite(metrics: dict, db_path="results/metrics.db"):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp         TEXT,
            accuracy          REAL,
            precision         REAL,
            recall            REAL,
            f1                REAL,
            mcc               REAL,
            roc_auc           REAL,
            up_precision      REAL,
            down_precision    REAL,
            true_positives    INTEGER,
            true_negatives    INTEGER,
            false_positives   INTEGER,
            false_negatives   INTEGER,
            total_params  TEXT

        )"""
    )

    # 3. Ensure the columns listed match the values in the tuple below
    cur.execute("""
        INSERT INTO runs 
        (timestamp, accuracy, precision, recall, f1, mcc, roc_auc, 
         up_precision, down_precision, true_positives, true_negatives, false_positives, false_negatives, total_params)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        metrics["timestamp"],
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
        metrics["mcc"],
        metrics.get("roc_auc"),
        metrics.get("up_precision"),   
        metrics.get("down_precision"),
        metrics["true_positives"],
        metrics["true_negatives"],
        metrics["false_positives"],
        metrics["false_negatives"],
        metrics.get("total_params")
    ))

    conn.commit()
    print(f"Saved to {db_path}")
    return conn

#______Retrieve metrics history from database______
def get_history(conn, n: int = 10) -> list[dict]:
    rows = conn.execute(
        "SELECT timestamp, accuracy, precision, recall, f1, mcc, roc_auc, up_precision, down_precision, true_positives, true_negatives, false_positives, false_negatives,total_params "
        "FROM runs ORDER BY id DESC LIMIT ?", (n,)
    ).fetchall()
    return [
        {"timestamp": r[0], "accuracy": r[1], "precision": r[2], "recall": r[3], "f1": r[4], "mcc": r[5], "roc_auc": r[6], "up_precision": r[7], "down_precision": r[8], "true_positives": r[9], "true_negatives": r[10], "false_positives": r[11], "false_negatives": r[12], "total_params": r[13]}
        for r in reversed(rows)
    ]

# print(get_history(sqlite3.connect("results/metrics.db"), n=5))

def parse_training_logs(log_string):
    # Dictionary to hold the final results
    result = {}
    
    # 1. Extract Epoch data using Regex
    # Matches "Epoch X/X", "accuracy", "loss", "val_accuracy", and "val_loss"
    epoch_pattern = re.compile(
        r"Epoch (\d+)/\d+.*?accuracy: ([\d.]+).+?loss: ([\d.]+).+?val_accuracy: ([\d.]+).+?val_loss: ([\d.]+)",
        re.DOTALL
    )
    
    epochs_list = []
    for match in epoch_pattern.finditer(log_string):
        epochs_list.append({
            "epoch": int(match.group(1)),
            "accuracy": float(match.group(2)),
            "loss": float(match.group(3)),
            "val_accuracy": float(match.group(4)),
            "val_loss": float(match.group(5))
        })
    
    result['epochs'] = epochs_list

    # 2. Extract the final evaluation metrics dictionary
    # Look for the string starting with {'timestamp' and ending with }
    metrics_pattern = re.search(r"\{'timestamp'.*?\}", log_string, re.DOTALL)
    
    if metrics_pattern:
        # ast.literal_eval converts the string dictionary to a real Python dict safely
        metrics_dict = ast.literal_eval(metrics_pattern.group(0))
        # Merge the metrics into our main result dictionary
        result.update(metrics_dict)
    
    # 3. Extract Model Architecture (Layers)
    # This regex looks for text between the pipe symbols
    merged = re.sub(
        r'\|\s*([\w]+)\s*\|\s*(\([^)]+\))\s*\|\s*([\d,]+)\s*\|[^\n]*\n[^\n]*\|\s*\((\w+)\)[^\n]*',
        r'| \1 (\4) | \2 | \3 |',
        log_string
    )

    # Step 2: Match all (now-normalized) single-line rows.
    layer_pattern = re.compile(
        r'^\|\s*([\w]+)\s*\(([\w]+)\)\s*\|\s*\(([^)]+)\)\s*\|\s*([\d,]+)\s*\|',
        re.MULTILINE
    )

    layers = []
    for match in layer_pattern.finditer(merged):
        layers.append({
            "layer_name": match.group(1),
            "layer_type": match.group(2),
            "output_shape": match.group(3),
            "params": int(match.group(4).replace(',', ''))
        })
    result['model_layers'] = layers
    

    # 4. Extract Total Parameters Summary
    total_params = re.search(r"Total params:\s*([\d,]+)", log_string)
    if total_params:
        result['total_params'] = int(total_params.group(1).replace(',', ''))

    return result

#=====================FILES RUNIING========================
def run_training(path):
    """Run train.py, return (output_text, succeeded)."""
    try:
        proc = subprocess.run(
            [sys.executable, TRAIN],
            capture_output=True,
            text=True
        )
        output = proc.stdout + proc.stderr
        return output, proc.returncode == 0
    except subprocess.TimeoutExpired:
        return "TIMEOUT: training exceeded time limit", False
    except Exception as e:
        return f"SUBPROCESS ERROR: {e}", False

#=====================LLM RESPONSE========================
#______________ Initialize the APIs___________

def feature_prompt(history):
    current_features = Path(FEATURE).read_text(encoding="utf-8")
    feature_prompt_md = Path(FEATURE_PROGRAM).read_text(encoding="utf-8")

    feature_prompt = f"""{feature_prompt_md}
## Current data.py
{current_features}

## Recent Training Runs History
{history}
"""
    return feature_prompt

def make_prompt(history,last_model = None):
    
    current_train_py = Path(TRAIN).read_text(encoding="utf-8")
    program_md = Path(PROGRAM).read_text(encoding="utf-8")
    
    prompt = f"""{program_md}
## Current train.py
```python
{current_train_py}
```
## Recent Training Runs History (most recent last)
{history}

## Last Model Architecture and epochs trained
{last_model if last_model else "No model available."}
"""
    return prompt

def genai_call(prompt):
    client = genai.Client(api_key=API_KEY_GEMINI)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents = prompt
    )

    return response.text

def groq_call(api_key, prompt):
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}]
            )
    raw = response.choices[0].message.content
    return raw

#==================Write in File===============
def extract_code(response):
    code_pattern = re.compile(r"```python(.*?)```", re.DOTALL)
    match = code_pattern.search(response)
    return match.group(1).strip()

def rewrite_file(path, content):
    with open(path, "w",encoding="utf-8") as file:
        file.write(content)

#============PIPELINE========================
def change_features():
    conn = sqlite3.connect("results/metrics.db")
    history = get_history(conn, n=5)
    feature_prompt_text = feature_prompt(history)
    response_groq = groq_call(API_KEY_GROQ_2, feature_prompt_text)
    extracted_features_code = extract_code(response_groq)
    print("=== Groq Response for Features ===")
    print(response_groq)
    rewrite_file(FEATURE, extracted_features_code)
    make_data(pd.read_csv('raw_data.csv'))


def main():
    output,succeeded = run_training("reliance_data.csv")
    if succeeded:
        parsed = parse_training_logs(output)
        # print(parsed)
        conn = save_to_sqlite(parsed)
        history = get_history(conn, n=5)
        prompt = make_prompt(history,{ "model_layers": parsed.get("model_layers"), "epochs": parsed.get("epochs")})
        print("=== PROMPT SENT TO LLM ===")
        print(prompt)
        # response_genai = genai_call(prompt)
        response_groq = groq_call(API_KEY_GROQ, prompt)
        # print("=== Gemini Response ===")
        # print(response_genai)
        print("=== Groq Response ===")
        print(response_groq)
        temp_code = extract_code(response_groq)
        rewrite_file(NEW, temp_code)
    else:
        print(f"Training failed: {output}")


for i in range(10): 
    main()
    if(i%3==1):
        change_features()