"""Sentiment scoring on Kaggle (GPU), runs unattended in the background.

Model: cardiffnlp/twitter-roberta-base-sentiment-latest (Loureiro et al. 2022),
three classes (negative, neutral, positive). Texts are cut at 512 tokens.
Preprocessing as in the model card: links replaced by "http"; user mentions are
already "u/[user]" after cleaning.

HOW TO RUN (one-off setup, then it runs by itself)
  1. kaggle.com -> Settings: verify your phone number (needed for GPU and internet).
  2. Datasets -> New Dataset -> upload data/reddit/sentiment/texts.csv.gz,
     title e.g. "thesis-reddit-texts", visibility PRIVATE.
  3. Code -> New Notebook. Right panel:
       - Add Input -> your dataset
       - Session options -> Accelerator: GPU T4 x2 (or P100); Internet: On
  4. Paste this whole file into the first cell.
  5. Top right: Save Version -> "Save & Run All (Commit)" -> Save.
     It now runs in the background; you can close the browser.
  6. When the version shows "Complete" (Code -> your notebook -> Versions),
     open it -> Output -> download sentiment_scores.csv.gz and run_log.txt.
     Put them in data/reddit/sentiment/.
Do NOT open the scores before the 154 hand labels are finished.

If a run is stopped by the time limit, the scores done so far are still saved
(run_log.txt says how many). Add that output as a second input and commit again:
texts already scored are skipped.
"""

import glob
import os
import re
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
MAX_TOKENS = 512
BATCH = 128
TIME_LIMIT_H = 11.0        # stop and save before Kaggle's 12-hour limit
SAVE_EVERY_MIN = 30        # minutes between saving progress
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
OUT = os.path.join(OUT_DIR, "sentiment_scores.csv.gz")
LOG = os.path.join(OUT_DIR, "run_log.txt")

start = time.time()


def log(msg):
    line = f"[{(time.time() - start) / 60:7.1f} min] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


def preprocess(text):
    return re.sub(r"https?://\S+", "http", " ".join(str(text).split()))


def main():
    # Kaggle may unpack the uploaded .gz, so accept texts.csv.gz or texts.csv
    found = (glob.glob("/kaggle/input/**/texts.csv.gz", recursive=True)
             + glob.glob("/kaggle/input/**/texts.csv", recursive=True)
             + glob.glob("texts.csv*"))
    if not found:
        log("texts.csv(.gz) not found. Files under /kaggle/input:")
        for f in glob.glob("/kaggle/input/**/*", recursive=True)[:50]:
            log("  " + f)
        raise FileNotFoundError("Attach the dataset with texts.csv.gz (Add Input) and run again.")
    src = found[0]
    df = pd.read_csv(src, dtype={"id": str}, keep_default_na=False)
    log(f"Loaded {len(df)} texts from {src}")

    # resume: skip texts already scored in an earlier run (added as an input)
    done = []
    for f in glob.glob("/kaggle/input/**/sentiment_scores*.csv.gz", recursive=True):
        done.append(pd.read_csv(f, dtype={"id": str}))
    if done:
        done = pd.concat(done).drop_duplicates(["kind", "id"])
        key = set(zip(done["kind"], done["id"]))
        df = df[[k not in key for k in zip(df["kind"], df["id"])]]
        log(f"Resuming: {len(done)} already scored, {len(df)} to go")
    else:
        done = None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(device).eval()
    if device == "cuda":
        model = model.half()
    labels = [model.config.id2label[i].lower() for i in range(3)]   # negative, neutral, positive
    log(f"Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}); labels {labels}")

    # sort by length so each batch has similar lengths (less padding, much faster)
    texts = [preprocess(t) for t in df["text"]]
    order = np.argsort([len(t) for t in texts])
    probs = np.full((len(texts), 3), np.nan, dtype=np.float32)

    def save(n_done):
        res = df[["kind", "id"]].copy()
        res[labels] = probs
        res = res.dropna(subset=labels)
        res["label"] = np.array(labels)[res[labels].to_numpy().argmax(axis=1)]
        if done is not None:
            res = pd.concat([done, res])
        res.to_csv(OUT, index=False, compression="gzip")
        log(f"Saved {len(res)} scores ({n_done}/{len(texts)} of this run)")

    n_batches = (len(texts) + BATCH - 1) // BATCH
    last_save = time.time()
    with torch.inference_mode():
        for b in range(n_batches):
            idx = order[b * BATCH:(b + 1) * BATCH]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True,
                      max_length=MAX_TOKENS, return_tensors="pt").to(device)
            out = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy()
            probs[idx] = out
            if (time.time() - last_save) / 60 > SAVE_EVERY_MIN or b + 1 == n_batches:
                n_done = min((b + 1) * BATCH, len(texts))
                log(f"batch {b + 1}/{n_batches}, {n_done / (time.time() - start):.0f} texts/s overall")
                save(n_done)
                last_save = time.time()
            if (time.time() - start) / 3600 > TIME_LIMIT_H:
                log("Time limit reached: saving and stopping. Commit again with this output as input.")
                save(min((b + 1) * BATCH, len(texts)))
                return
    log("Finished all texts.")


main()
