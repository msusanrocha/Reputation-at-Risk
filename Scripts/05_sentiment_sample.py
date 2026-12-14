"""Step 5: draw the hand-labelling sample for validating the sentiment model.

Draws a random sample of cleaned posts and comments, stratified by company
(POSTS_PER_COMPANY posts + COMMENTS_PER_COMPANY comments each), BEFORE any
model output exists, and writes it to an Excel file for hand labelling:

  data/reddit/labelling/sentiment_validation_sample.xlsx
    sheet "Label": one row per text, in random order, with a dropdown for the
                   label (negative / neutral / positive), an "unsure" flag
                   and a notes column
    sheet "Guide": the labelling rules

The labels are later compared with RoBERTa and VADER (macro-F1). The file is
never overwritten, so labels already typed in are safe; delete or rename it
to draw a new sample.

Run:  python Scripts/05_sentiment_sample.py      (after 04_clean.py)
Needs: pip install pandas openpyxl
"""

import os

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

import config as C

SEED = 42
POSTS_PER_COMPANY = 7
COMMENTS_PER_COMPANY = 15        # 7 companies x 22 = 154 texts
MAX_CHARS = 3000                 # longer texts are cut for display (the model reads ~512 tokens)
CLEAN_DIR = os.path.join(C.REDDIT_DIR, "clean")
OUT = os.path.join(C.REDDIT_DIR, "labelling", "sentiment_validation_sample.xlsx")

GUIDE = [
    ("Task", "Label the overall sentiment (tone) of each text as written: negative, neutral or positive."),
    ("Negative", "Criticism, complaint, anger, disappointment, worry, mockery; sarcasm whose meaning is negative."),
    ("Neutral", "Facts, news-style headlines, questions, instructions, or no clear tone; mixed texts with no dominant tone."),
    ("Positive", "Praise, satisfaction, excitement, gratitude, approval."),
    ("Whole text", "Judge the text as a whole. If it mixes tones, choose the dominant one; if none dominates, neutral."),
    ("Target", "Label the tone of the text, whatever it is about. Do not judge whether it is about the company: "
               "the model measures general tone, and that is what is being validated."),
    ("Sarcasm", "Label the intended meaning, not the literal words."),
    ("Unsure", "Always choose a label. Set 'unsure' to Y when the choice was hard, and say why in notes."),
    ("Blind", "Do not look at any model output before all texts are labelled."),
    ("Cut texts", f"Texts longer than {MAX_CHARS} characters are cut, marked [...]. Label what you see."),
]


def load(company, kind, n):
    df = pd.read_csv(os.path.join(CLEAN_DIR, f"{kind}_{company}.csv"), low_memory=False)
    s = df.sample(n=min(n, len(df)), random_state=SEED)
    if kind == "posts":
        text = s["title"].fillna("") + "\n\n" + s["selftext"].fillna("")
    else:
        text = s["body"].fillna("")
    text = text.str.strip()
    text = text.where(text.str.len() <= MAX_CHARS, text.str[:MAX_CHARS] + " [...]")
    return pd.DataFrame({"id": s["id"].values, "kind": kind[:-1], "company": company,
                         "subreddit": s["subreddit"].values, "text": text.values})


def main():
    if os.path.exists(OUT):
        print(f"{OUT} already exists; not overwritten (it may hold your labels).")
        return
    parts = []
    for company in C.COMPANIES:
        parts.append(load(company, "posts", POSTS_PER_COMPANY))
        parts.append(load(company, "comments", COMMENTS_PER_COMPANY))
    sample = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample.insert(0, "item", range(1, len(sample) + 1))

    wb = Workbook()
    ws = wb.active
    ws.title = "Label"
    headers = list(sample.columns) + ["label", "unsure", "notes"]
    ws.append(headers)
    for row in sample.itertuples(index=False):
        ws.append(list(row) + ["", "", ""])
    for c in ws[1]:
        c.font = Font(bold=True)
    ws.freeze_panes = "A2"
    widths = {"A": 6, "B": 11, "C": 9, "D": 11, "E": 13, "F": 90, "G": 12, "H": 8, "I": 40}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    for r in ws.iter_rows(min_row=2):
        for c in r:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    last = len(sample) + 1
    dv = DataValidation(type="list", formula1='"negative,neutral,positive"', allow_blank=True)
    dv2 = DataValidation(type="list", formula1='"Y"', allow_blank=True)
    ws.add_data_validation(dv)
    ws.add_data_validation(dv2)
    dv.add(f"G2:G{last}")
    dv2.add(f"H2:H{last}")

    g = wb.create_sheet("Guide")
    g.append(["Rule", "What to do"])
    for rule in GUIDE:
        g.append(list(rule))
    for c in g[1]:
        c.font = Font(bold=True)
    g.column_dimensions["A"].width = 14
    g.column_dimensions["B"].width = 110
    for r in g.iter_rows(min_row=2):
        for c in r:
            c.alignment = Alignment(wrap_text=True, vertical="top")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    wb.save(OUT)
    print(f"Saved {len(sample)} texts to {OUT}")
    print(sample.groupby(["company", "kind"]).size().unstack().to_string())


if __name__ == "__main__":
    main()
