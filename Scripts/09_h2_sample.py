"""Step 9: draw the H2 annotation sample (200 posts, two annotators).

Sample: 200 cleaned posts, stratified by company x thirds of the post-level
risk score (from 08_risk_score.py; thirds computed within each company), split
as evenly as possible (9-10 per company and third), drawn at random with a
fixed seed and put in one random order. Annotators label in that order; if
time runs short, labelling stops after the first N items (decided by time,
before any H2 result is computed).

Annotators see: company, subreddit, subreddit size, the number of collected
comments and the text. The post's score field is not shown (affected by the
archive-timing gap). Dates, scores and strata are NOT shown (kept in the key).

Outputs (data/reddit/labelling/), never overwritten:
  h2_annotator1.xlsx, h2_annotator2.xlsx   identical, with label dropdowns
  h2_sample_key.csv                        item, id, company, stratum (score third), day, post_score

Run:  python Scripts/09_h2_sample.py      (after 08_risk_score.py)
Needs: pip install pandas openpyxl
"""

import os

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

import config as C

SEED = 20261123
N_TOTAL = 200
MAX_CHARS = 3000
CLEAN_DIR = os.path.join(C.REDDIT_DIR, "clean")
OUT_DIR = os.path.join(C.REDDIT_DIR, "labelling")
FILES = [os.path.join(OUT_DIR, f"h2_annotator{i}.xlsx") for i in (1, 2)]
KEY = os.path.join(OUT_DIR, "h2_sample_key.csv")

GUIDE = [
    ("Task", "Rate the reputational risk each post signals for the company in its row: low, medium or high. "
             "Work alone; do not discuss posts; do not look at any model output or scores."),
    ("Judge", "1) Is it negative about the company itself? 2) How serious (minor annoyance vs harm to many: "
              "safety, law, privacy, ethics)? 3) How visible (comments relative to subreddit size)?"),
    ("Low", "Neutral or positive about the company: questions, tech support, product info, deals, news with no "
            "negative angle; or negative about something else (another company, the user's own mistake)."),
    ("Medium", "Negative about the company but minor or individual: complaints about a feature, price, bug, "
               "design or customer service."),
    ("High", "Serious negative issue affecting many people or the company's conduct: lawsuits, fines, regulators, "
             "recalls/safety, data breaches/privacy, executive misconduct, layoffs, major outages, boycott calls."),
    ("Headlines", "Judge the event reported, not the neutral tone: a neutral headline about a recall or fine is high."),
    ("Visibility", "A negative post with unusually high engagement for its subreddit may go up one level "
                   "(medium to high). Never raise a neutral or positive post."),
    ("Other", "Sarcasm: intended meaning. Mixed posts: the most serious negative point about the company."),
    ("Unsure", "Always pick a level; set unsure to Y and say why in notes."),
    ("Full guide", "See the H2 Annotation Guide document for examples."),
]


def strata_sizes(keys, n, rng):
    """Split n across strata as evenly as possible; leftover items go to random strata."""
    base = n // len(keys)
    sizes = {k: base for k in keys}
    for k in rng.choice(len(keys), n - base * len(keys), replace=False):
        sizes[keys[k]] += 1
    return sizes


def main():
    if any(os.path.exists(f) for f in FILES + [KEY]):
        print("H2 sample files already exist; not overwritten (they may hold labels).")
        return
    rng = np.random.default_rng(SEED)
    scores = pd.read_csv(os.path.join(C.REDDIT_DIR, "scores", "post_scores.csv"),
                         dtype={"id": str}, usecols=["company", "id", "post_score",
                                                     "comments_collected"])
    pool = []
    for company in C.COMPANIES:
        p = pd.read_csv(os.path.join(CLEAN_DIR, f"posts_{company}.csv"), dtype={"id": str},
                        usecols=["id", "day", "subreddit", "subreddit_subscribers",
                                 "title", "selftext"], low_memory=False)
        p = p.merge(scores[scores["company"] == company], on="id", how="inner")
        p = p.dropna(subset=["post_score"])
        p["stratum"] = pd.qcut(p["post_score"].rank(method="first"), 3,
                               labels=["low", "middle", "high"]).astype(str)
        pool.append(p)
    pool = pd.concat(pool, ignore_index=True)

    keys = [(c, s) for c in C.COMPANIES for s in ("low", "middle", "high")]
    sizes = strata_sizes(keys, N_TOTAL, rng)
    parts = []
    for (c, s), n in sizes.items():
        g = pool[(pool["company"] == c) & (pool["stratum"] == s)]
        parts.append(g.sample(n=min(n, len(g)), random_state=int(rng.integers(1e9))))
    sample = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample.insert(0, "item", range(1, len(sample) + 1))

    text = (sample["title"].fillna("") + "\n\n" + sample["selftext"].fillna("")).str.strip()
    sample["text"] = text.where(text.str.len() <= MAX_CHARS, text.str[:MAX_CHARS] + " [...]")
    shown = sample[["item", "company", "subreddit", "subreddit_subscribers",
                    "comments_collected", "text"]].rename(columns={
        "subreddit_subscribers": "subreddit_size", "comments_collected": "comments"})

    os.makedirs(OUT_DIR, exist_ok=True)
    for path in FILES:
        wb = Workbook()
        ws = wb.active
        ws.title = "Label"
        ws.append(list(shown.columns) + ["label", "unsure", "notes"])
        for row in shown.itertuples(index=False):
            ws.append(list(row) + ["", "", ""])
        for c in ws[1]:
            c.font = Font(bold=True)
        ws.freeze_panes = "A2"
        for col, w in {"A": 6, "B": 11, "C": 13, "D": 13, "E": 10, "F": 90,
                       "G": 10, "H": 8, "I": 40}.items():
            ws.column_dimensions[col].width = w
        for r in ws.iter_rows(min_row=2):
            for c in r:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        last = len(shown) + 1
        dv = DataValidation(type="list", formula1='"low,medium,high"', allow_blank=True)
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
        g.column_dimensions["A"].width = 12
        g.column_dimensions["B"].width = 110
        for r in g.iter_rows(min_row=2):
            for c in r:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        wb.save(path)

    sample[["item", "id", "company", "stratum", "day", "post_score"]].to_csv(KEY, index=False)
    print(f"Saved {len(sample)} posts to {FILES[0]} and {FILES[1]}; key in {KEY}")
    print(sample.groupby(["company", "stratum"]).size().unstack().to_string())


if __name__ == "__main__":
    main()
