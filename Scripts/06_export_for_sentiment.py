"""Step 6: export all cleaned texts into one file for the sentiment model (Kaggle).

Reads data/reddit/clean/posts_<Company>.csv and comments_<Company>.csv and writes
  data/reddit/sentiment/texts.csv.gz   columns: kind (post/comment), id, text
Each text appears once, even if it belongs to two companies (an r/technology
post mentioning two companies); scores are joined back by kind + id later.
Posts use title + text; comments use the body.

Upload texts.csv.gz to Kaggle as a private dataset and run
Scripts/kaggle_sentiment.py there (see the instructions at the top of that file).

Run:  python Scripts/06_export_for_sentiment.py
"""

import os

import pandas as pd

import config as C

CLEAN_DIR = os.path.join(C.REDDIT_DIR, "clean")
OUT = os.path.join(C.REDDIT_DIR, "sentiment", "texts.csv.gz")


def main():
    parts = []
    for company in C.COMPANIES:
        p = pd.read_csv(os.path.join(CLEAN_DIR, f"posts_{company}.csv"),
                        usecols=["id", "title", "selftext"], dtype={"id": str}, low_memory=False)
        p["text"] = (p["title"].fillna("") + "\n\n" + p["selftext"].fillna("")).str.strip()
        parts.append(p.assign(kind="post")[["kind", "id", "text"]])
        for chunk in pd.read_csv(os.path.join(CLEAN_DIR, f"comments_{company}.csv"),
                                 usecols=["id", "body"], dtype={"id": str}, chunksize=500_000, low_memory=False):
            chunk["text"] = chunk["body"].fillna("").astype(str)
            parts.append(chunk.assign(kind="comment")[["kind", "id", "text"]])
        print(f"  {company} read")
    df = pd.concat(parts, ignore_index=True).drop_duplicates(["kind", "id"])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False, compression="gzip")
    print(f"Saved {len(df)} unique texts "
          f"({(df['kind'] == 'post').sum()} posts, {(df['kind'] == 'comment').sum()} comments) to {OUT}")
    print(f"File size: {os.path.getsize(OUT) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
