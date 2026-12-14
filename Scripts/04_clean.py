"""Step 4: finish cleaning the Reddit data (after 02_reddit_collect.py).

Already done during collection (02_reddit_collect.py): duplicates removed,
[deleted]/[removed] text dropped, usernames replaced by salted codes.

This script adds:
  1. Bot accounts removed. Bots are AutoModerator, a short list of known bots,
     and any account whose name ends in "bot". Because the CSVs only hold
     salted codes, the names are collected from the raw files and coded with
     the same salt. The list is saved to data/reddit/bot_accounts.csv for review:
     delete any row that is not really a bot and run the script again (an
     existing list is reused, not rebuilt).
  2. Non-English texts removed, using fastText's language model (the "lite"
     model bundled with fast-langdetect, runs offline). A text is dropped when
     it is identified as another language with confidence above LANG_MIN_SCORE.
     Very short texts (fewer than MIN_WORDS words) are kept, because their
     language cannot be identified reliably. Posts use title + text.
  3. u/username mentions in text replaced by "u/[user]".

Comments under a removed post are kept (e.g. human comments in AutoModerator's
weekly threads); they are human text and keep their own engagement.

Outputs (originals are not changed):
  data/reddit/clean/posts_<Company>.csv, comments_<Company>.csv
  data/reddit/clean/cleaning_log.csv     rows in / removed per step / rows out

Run:  python Scripts/04_clean.py
Needs: pip install pandas fast-langdetect
"""

import glob
import hashlib
import os
import re
from collections import Counter

import pandas as pd
from fast_langdetect import detect

import config as C

COMPANIES = list(C.COMPANIES)
RAW_DIR = os.path.join(C.REDDIT_DIR, "raw")
OUT_DIR = os.path.join(C.REDDIT_DIR, "clean")
BOT_FILE = os.path.join(C.REDDIT_DIR, "bot_accounts.csv")

KNOWN_BOTS = {"AutoModerator", "RemindMeBot", "sneakpeekbot", "WikiSummarizerBot",
              "RepostSleuthBot", "SaveVideo", "savevideobot", "AmputatorBot",
              "B0tRank", "GoodBot_BadBot", "LinkifyBot", "FatFingerHelperBot",
              "image_linker_bot", "auddbot", "haikusbot", "exclaim_bot",
              "same_post_bot", "VredditDownloader", "stabbot", "nice-scores"}
BOT_PATTERN = re.compile(r"bot$", re.IGNORECASE)

LANG_MIN_SCORE = 0.5   # drop if non-English with confidence above this
MIN_WORDS = 3          # texts shorter than this are kept without a language check
CHUNK = 500_000        # comments are processed in chunks of this many rows

RE_AUTHOR = re.compile(r'"author":\s*"([^"]+)"')
RE_MENTION = re.compile(r"(?<![A-Za-z0-9_])/?u/[A-Za-z0-9_-]{3,20}")


def code(name):
    """Same salted code as in 02_reddit_collect.py."""
    return hashlib.sha256((C.PSEUDONYM_SALT + name).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 1. Bot list
# ---------------------------------------------------------------------------
def build_bot_list():
    """Scan every raw file for author names that look like bots."""
    print("Building bot list from raw files (one-off; takes a few minutes)...")
    counts = Counter()
    files = glob.glob(os.path.join(RAW_DIR, "*", "*", "*.json"))
    for i, f in enumerate(files, 1):
        with open(f, encoding="utf-8") as fh:
            for name in RE_AUTHOR.findall(fh.read()):
                if name in KNOWN_BOTS or BOT_PATTERN.search(name):
                    counts[name] += 1
        if i % 2000 == 0:
            print(f"  {i}/{len(files)} files")
    bots = pd.DataFrame(sorted(counts.items(), key=lambda kv: -kv[1]),
                        columns=["name", "n_items"])
    bots["rule"] = ["known" if n in KNOWN_BOTS else "ends in bot" for n in bots["name"]]
    bots.to_csv(BOT_FILE, index=False)
    print(f"  {len(bots)} bot accounts saved to {BOT_FILE}. Top 15:")
    print(bots.head(15).to_string(index=False))
    return bots


# ---------------------------------------------------------------------------
# 2-3. Language check and mention masking
# ---------------------------------------------------------------------------
def non_english(texts):
    """True where a text is identified as non-English with confidence > LANG_MIN_SCORE."""
    out = []
    for t in texts:
        t = " ".join(str(t).split())       # one line, single spaces
        if len(t.split()) < MIN_WORDS:
            out.append(False)
            continue
        res = detect(t, model="lite")[0]
        out.append(res["lang"] != "en" and res["score"] > LANG_MIN_SCORE)
    return pd.Series(out, index=texts.index)


def mask(s):
    return s.astype("string").str.replace(RE_MENTION, "u/[user]", regex=True)


def clean_frame(df, kind, bot_codes):
    """Apply steps 1-3 to one chunk; return cleaned rows and counts removed."""
    is_bot = df["author"].isin(bot_codes)
    df = df[~is_bot]
    if kind == "posts":
        text = df["title"].fillna("") + " " + df["selftext"].fillna("")
    else:
        text = df["body"].fillna("")
    foreign = non_english(text)
    df = df[~foreign].copy()
    for col in (["title", "selftext"] if kind == "posts" else ["body"]):
        df[col] = mask(df[col])
    return df, int(is_bot.sum()), int(foreign.sum())


# ---------------------------------------------------------------------------
def main():
    if not C.PSEUDONYM_SALT:
        print("salt.txt not found.")
        return
    bots = pd.read_csv(BOT_FILE) if os.path.exists(BOT_FILE) else build_bot_list()
    bot_codes = {code(n) for n in bots["name"]}
    print(f"Using {len(bot_codes)} bot accounts from {BOT_FILE}")
    os.makedirs(OUT_DIR, exist_ok=True)

    log = []
    for company in COMPANIES:
        for kind in ("posts", "comments"):
            src = os.path.join(C.REDDIT_DIR, f"{kind}_{company}.csv")
            dst = os.path.join(OUT_DIR, f"{kind}_{company}.csv")
            if not os.path.exists(src):
                print(f"  missing {src}, skipped")
                continue
            n_in = n_bot = n_lang = n_out = 0
            first = True
            for chunk in pd.read_csv(src, chunksize=CHUNK, low_memory=False):
                cleaned, b, l = clean_frame(chunk, kind, bot_codes)
                cleaned.to_csv(dst, mode="w" if first else "a", header=first, index=False)
                first = False
                n_in += len(chunk); n_bot += b; n_lang += l; n_out += len(cleaned)
            log.append(dict(company=company, kind=kind, rows_in=n_in, bots=n_bot,
                            non_english=n_lang, rows_out=n_out))
            print(f"  {company} {kind}: {n_in} in, {n_bot} bots, {n_lang} non-English, {n_out} out")

    pd.DataFrame(log).to_csv(os.path.join(OUT_DIR, "cleaning_log.csv"), index=False)
    print(f"\nDone. Cleaned files and cleaning_log.csv are in {OUT_DIR}")


if __name__ == "__main__":
    main()
