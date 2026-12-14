"""Step 2: collect Reddit posts and comments around candidate events (Arctic Shift).

Reads:
  data/gdelt/candidates.csv        ALL candidate events (Yes and No); the Yes/No
                                   labels are joined in later, at the analysis stage
  data/gdelt/daily_<Company>.csv   to exclude spike days from the baseline

For each company:
  1. Labels days per event: 'event' (onset -1..+7) and 'baseline' (spike-free
     days in onset -60..-15 that are not in any event window). A day can belong
     to more than one event (overlapping windows), so there is one row per
     (event, day).
  2. Downloads all posts from the configured subreddits, ONE DAY AT A TIME, and
     saves each day's raw JSON before any processing.
     - general subs (e.g. r/technology): keeps posts whose title/text match the
       company pattern
     - company subs (e.g. r/apple): keeps all posts
  3. Downloads comments (raw JSON saved):
     - general subs: per kept post, up to COMMENT_HORIZON_DAYS after posting
     - company subs: all of the sub's comments, one day at a time
  4. Drops deleted/removed content and pseudonymises usernames.

Resuming: every raw file is written as soon as its download finishes. On a
re-run, files that already exist are read from disk instead of downloaded, so
after a crash just run the same command again. Raw files are shared between
companies (r/technology is downloaded once).

Outputs (in data/reddit/):
  raw/<sub>/posts/YYYY-MM-DD.json       all posts of that sub on that UTC day
  raw/<sub>/comments/YYYY-MM-DD.json    all comments of that sub on that day (company subs)
  raw/<sub>/post_comments/<post id>.json  comments of one post (general subs)
  days_<Company>.csv       event_id, event_onset, day, rel_day, label
  posts_<Company>.csv      includes subreddit_subscribers at the time of posting
  comments_<Company>.csv

Engagement fields (score, num_comments, upvote_ratio) are only final if Arctic
Shift re-fetched the item ~36 h after posting: retrieved_2nd_on is then filled.
Before that they are 0 or 1. was_deleted_later = True if the item was deleted
after the first archive.

Run:  python Scripts/02_reddit_collect.py          (all companies)
      python Scripts/02_reddit_collect.py Apple    (one company, e.g. a pilot)
Needs: pip install requests pandas
"""

import hashlib
import json
import os
import re
import sys
import time

import pandas as pd
import requests

import config as C

API = "https://arctic-shift.photon-reddit.com/api"
PAUSE_SECONDS = 1.0      # pause between requests, to be considerate to the free service
BACKOFF_SECONDS = 15     # wait after a throttled request (longer on each new attempt)
MAX_RETRIES = 10         # attempts per page before giving up
PAGE_SIZE = 100          # maximum allowed by the API
COMMENT_HORIZON_DAYS = 30  # general subs: comments up to this many days after the post
RAW_DIR = os.path.join(C.REDDIT_DIR, "raw")

POST_FIELDS = ["id", "subreddit", "author", "created_utc", "title", "selftext",
               "score", "upvote_ratio", "num_comments", "subreddit_subscribers",
               "permalink", "retrieved_on"]
COMMENT_FIELDS = ["id", "link_id", "parent_id", "subreddit", "author",
                  "created_utc", "body", "score", "retrieved_on"]
META_FIELDS = ["retrieved_2nd_on", "was_deleted_later"]  # read from the _meta field
DELETED = {"[deleted]", "[removed]"}


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
def api_get(endpoint, params, retries=MAX_RETRIES):
    """GET one page from the API, retrying when the server is busy.

    When busy, the API answers 422 ("Timeout. Maybe slow down a bit") or 429.
    Other errors (e.g. 500) are retried with a wait that grows each attempt.
    """
    for attempt in range(1, retries + 1):
        time.sleep(PAUSE_SECONDS)
        backoff = BACKOFF_SECONDS * attempt
        try:
            r = requests.get(f"{API}/{endpoint}", params=params, timeout=120)
        except requests.RequestException as e:
            print(f"      network error ({e}); attempt {attempt}/{retries}")
            time.sleep(backoff)
            continue
        if r.status_code in (422, 429):
            # X-RateLimit-Reset = seconds until the limit resets (when provided)
            wait = int(float(r.headers.get("X-RateLimit-Reset", backoff)))
            print(f"      HTTP {r.status_code}: {r.text[:100]!r}; waiting {wait} s "
                  f"(attempt {attempt}/{retries})")
            time.sleep(wait)
            continue
        if r.status_code != 200:
            print(f"      HTTP {r.status_code}: {r.text[:200]!r}; attempt {attempt}/{retries}")
            time.sleep(backoff)
            continue
        js = r.json()
        if js.get("error"):
            print(f"      API error: {js['error']}; attempt {attempt}/{retries}")
            time.sleep(backoff)
            continue
        return js.get("data", [])
    raise RuntimeError(f"Giving up on {endpoint} {params}")


def fetch_all(endpoint, params, after, before):
    """Download every result between after and before (Unix seconds).

    Results come oldest first; after each page, 'after' moves to the last
    item's time. Items seen twice (same second) are removed by id.
    """
    out, seen = [], set()
    cursor = after
    while True:
        batch = api_get(endpoint, {**params, "after": cursor, "before": before,
                                   "sort": "asc", "limit": PAGE_SIZE})
        if not batch:
            break
        new = [d for d in batch if d["id"] not in seen]
        for d in new:
            seen.add(d["id"])
            out.append(d)
        if len(batch) < PAGE_SIZE:
            break
        last = max(int(d["created_utc"]) for d in batch)
        # if a full page brought nothing new, step past this second to avoid looping
        cursor = last if new else last + 1
    return out


def cached(path, download):
    """Return the records saved at path; if the file is missing, download and save them.

    Records are saved exactly as received, before any filtering or cleaning.
    The file is written to a temporary name first and then renamed, so a crash
    never leaves a half-written file that would be mistaken for a finished one.
    """
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    records = download()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(records, fh, ensure_ascii=False)
    os.replace(tmp, path)
    return records


def day_bounds(day):
    """A UTC day -> (start, end) in Unix seconds."""
    start = int(pd.Timestamp(day, tz="UTC").timestamp())
    return start, start + 86400


def posts_of_day(sub, day):
    """All posts in a subreddit on one UTC day."""
    a, b = day_bounds(day)
    path = os.path.join(RAW_DIR, sub, "posts", f"{day:%Y-%m-%d}.json")
    return cached(path, lambda: fetch_all("posts/search", {"subreddit": sub}, a, b))


def comments_of_day(sub, day):
    """All comments in a subreddit on one UTC day (used for company subs)."""
    a, b = day_bounds(day)
    path = os.path.join(RAW_DIR, sub, "comments", f"{day:%Y-%m-%d}.json")
    return cached(path, lambda: fetch_all("comments/search", {"subreddit": sub}, a, b))


def comments_of_post(sub, post):
    """Comments on one post, up to COMMENT_HORIZON_DAYS after it (general subs)."""
    a = int(post["created_utc"]) - 1
    b = a + COMMENT_HORIZON_DAYS * 86400
    path = os.path.join(RAW_DIR, sub, "post_comments", f"{post['id']}.json")
    return cached(path, lambda: fetch_all("comments/search", {"link_id": post["id"]}, a, b))


# ---------------------------------------------------------------------------
# Day labelling
# ---------------------------------------------------------------------------
def label_days(company, events):
    """Label days as 'event' or 'baseline' for each candidate event.

    events: list of (event_id, onset). Returns one row per (event, day), so a
    day shared by two events' windows appears once for each event.
    """
    daily = pd.read_csv(os.path.join(C.GDELT_DIR, f"daily_{company}.csv"),
                        parse_dates=["day"])
    daily["day"] = daily["day"].dt.tz_localize(None).dt.normalize()
    spike_days = set(daily.loc[daily["spike"] == True, "day"])  # noqa: E712

    rows = []           # (event_id, onset, day, rel_day, label)
    event_days = set()  # days inside ANY event window of this company
    for eid, onset in events:
        for k in range(C.EVENT_WINDOW[0], C.EVENT_WINDOW[1] + 1):
            d = onset + pd.Timedelta(days=k)
            event_days.add(d)
            rows.append((eid, onset, d, k, "event"))
    # baseline: pre-event days that are neither news spikes nor in any event
    # window, so an event day is never used as baseline
    for eid, onset in events:
        for k in range(C.BASELINE_WINDOW[0], C.BASELINE_WINDOW[1] + 1):
            d = onset + pd.Timedelta(days=k)
            if d not in event_days and d not in spike_days:
                rows.append((eid, onset, d, k, "baseline"))

    df = pd.DataFrame(rows, columns=["event_id", "event_onset", "day", "rel_day", "label"])
    return df.sort_values(["event_id", "day"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def pseudonym(name):
    """Replace a username with a short salted hash (same user -> same code)."""
    if not isinstance(name, str) or name in DELETED:
        return None
    return hashlib.sha256((C.PSEUDONYM_SALT + name).encode()).hexdigest()[:16]


def clean(records, fields, text_cols):
    """Keep the needed fields, drop deleted/removed content, pseudonymise authors.

    Only items whose TEXT is [deleted]/[removed] are dropped. Items from deleted
    accounts with intact text are kept; their author code is empty (None).
    """
    rows = []
    for r in records:
        row = {f: r.get(f) for f in fields}
        meta = r.get("_meta") or {}
        for m in META_FIELDS:
            row[m] = meta.get(m)
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.drop_duplicates("id")
    drop = pd.Series(False, index=df.index)
    for col in text_cols:
        drop |= df[col].isin(DELETED)
    df = df[~drop].copy()
    df["author"] = df["author"].map(pseudonym)
    df["created_utc"] = pd.to_numeric(df["created_utc"])
    df["day"] = pd.to_datetime(df["created_utc"], unit="s").dt.normalize()
    return df


def bare_id(x):
    """'t3_abc123' -> 'abc123' (post ids appear with and without the prefix)."""
    return str(x).split("_", 1)[-1]


# ---------------------------------------------------------------------------
def collect_company(company, events):
    cfg = C.COMPANIES[company]
    pattern = re.compile(cfg["reddit_pattern"], re.IGNORECASE)
    os.makedirs(C.REDDIT_DIR, exist_ok=True)

    days = label_days(company, events)
    days.to_csv(os.path.join(C.REDDIT_DIR, f"days_{company}.csv"), index=False)
    unique_days = sorted(set(days["day"]))  # a day can serve several events
    print(f"  {len(events)} events, {len(unique_days)} unique labelled days")

    posts, comments = [], []
    for sub in cfg["general_subs"] + cfg["company_subs"]:
        is_general = sub in cfg["general_subs"]
        for i, day in enumerate(unique_days, 1):
            day_posts = posts_of_day(sub, day)
            if is_general:
                day_posts = [p for p in day_posts
                             if pattern.search(f"{p.get('title') or ''} {p.get('selftext') or ''}")]
                # few matching posts: fetch comments post by post
                day_comments = []
                for p in day_posts:
                    day_comments.extend(comments_of_post(sub, p))
            else:
                # company sub keeps all posts: bulk pull of the sub's comments
                day_comments = comments_of_day(sub, day)
            posts.extend(day_posts)
            comments.extend(day_comments)
            print(f"    r/{sub} {day:%Y-%m-%d} ({i}/{len(unique_days)}): "
                  f"{len(day_posts)} posts, {len(day_comments)} comments")

    posts_df = clean(posts, POST_FIELDS, ["selftext"])
    comments_df = clean(comments, COMMENT_FIELDS, ["body"])

    # keep only comments that belong to kept posts
    if not comments_df.empty and not posts_df.empty:
        kept_ids = set(posts_df["id"])
        comments_df = comments_df[comments_df["link_id"].map(bare_id).isin(kept_ids)]

    # keep only content posted on labelled days
    labelled = set(days["day"])
    if not posts_df.empty:
        posts_df = posts_df[posts_df["day"].isin(labelled)]
    if not comments_df.empty:
        comments_df = comments_df[comments_df["day"].isin(labelled)]

    posts_df.to_csv(os.path.join(C.REDDIT_DIR, f"posts_{company}.csv"), index=False)
    comments_df.to_csv(os.path.join(C.REDDIT_DIR, f"comments_{company}.csv"), index=False)
    print(f"  saved {len(posts_df)} posts, {len(comments_df)} comments")


def main():
    if not C.PSEUDONYM_SALT:
        print("Create salt.txt in the Thesis folder (any long random text) before running.")
        return
    os.makedirs(C.REDDIT_DIR, exist_ok=True)
    cand = pd.read_csv(os.path.join(C.GDELT_DIR, "candidates.csv"), parse_dates=["onset"])
    # All candidates are collected (Yes and No); labels are joined at analysis.
    if cand.empty:
        print("candidates.csv has no rows.")
        return

    only = sys.argv[1:]
    for company, group in cand.groupby("company"):
        if only and company not in only:
            continue
        print(f"\n== {company} ==")
        events = sorted(zip(group["event_id"], group["onset"].dt.normalize()),
                        key=lambda e: e[1])
        collect_company(company, events)
    print("\nDone.")


if __name__ == "__main__":
    main()
