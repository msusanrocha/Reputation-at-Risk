"""Step 8: compute the 0-100 reputational risk score per event (DRAFT).

All settings come from config.py and were fixed on Nov 23 2026, before any
event-window results were seen. This script does NOT read the Yes/No coding
labels: they are joined in later, in the analysis script, so the scores are
fixed before any outcome is looked at.

Method (see the Risk score section of the methodology):
  1. Text level   : sentiment = P(positive) - P(negative) from RoBERTa (-1..+1).
  2. Day level    : per company and day
                      sentiment  = mean sentiment of all posts and comments
                      eng_posts  = log(1 + sum over posts    of 1 / subscribers in millions)
                      eng_comms  = log(1 + sum over comments of 1 / subscribers in millions)
                    Subscribers = subreddit_subscribers recorded on each post at
                    archive time; a comment takes its parent post's value.
  3. Baseline     : per event, mean and SD of each daily component over the
                    spike-free baseline days (-60..-15), without the blackout
                    days in BASELINE_EXCLUDE_DAYS. SDs below the SD floor
                    (5th percentile of baseline SDs across events, per
                    component, baseline days only) are raised to the floor.
  4. Event window : daily z-score vs baseline for days -1..+7. Sentiment z is
                    sign-flipped (more negative = higher risk). Engagement z =
                    mean of the post z and the comment z. Window z = mean of
                    the daily z-scores.
  5. 0-100        : score = 100 * Phi(z), Phi = standard normal CDF.
                    composite       = 100*Phi(W_SENTIMENT*z_sent + W_ENGAGEMENT*z_eng)
                    sentiment-only  = 100*Phi(z_sent)            (for H3)
                    plus one composite per pair in SENSITIVITY_WEIGHTS.
                    Sensitivity (post score): engagement z also averages a
                    post-score z (eng_score = log(1 + sum of max(score,0) /
                    subscribers in millions)); only for events whose share of
                    fast-archived, never re-archived posts differs by at most
                    ARCHIVE_GAP_MAX_DIFF between baseline and window.
  6. Post level   : (for H2) per post, sentiment = its own P(positive) - P(negative),
                    engagement = log(1 + comments collected on the post /
                    subscribers in millions). Collected comments are counted
                    because the post's score and num_comments fields are affected
                    by the archive-timing gap. Both are z-scored within the
                    company across all its posts; sentiment z is sign-flipped;
                    post score = 100*Phi(W_SENTIMENT*z_sent + W_ENGAGEMENT*z_eng).

Inputs:
  data/reddit/clean/posts_<Company>.csv, comments_<Company>.csv
  data/reddit/sentiment/sentiment_scores.csv.gz   (kind, id, negative, neutral, positive)
  data/reddit/days_<Company>.csv                  (event_id, event_onset, day, rel_day, label)
Outputs:
  data/reddit/scores/daily_components.csv  one row per event x day (baseline and window)
  data/reddit/scores/event_scores.csv      one row per event (86 rows)
  data/reddit/scores/post_scores.csv       one row per post and company (for H2)
  data/reddit/scores/score_log.txt         checks: rows, missing values, SD floors

Run:  python Scripts/08_risk_score.py
Needs: pip install pandas
"""

import os

import numpy as np
import pandas as pd
from math import erf, sqrt

import config as C

COMPANIES = list(C.COMPANIES)
OUT_DIR = C.REDDIT_DIR / "scores"
os.makedirs(OUT_DIR, exist_ok=True)
COMPONENTS = ["sentiment", "eng_posts", "eng_comms", "eng_score"]
log_lines = []


def phi(z):
    """Standard normal CDF, Phi(z) = 0.5 * (1 + erf(z / sqrt(2)))."""
    return np.array([0.5 * (1 + erf(v / sqrt(2))) for v in z])


def log(msg):
    print(msg)
    log_lines.append(msg)


# ---------------------------------------------------------------------------
# 1. Sentiment per text (loaded once, only the columns needed)
# ---------------------------------------------------------------------------
sent = pd.read_csv(C.REDDIT_DIR / "sentiment" / "sentiment_scores.csv.gz",
                   usecols=["kind", "id", "negative", "positive"],
                   dtype={"kind": "category", "id": str,
                          "negative": "float32", "positive": "float32"})
sent["sentiment"] = sent["positive"] - sent["negative"]
sent = sent[["kind", "id", "sentiment"]]
log(f"Sentiment scores loaded: {len(sent):,} texts")

# ---------------------------------------------------------------------------
# 2. Daily components per company
# ---------------------------------------------------------------------------
daily_parts = []
post_parts = []
for company in COMPANIES:
    posts = pd.read_csv(C.REDDIT_DIR / "clean" / f"posts_{company}.csv",
                        usecols=["id", "subreddit", "subreddit_subscribers", "day", "score",
                                 "created_utc", "retrieved_on", "retrieved_2nd_on"],
                        dtype={"id": str})
    # archive-timing gap: archived within ARCHIVE_FAST_SECONDS and never re-archived
    posts["fast"] = (((posts["retrieved_on"] - posts["created_utc"]) < C.ARCHIVE_FAST_SECONDS)
                     & posts["retrieved_2nd_on"].isna()).astype(int)
    comms = pd.read_csv(C.REDDIT_DIR / "clean" / f"comments_{company}.csv",
                        usecols=["id", "link_id", "subreddit", "day"],
                        dtype={"id": str, "link_id": str})

    # Subscribers for comments: parent post's value; if the parent post is not
    # in the cleaned posts (e.g. removed in cleaning), use the median of that
    # subreddit's posts on the same day, then the subreddit's overall median.
    comms["parent"] = comms["link_id"].str.replace("t3_", "", regex=False)
    comms["subs"] = comms["parent"].map(posts.set_index("id")["subreddit_subscribers"])
    n_parent = comms["subs"].notna().sum()
    day_med = posts.groupby(["subreddit", "day"])["subreddit_subscribers"].median()
    day_med.index = day_med.index.map(lambda k: f"{k[0]}|{k[1]}")
    miss = comms["subs"].isna()
    if miss.any():   # assign only when something is missing (empty assignment fails in new pandas)
        comms.loc[miss, "subs"] = (comms.loc[miss, "subreddit"] + "|"
                                   + comms.loc[miss, "day"]).map(day_med).astype(float)
    miss = comms["subs"].isna()
    sub_med = posts.groupby("subreddit")["subreddit_subscribers"].median()
    if miss.any():
        comms.loc[miss, "subs"] = comms.loc[miss, "subreddit"].map(sub_med).astype(float)
    log(f"{company}: {len(posts):,} posts, {len(comms):,} comments; "
        f"comment subscribers from parent post {n_parent / len(comms):.1%}, "
        f"still missing {comms['subs'].isna().sum()}")

    # Sentiment joined on kind + id
    posts = posts.merge(sent[sent["kind"] == "post"][["id", "sentiment"]], on="id", how="left")
    comms = comms.merge(sent[sent["kind"] == "comment"][["id", "sentiment"]], on="id", how="left")
    log(f"{company}: texts without sentiment: posts {posts['sentiment'].isna().sum()}, "
        f"comments {comms['sentiment'].isna().sum()}")

    # Each item weighted by 1 / subscribers in millions
    posts["w"] = 1e6 / posts["subreddit_subscribers"]
    posts["w_score"] = posts["score"].clip(lower=0) * posts["w"]
    comms["w"] = 1e6 / comms["subs"]

    # Post-level score (for H2): z-scored within the company across all its posts
    p = posts[["id", "day", "subreddit", "subreddit_subscribers", "sentiment"]].copy()
    p["comments_collected"] = p["id"].map(comms.groupby("parent").size()).fillna(0).astype(int)
    p["eng"] = np.log1p(p["comments_collected"] * 1e6 / p["subreddit_subscribers"])
    p["z_sent_post"] = -(p["sentiment"] - p["sentiment"].mean()) / p["sentiment"].std()
    p["z_eng_post"] = (p["eng"] - p["eng"].mean()) / p["eng"].std()
    p["post_score"] = 100 * phi((C.W_SENTIMENT * p["z_sent_post"]
                                 + C.W_ENGAGEMENT * p["z_eng_post"]).fillna(0))
    p.loc[p["sentiment"].isna(), "post_score"] = np.nan
    p.insert(0, "company", company)
    post_parts.append(p.drop(columns="eng"))

    texts = pd.concat([posts[["day", "sentiment"]], comms[["day", "sentiment"]]])
    day = pd.DataFrame({
        "sentiment": texts.groupby("day")["sentiment"].mean(),
        "eng_posts": np.log1p(posts.groupby("day")["w"].sum()),
        "eng_comms": np.log1p(comms.groupby("day")["w"].sum()),
        "eng_score": np.log1p(posts.groupby("day")["w_score"].sum()),
        "n_fast": posts.groupby("day")["fast"].sum(),
        "n_posts": posts.groupby("day").size(),
        "n_comments": comms.groupby("day").size(),
    })

    # Attach the event calendar. Days with no posts or comments get 0 for the
    # engagement components; their sentiment stays missing (skipped in means).
    days = pd.read_csv(C.REDDIT_DIR / f"days_{company}.csv")
    d = days.merge(day, left_on="day", right_index=True, how="left")
    zero = ["eng_posts", "eng_comms", "eng_score", "n_posts", "n_comments", "n_fast"]
    d[zero] = d[zero].fillna(0)
    d.insert(0, "company", company)
    daily_parts.append(d)
    del posts, comms, texts

daily = pd.concat(daily_parts, ignore_index=True)
post_scores = pd.concat(post_parts, ignore_index=True)
post_scores.to_csv(OUT_DIR / "post_scores.csv", index=False)
log(f"Post scores: {len(post_scores):,} rows, missing {post_scores['post_score'].isna().sum()}")

# ---------------------------------------------------------------------------
# 3. Baseline mean and SD per event, with blackout days removed and SD floor
# ---------------------------------------------------------------------------
is_base = (daily["label"] == "baseline") & ~daily["day"].isin(C.BASELINE_EXCLUDE_DAYS)
log(f"Baseline days dropped as blackout: "
    f"{((daily['label'] == 'baseline') & daily['day'].isin(C.BASELINE_EXCLUDE_DAYS)).sum()}")
base = daily[is_base].groupby("event_id")[COMPONENTS].agg(["mean", "std"])

floors = {}
for comp in COMPONENTS:
    floors[comp] = base[(comp, "std")].quantile(C.SD_FLOOR_QUANTILE)
    n_raised = (base[(comp, "std")] < floors[comp]).sum()
    base[(comp, "std")] = base[(comp, "std")].clip(lower=floors[comp])
    log(f"SD floor {comp}: {floors[comp]:.4f} ({n_raised} events raised)")

# ---------------------------------------------------------------------------
# 4. Daily z-scores (all days, so baseline z can be plotted too)
# ---------------------------------------------------------------------------
for comp in COMPONENTS:
    mu = daily["event_id"].map(base[(comp, "mean")])
    sd = daily["event_id"].map(base[(comp, "std")])
    daily[f"z_{comp}"] = (daily[comp] - mu) / sd
daily["z_sent"] = -daily["z_sentiment"]                      # negative = higher risk
daily["z_eng"] = daily[["z_eng_posts", "z_eng_comms"]].mean(axis=1)
daily["z_eng_sens"] = daily[["z_eng_posts", "z_eng_comms", "z_eng_score"]].mean(axis=1)
daily.to_csv(OUT_DIR / "daily_components.csv", index=False)

# ---------------------------------------------------------------------------
# 5. Window z (mean over days -1..+7) and 0-100 scores
# ---------------------------------------------------------------------------
assert C.WINDOW_AGGREGATION == "mean"
win = daily[daily["label"] == "event"]
ev = win.groupby(["company", "event_id", "event_onset"]).agg(
    z_sent=("z_sent", "mean"),
    z_eng=("z_eng", "mean"),
    z_eng_sens=("z_eng_sens", "mean"),
    window_fast=("n_fast", "sum"),
    window_days=("day", "size"),
    window_days_no_text=("sentiment", lambda s: s.isna().sum()),
    window_posts=("n_posts", "sum"),
    window_comments=("n_comments", "sum"),
).reset_index()
ev["baseline_days"] = ev["event_id"].map(daily[is_base].groupby("event_id").size())

# archive-timing gap per event: share of fast-archived posts, window vs baseline
bsum = daily[is_base].groupby("event_id")[["n_fast", "n_posts"]].sum()
ev["fast_share_baseline"] = ev["event_id"].map(bsum["n_fast"] / bsum["n_posts"])
ev["fast_share_window"] = ev["window_fast"] / ev["window_posts"]
ev["archive_gap"] = ((ev["fast_share_window"] - ev["fast_share_baseline"]).abs()
                     > C.ARCHIVE_GAP_MAX_DIFF)

ev["score_sentiment_only"] = 100 * phi(ev["z_sent"])
ev["score_composite"] = 100 * phi(C.W_SENTIMENT * ev["z_sent"]
                                       + C.W_ENGAGEMENT * ev["z_eng"])
for ws, we in C.SENSITIVITY_WEIGHTS:
    ev[f"score_composite_{ws}_{we}"] = 100 * phi(ws * ev["z_sent"] + we * ev["z_eng"])
ok = ~ev["archive_gap"]
ev["score_composite_with_post_score"] = np.where(
    ok, 100 * phi(C.W_SENTIMENT * ev["z_sent"] + C.W_ENGAGEMENT * ev["z_eng_sens"]), np.nan)
ev.to_csv(OUT_DIR / "event_scores.csv", index=False)

# ---------------------------------------------------------------------------
# Checks (no score values or labels are printed here)
# ---------------------------------------------------------------------------
log(f"Events scored: {len(ev)} (expected 86)")
log(f"Window days per event: {ev['window_days'].min()}-{ev['window_days'].max()} (expected 9)")
log(f"Baseline days per event: {ev['baseline_days'].min()}-{ev['baseline_days'].max()}")
log(f"Window days with no text at all: {ev['window_days_no_text'].sum()}")
log(f"Events with the archive-timing gap (excluded from the post-score version): "
    f"{int(ev['archive_gap'].sum())} (expected 19); unaffected: {int(ok.sum())}")
log(f"Missing values in main scores: "
    f"{ev[['score_sentiment_only', 'score_composite']].isna().sum().sum()}")
(OUT_DIR / "score_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
print(f"Saved to {OUT_DIR}")
