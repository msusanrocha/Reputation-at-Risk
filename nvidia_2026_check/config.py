"""Shared settings for the event-selection and Reddit-collection scripts.

Edit this file only; the other scripts read from it.
"""

# ---------------------------------------------------------------------------
# Study period (UTC). Fix this BEFORE running the event rule.
# ---------------------------------------------------------------------------
# NVIDIA 2026 out-of-sample case (appendix only, not part of the hypothesis tests)
STUDY_START = "2026-07-01"
STUDY_END = "2026-12-09"

# ---------------------------------------------------------------------------
# Event selection rule (matches the proposal)
# ---------------------------------------------------------------------------
Z_THRESHOLD = 3.0            # spike if z >= this (re-run with 2.5 as sensitivity)
TRAILING_BASELINE_DAYS = 28  # trailing window for the GDELT z-score, excludes current day
DECLUSTER_DAYS = 7           # qualifying days within 7 days are merged into one event
EVENT_WINDOW = (-1, 7)       # Reddit event window, days relative to onset (inclusive)
BASELINE_WINDOW = (-60, -15) # Reddit baseline: spike-free days in this range (inclusive)

# Days dropped from every baseline (Reddit blackout, Jun 12-13 2023: many
# subreddits went private, so activity is artificially low). Affects the
# baselines of AAPL_02, GOOG_02, META_01, NVDA_03 and TSLA_02. The raw data
# and the data log keep these days; they are only excluded from baselines.
BASELINE_EXCLUDE_DAYS = ["2023-06-12", "2023-06-13"]

# ---------------------------------------------------------------------------
# Risk score (decided Nov 23 2026, BEFORE any event-window results were seen)
# ---------------------------------------------------------------------------
# Sentiment per text = P(positive) - P(negative) from RoBERTa.
# Engagement per day = log(1 + sum of items / subscribers in millions), for
# posts and for collected comments separately (subscribers = the value
# recorded on each post at archive time; comments take their parent post's).
W_SENTIMENT = 0.5            # composite = W_SENTIMENT*z_sent + W_ENGAGEMENT*z_eng
W_ENGAGEMENT = 0.5
SENSITIVITY_WEIGHTS = [(0.7, 0.3), (0.3, 0.7)]   # (sentiment, engagement)
WINDOW_AGGREGATION = "mean"  # window score = mean of the daily z-scores, days -1..+7
# 0-100 score = 100 * Phi(window z), Phi = standard normal CDF (fixed, no min-max)

# SD floor: a baseline SD below this is raised to it, so a near-flat baseline
# cannot produce huge z-scores. Value = the 5th percentile of the baseline SDs
# across all 86 events, computed per component (sentiment, post count, comment
# count) from BASELINE days only, never from event-window days.
SD_FLOOR_QUANTILE = 0.05

# NVIDIA 2026 case: fixed SD floors taken from the main study
# (data/reddit/scores/score_log.txt), NOT recomputed from this one event.
SD_FLOOR_FIXED = {"sentiment": 0.0412, "eng_posts": 0.1286, "eng_comms": 0.1842}

# Sensitivity version with post score (decided Nov 24 2026, before results):
# engagement z = mean of the post-count, comment-count and post-score z's, where
# post score per day = log(1 + sum of max(score, 0) / subscribers in millions).
# Upvote ratio is left out: its direction is ambiguous (low = contested, high on
# a critical post = agreement). Computed only for events without the
# archive-timing gap: the share of posts archived under ARCHIVE_FAST_SECONDS
# after posting and never re-archived may differ by at most ARCHIVE_GAP_MAX_DIFF
# between baseline and window (67 of 86 events expected).
ARCHIVE_FAST_SECONDS = 3600
ARCHIVE_GAP_MAX_DIFF = 0.20

# ---------------------------------------------------------------------------
# Companies
#   gdelt_query     : GDELT DOC 2.0 query string
#   reddit_pattern  : regex used to match posts in GENERAL subreddits
#   general_subs    : broad subreddits -> only posts matching reddit_pattern are kept
#   company_subs    : company-specific subreddits -> all posts are kept
#
# Queries, patterns and subreddits as used in the thesis (Appendix A, Table A1).
# ---------------------------------------------------------------------------
# NVIDIA 2026 case: only NVIDIA (same query, pattern and subreddits as the main study)
COMPANIES = {
    "NVIDIA": {
        "gdelt_query": 'Nvidia sourcelang:english',
        "reddit_pattern": r"\bnvidia\b",
        "general_subs": ["technology"],
        "company_subs": ["nvidia"],
    },
}

# ---------------------------------------------------------------------------
# Output folders
# ---------------------------------------------------------------------------
# Paths are relative to the project root (the folder above Scripts/),
# so the scripts run correctly from any folder.
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# NVIDIA 2026 case: separate data folder, so data/ is never touched
GDELT_DIR = PROJECT_ROOT / "data_nvidia2026" / "gdelt"
REDDIT_DIR = PROJECT_ROOT / "data_nvidia2026" / "reddit"

# Salt for pseudonymising usernames. It is read from salt.txt in the project
# root, which .gitignore keeps out of GitHub. Write any long random text in
# that file once and never change it, or the same user gets a different code.
_salt_file = PROJECT_ROOT / "salt.txt"
PSEUDONYM_SALT = (_salt_file.read_text(encoding="utf-8").strip()
                  if _salt_file.exists() else None)
