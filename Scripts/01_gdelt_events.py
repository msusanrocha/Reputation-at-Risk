"""Step 1: detect candidate negative reputational events from GDELT news coverage.

Detection (default run), for each company in config.py:
  1. Downloads daily article counts from the GDELT DOC 2.0 API (TimelineVolRaw):
     all matching articles, and only those with negative tone (tone<0). One
     request per series covers the whole study period (2 requests per company;
     GDELT still returns daily resolution for a multi-year range).
  2. Flags days where coverage z-score >= Z_THRESHOLD and the negative-article
     share (negative / all matching articles) is above its trailing mean.
  3. Merges flagged days within DECLUSTER_DAYS into one event (peak-z day = onset).

Headlines (--headlines, run AFTER detection has finished for all companies):
  4. Pulls top headlines around each onset to support manual coding.

Outputs (in data/gdelt/):
  raw/*.json              every GDELT reply, saved unchanged
  http_errors.log         status, headers and body of every failed request
  daily_<Company>.csv     daily share, negative share, z-score, spike flag (needed by step 2)
  candidates.csv          one row per candidate event, with headlines and blank
                          coding columns (coder1, coder2, confirmed)

Run:  python Scripts/01_gdelt_events.py               (detection)
      python Scripts/01_gdelt_events.py --headlines   (afterwards, for coding)
Options: --max-failures N   stop after N failed requests in a row (default 5)
Needs: pip install requests pandas

Re-running is always safe: replies already in raw/ are reused, so only the
missing pieces are requested, and coding already typed into candidates.csv is kept.
"""

import argparse
import email.utils
import json
import os
import time
from datetime import datetime, timezone

import pandas as pd
import requests

import config as C

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
PAUSE_SECONDS = 10     # wait before every request (GDELT asks for at most one per 5 s)
BACKOFF_SECONDS = 30   # extra wait after a failed request (grows with each attempt)
MAX_WAIT_SECONDS = 300 # if GDELT asks us to wait longer than this, stop instead
TIMEOUT_SECONDS = 90   # GDELT can be slow to answer long date ranges
RETRIES = 3            # attempts per request before giving up on that request
LEGACY_CHUNK_DAYS = 90 # chunk size used by earlier versions (to reuse their raw files)

RAW_DIR = os.path.join(C.GDELT_DIR, "raw")
ERROR_LOG = os.path.join(C.GDELT_DIR, "http_errors.log")


class StopRun(Exception):
    """Raised by the stop rule: too many failed requests in a row."""


# ---------------------------------------------------------------------------
# HTTP helper
# ---------------------------------------------------------------------------
max_failures = 5          # stop rule, set from --max-failures in main()
consecutive_failures = 0  # failed requests in a row (reset by any success)


def log_failure(raw_name, params, status, headers, body):
    """Append the full details of a failed request to http_errors.log."""
    with open(ERROR_LOG, "a", encoding="utf-8") as fh:
        fh.write(f"--- {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC  {raw_name}\n")
        fh.write(f"params:  {params}\n")
        fh.write(f"status:  {status}\n")
        fh.write(f"headers: {headers}\n")
        fh.write(f"body:    {body[:1000]}\n\n")


def retry_after_seconds(r):
    """Seconds to wait from a Retry-After header (number or HTTP date), or None."""
    value = r.headers.get("Retry-After")
    if not value:
        return None
    if value.strip().isdigit():
        return int(value)
    try:
        when = email.utils.parsedate_to_datetime(value)
        return max(0, int((when - datetime.now(timezone.utc)).total_seconds()))
    except (TypeError, ValueError):
        return None


def gdelt_get(params, raw_name):
    """GET the GDELT DOC API and return parsed JSON (or None if it keeps failing).

    The reply is saved unchanged to data/gdelt/raw/<raw_name>.json before parsing.
    If that file already exists (from an earlier run), it is read instead of
    calling the API again, so re-running the script only fills the gaps.

    Stop rule: after max_failures failed requests in a row, StopRun is raised so
    the caller can save what it has and exit, instead of retrying for hours.
    """
    global consecutive_failures
    raw_path = os.path.join(RAW_DIR, f"{raw_name}.json")
    if os.path.exists(raw_path):
        with open(raw_path, encoding="utf-8") as fh:
            return json.load(fh)

    for attempt in range(1, RETRIES + 1):
        time.sleep(PAUSE_SECONDS)
        wait = BACKOFF_SECONDS * attempt          # wait longer after each failure
        try:
            r = requests.get(GDELT_URL, params=params, timeout=TIMEOUT_SECONDS)
            if r.status_code != 200:
                problem = f"HTTP {r.status_code}"
                log_failure(raw_name, params, r.status_code, dict(r.headers), r.text)
                # Honour Retry-After if GDELT sends one (as of Nov 2026 it does not)
                asked = retry_after_seconds(r)
                if asked is not None:
                    problem += f", Retry-After {asked} s"
                    if asked > MAX_WAIT_SECONDS:
                        print(f"    {problem}: GDELT asks for a long pause, stopping.")
                        raise StopRun(problem)
                    wait = asked
                problem += f", body: {r.text[:100]!r}"
            else:
                js = r.json()   # ValueError if GDELT answered in plain text
                with open(raw_path, "w", encoding="utf-8") as fh:
                    fh.write(r.text)
                consecutive_failures = 0
                return js
        except requests.RequestException as e:
            problem = f"network error ({type(e).__name__})"
            log_failure(raw_name, params, "network error", {}, repr(e))
        except ValueError:
            # GDELT answers in plain text (not JSON) for query errors and when busy
            problem = f"non-JSON reply: {r.text[:100]!r}"
            log_failure(raw_name, params, r.status_code, dict(r.headers), r.text)

        consecutive_failures += 1
        print(f"    {problem}")
        if consecutive_failures >= max_failures:
            raise StopRun(f"{consecutive_failures} failed requests in a row")
        if attempt < RETRIES:
            print(f"    attempt {attempt}/{RETRIES} failed, waiting {wait} s")
            time.sleep(wait)
    return None


def fmt(ts):
    return ts.strftime("%Y%m%d%H%M%S")


def parse_points(js):
    """Return list of data points from the first timeline series, or []."""
    if not js or not js.get("timeline"):
        return []
    return js["timeline"][0].get("data", [])


def to_ts(s):
    return pd.to_datetime(s, format="%Y%m%dT%H%M%SZ", utc=True, errors="coerce")


# ---------------------------------------------------------------------------
# Download daily coverage share and tone
# ---------------------------------------------------------------------------
def legacy_chunks(company, mode, start, end):
    """Data points from 90-day chunk files saved by earlier versions, or None.

    Earlier versions requested the period in 90-day chunks. If every chunk for
    this company and mode is already on disk, reuse them instead of calling the
    API. (Checked for Tesla volraw: the chunks and a single whole-period request
    give identical values for all 1,108 days.) Neighbouring chunks share their
    boundary day with identical values; daily_sums drops the duplicate.
    """
    points = []
    chunk_start = start
    while chunk_start < end:
        chunk_end = min(chunk_start + pd.Timedelta(days=LEGACY_CHUNK_DAYS), end)
        path = os.path.join(RAW_DIR, f"{company}_{chunk_start:%Y%m%d}_{chunk_end:%Y%m%d}_{mode}.json")
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as fh:
            points += parse_points(json.load(fh))
        chunk_start = chunk_end
    return points


def fetch_series(company, query, name, start, end):
    """Daily article counts (TimelineVolRaw) for one query, or None on failure.

    name is 'volraw' (all matching articles) or 'negvolraw' (only matching
    articles with negative tone, i.e. the query plus GDELT's tone<0 filter).
    One request covers the whole period: GDELT returns daily resolution
    ("date_resolution": "day") even for a multi-year range.
    """
    points = legacy_chunks(company, name, start, end)
    if points is not None:
        return points
    js = gdelt_get({"query": query, "format": "json", "mode": "timelinevolraw",
                    "startdatetime": fmt(start), "enddatetime": fmt(end)},
                   f"{company}_{start:%Y%m%d}_{end:%Y%m%d}_{name}")
    return None if js is None else parse_points(js)


def daily_sums(points, cols):
    """Sum data points per UTC day. Boundary days of legacy chunks appear twice
    with identical values, so duplicate timestamps are dropped first."""
    df = pd.DataFrame([(to_ts(p["date"]), p["value"], p["norm"]) for p in points],
                      columns=["ts"] + cols).dropna(subset=["ts"]).drop_duplicates("ts")
    df["day"] = df["ts"].dt.floor("D")
    return df.groupby("day")[cols].sum()


def fetch_daily(company, query, start, end):
    """Daily coverage share and negative-article share for one query.

    Returns (data frame, list of measures that failed to download).
    """
    # Raw counts: 'value' = matching articles, 'norm' = all articles GDELT
    # monitored that day, so value / norm is the exact daily coverage share.
    vol_points = fetch_series(company, query, "volraw", start, end)
    if vol_points is None:
        return pd.DataFrame(), ["volraw"]   # no point asking for the second series yet
    # Same query restricted to articles with negative tone (GDELT tone < 0)
    neg_points = fetch_series(company, f"{query} tone<0", "negvolraw", start, end)
    if neg_points is None:
        return pd.DataFrame(), ["negvolraw"]
    if not vol_points:
        return pd.DataFrame(), []

    g = daily_sums(vol_points, ["count", "norm"])
    share = g["count"] / g["norm"]
    neg = daily_sums(neg_points, ["neg_count", "neg_norm"])["neg_count"]

    df = pd.DataFrame({"count": g["count"], "neg_count": neg, "share": share}).sort_index()
    full = pd.date_range(df.index.min(), df.index.max(), freq="D", tz="UTC")
    df = df.reindex(full)
    df.index.name = "day"

    # Days missing from the tone<0 reply: 0 negative articles if the day is in
    # the total-coverage reply (GDELT omits empty days), otherwise left missing.
    in_total = df.index.isin(g.index)
    in_neg = df.index.isin(neg.index)
    df.loc[in_total & ~in_neg, "neg_count"] = 0
    print(f"  days in both replies: {(in_total & in_neg).sum()}, "
          f"only in total (negative count set to 0): {(in_total & ~in_neg).sum()}, "
          f"in neither (missing): {(~in_total & ~in_neg).sum()}, "
          f"only in tone<0 (missing, no total): {(~in_total & in_neg).sum()}")

    # Negative-article share: negative articles / all matching articles that day
    df["neg_share"] = df["neg_count"] / df["count"]
    return df, []


# ---------------------------------------------------------------------------
# Spike rule
# ---------------------------------------------------------------------------
def apply_rule(df):
    n = C.TRAILING_BASELINE_DAYS
    past_share = df["share"].shift(1).rolling(n, min_periods=n)
    past_neg = df["neg_share"].shift(1).rolling(n, min_periods=n)
    df["z"] = (df["share"] - past_share.mean()) / past_share.std()
    df["neg_share_baseline"] = past_neg.mean()
    df["spike"] = df["z"] >= C.Z_THRESHOLD
    # Negative direction: a larger share of the coverage is negative than usual
    df["negative"] = df["neg_share"] > df["neg_share_baseline"]
    df["qualifies"] = df["spike"] & df["negative"]
    return df


def decluster(df):
    """Group qualifying days within DECLUSTER_DAYS; onset = highest-z day."""
    days = df.index[df["qualifies"]].sort_values()
    events, cluster = [], []
    for d in days:
        if cluster and (d - cluster[-1]).days > C.DECLUSTER_DAYS:
            events.append(cluster)
            cluster = []
        cluster.append(d)
    if cluster:
        events.append(cluster)

    rows = []
    for cl in events:
        onset = df.loc[cl, "z"].idxmax()
        rows.append({
            "onset": onset.date(),
            "cluster_first_day": cl[0].date(),
            "cluster_last_day": cl[-1].date(),
            "z": round(df.at[onset, "z"], 2),
            "neg_share": round(df.at[onset, "neg_share"], 3),
            "neg_share_baseline": round(df.at[onset, "neg_share_baseline"], 3),
        })
    return rows


# ---------------------------------------------------------------------------
# Candidates file
# ---------------------------------------------------------------------------
CANDIDATES = os.path.join(C.GDELT_DIR, "candidates.csv")
# Filled after detection (by --headlines or by hand); kept when the script re-runs.
# headline_manual / url_manual: a headline and link found by hand when GDELT gave none.
HAND_COLS = ["headlines", "headline_manual", "url_manual", "coder1", "coder2", "confirmed"]
COLS = ["company", "onset", "z", "neg_share", "neg_share_baseline",
        "cluster_first_day", "cluster_last_day"] + HAND_COLS
DATE_COLS = ["onset", "cluster_first_day", "cluster_last_day", "search_start", "search_end"]


def iso_dates(s):
    """Return dates as YYYY-MM-DD. Excel on this computer re-saves CSV dates as
    M/D/YYYY (e.g. 7/6/2023 = 6 July 2023), so both forms are accepted."""
    d = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    d = d.fillna(pd.to_datetime(s, format="%m/%d/%Y", errors="coerce"))
    bad = s[(s != "") & d.isna()]
    if len(bad):
        raise ValueError(f"Unrecognised dates in candidates.csv: {list(bad.unique()[:5])}")
    return d.dt.strftime("%Y-%m-%d").where(s != "", "")


def read_candidates():
    """Read candidates.csv as text, with all date columns back in YYYY-MM-DD."""
    cand = pd.read_csv(CANDIDATES, dtype=str, keep_default_na=False)
    for col in DATE_COLS:
        if col in cand:
            cand[col] = iso_dates(cand[col])
    return cand


def write_candidates(df):
    """Write candidates.csv; return False (with a message) if it is open elsewhere."""
    try:
        df.to_csv(CANDIDATES, index=False, encoding="utf-8")
        return True
    except PermissionError:
        print(f"\nCould not save {CANDIDATES}: it is open in another program (e.g. Excel).")
        print("Close it and re-run. Nothing is lost: the GDELT replies are saved in raw/.")
        return False


def save_candidates(rows):
    """Write candidates.csv, keeping headlines and coding from an earlier version.

    Every column added by hand to an earlier candidates.csv (e.g. coding
    columns) is kept, as is that file's row order; new events go at the end.
    """
    out = pd.DataFrame(rows)
    out["onset"] = out["onset"].astype(str)
    extra = []
    if os.path.exists(CANDIDATES):
        old = read_candidates()
        old["_row"] = range(len(old))
        keep = [col for col in old.columns if col not in out.columns]
        out = out.merge(old[["company", "onset"] + keep], on=["company", "onset"], how="left")
        out = out.sort_values("_row", na_position="last").drop(columns="_row")
        extra = [col for col in keep if col not in COLS and col != "_row"]
    for col in HAND_COLS + extra:
        if col not in out:
            out[col] = ""
        out[col] = out[col].fillna("")
    # coder1: yes / no (negative reputational event?); coder2: second coder on
    # a subset; confirmed: final decision yes / no
    if write_candidates(out[COLS + extra]):
        print(f"\nSaved {len(out)} candidates to {CANDIDATES}")


# ---------------------------------------------------------------------------
# Detection (default run)
# ---------------------------------------------------------------------------
def detect():
    # Start early enough that the first study day already has a full trailing baseline
    start = pd.Timestamp(C.STUDY_START, tz="UTC") - pd.Timedelta(days=C.TRAILING_BASELINE_DAYS + 1)
    end = pd.Timestamp(C.STUDY_END, tz="UTC") + pd.Timedelta(days=1)

    all_candidates, incomplete = [], []
    stopped = None
    for company, cfg in C.COMPANIES.items():
        print(f"\n== {company} ==")
        try:
            df, failed = fetch_daily(company, cfg["gdelt_query"], start, end)
        except StopRun as e:
            stopped = e
            names = list(C.COMPANIES)
            incomplete += names[names.index(company):]   # this one and all after it
            break
        if failed:
            # A gap would distort the z-scores, so the rule is not applied yet
            print(f"  Download failed for: {', '.join(failed)}. Skipping this company for now.")
            incomplete.append(company)
            continue
        if df.empty:
            print("  No data returned. Check the query, or whether GDELT DOC covers this period.")
            continue

        first, last = df["share"].first_valid_index(), df["share"].last_valid_index()
        print(f"  data from {first.date()} to {last.date()}")
        if first > pd.Timestamp(C.STUDY_START, tz="UTC"):
            print("  WARNING: GDELT returned nothing before", first.date(),
                  "- the DOC API may not cover your full study period.")

        df = apply_rule(df)
        df = df[df.index >= pd.Timestamp(C.STUDY_START, tz="UTC")]
        df.to_csv(os.path.join(C.GDELT_DIR, f"daily_{company}.csv"))

        events = decluster(df)
        print(f"  {len(events)} candidate events")
        for ev in events:
            ev["company"] = company
            all_candidates.append(ev)

    if stopped:
        print(f"\nSTOPPED ({stopped}). Details of each failure are in {ERROR_LOG}")
    if all_candidates:
        save_candidates(all_candidates)
    else:
        print("\nNo candidate events found.")
    if incomplete:
        print(f"Not finished: {', '.join(incomplete)}. Re-run later: downloaded")
        print("replies are reused and only the missing ones are requested.")
    else:
        print("Detection complete for all companies.")
        print("Next: python Scripts/01_gdelt_events.py --headlines")


# ---------------------------------------------------------------------------
# Headlines for manual coding (--headlines)
# ---------------------------------------------------------------------------
def headlines(company, query, onset, n=15):
    day0 = pd.Timestamp(onset, tz="UTC")
    js = gdelt_get({"query": query, "mode": "artlist", "format": "json",
                    "maxrecords": n, "sort": "hybridrel",
                    "startdatetime": fmt(day0 - pd.Timedelta(days=1)),
                    "enddatetime": fmt(day0 + pd.Timedelta(days=2))},
                   f"{company}_{day0:%Y%m%d}_headlines")
    if js is None:
        return None     # download failed; left blank and retried on the next run
    if not js.get("articles"):
        return "(no articles found)"
    return " | ".join(f"{a.get('title', '').strip()} ({a.get('domain', '')})"
                      for a in js["articles"])


def add_headlines():
    if not os.path.exists(CANDIDATES):
        print("No candidates.csv yet. Run detection first (without --headlines).")
        return
    cand = read_candidates()
    for col in HAND_COLS:
        if col not in cand:
            cand[col] = ""   # add columns missing from an older candidates.csv
    # Only 'headlines' is filled below; all other columns and the row order are kept
    todo = cand.index[cand["headlines"] == ""]
    print(f"{len(todo)} of {len(cand)} candidates still need headlines")
    try:
        for i in todo:
            company, onset = cand.at[i, "company"], cand.at[i, "onset"]
            print(f"  {company} {onset}")
            text = headlines(company, C.COMPANIES[company]["gdelt_query"], onset)
            if text is not None:
                cand.at[i, "headlines"] = text
    except StopRun as e:
        print(f"\nSTOPPED ({e}). Details of each failure are in {ERROR_LOG}")
    finally:
        # Always save, so headlines fetched before a stop are not lost
        saved = write_candidates(cand)
    if not saved:
        return
    left = (cand["headlines"] == "").sum()
    print(f"Saved {CANDIDATES}; {left} candidates still without headlines"
          + (" (re-run --headlines later)." if left else "."))
    if not left:
        print("Next: fill coder1/coder2/confirmed, save, then run Scripts/02_reddit_collect.py")


# ---------------------------------------------------------------------------
def main():
    global max_failures
    parser = argparse.ArgumentParser(description="GDELT event detection (step 1)")
    parser.add_argument("--headlines", action="store_true",
                        help="fetch headlines for candidates.csv (run after detection)")
    parser.add_argument("--max-failures", type=int, default=max_failures,
                        help="stop after this many failed requests in a row")
    args = parser.parse_args()
    max_failures = args.max_failures

    os.makedirs(RAW_DIR, exist_ok=True)
    if args.headlines:
        add_headlines()
    else:
        detect()


if __name__ == "__main__":
    main()
