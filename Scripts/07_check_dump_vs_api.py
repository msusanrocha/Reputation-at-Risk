"""Step 7: check that the dump files agree with the data downloaded from the API.

For every subreddit that has both API-downloaded raw files and a dump file,
compares the two on the days (or posts) that came from the API:
  - posts:    which post ids each source has per day, and score / num_comments
  - comments: which comment ids each source has (per day for company subs,
              per post for general subs such as r/technology)
Raw files written from dumps are recognised through raw/_dump_manifest.csv,
so only genuinely API-downloaded files are compared.

Outputs:
  data/reddit/checks/dump_vs_api_summary.csv   one row per subreddit and kind
  data/reddit/checks/dump_vs_api_<sub>_<kind>.csv   per day / per post detail

Run:  python Scripts/07_check_dump_vs_api.py D:/reddit/subreddits25
Needs: pip install zstandard pandas
"""

import csv
import io
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone

import pandas as pd
import zstandard

import config as C

RAW_DIR = os.path.join(C.REDDIT_DIR, "raw")
OUT_DIR = os.path.join(C.REDDIT_DIR, "checks")
HORIZON = 30 * 86400   # same comment window as the collection (COMMENT_HORIZON_DAYS)
RE_CREATED = re.compile(r'"created_utc":\s*"?(\d+)')
RE_LINK = re.compile(r'"link_id":\s*"t3_([a-z0-9]+)"')


def day_of(ts):
    return datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m-%d")


def read_lines(path):
    with open(path, "rb") as fh:
        reader = zstandard.ZstdDecompressor(max_window_size=2**31).stream_reader(fh)
        for line in io.TextIOWrapper(reader, encoding="utf-8", errors="replace"):
            if line.strip():
                yield line


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def dump_made():
    """Raw files created from dumps: {(sub, kind)} -> set of file stems."""
    made = defaultdict(set)
    path = os.path.join(RAW_DIR, "_dump_manifest.csv")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                made[(r["subreddit"], r["kind"])].add(r["file"])
    return made


def api_files(sub, kind, made):
    folder = os.path.join(RAW_DIR, sub, kind)
    if not os.path.isdir(folder):
        return []
    stems = [f[:-5] for f in os.listdir(folder) if f.endswith(".json")]
    return sorted(s for s in stems if s not in made[(sub, kind)])


def summarise(sub, kind, n_units, api_ids, dump_ids, pairs=None):
    both = api_ids & dump_ids
    row = dict(subreddit=sub, kind=kind, units_compared=n_units,
               api_items=len(api_ids), dump_items=len(dump_ids), in_both=len(both),
               pct_api_found_in_dump=round(100 * len(both) / max(len(api_ids), 1), 2),
               pct_dump_found_in_api=round(100 * len(both) / max(len(dump_ids), 1), 2))
    if pairs:
        d = pd.DataFrame(pairs, columns=["s_api", "s_dump", "c_api", "c_dump"]).astype(float)
        row.update(pct_score_equal=round(float(100 * (d.s_api == d.s_dump).mean()), 2),
                   pct_score_within_1=round(float(100 * ((d.s_api - d.s_dump).abs() <= 1).mean()), 2),
                   median_abs_score_diff=float((d.s_api - d.s_dump).abs().median()),
                   pct_num_comments_equal=round(float(100 * (d.c_api == d.c_dump).mean()), 2))
    return row


def check_posts(sub, dump_dir, made):
    days = set(api_files(sub, "posts", made))
    if not days:
        return None
    api = {}
    per_day = defaultdict(lambda: [0, 0, 0])
    for d in days:
        for p in load(os.path.join(RAW_DIR, sub, "posts", f"{d}.json")):
            api[p["id"]] = (d, p.get("score"), p.get("num_comments"))
            per_day[d][0] += 1
    dump_ids, pairs = set(), []
    for line in read_lines(os.path.join(dump_dir, f"{sub}_submissions.zst")):
        m = RE_CREATED.search(line)
        if not m or day_of(m.group(1)) not in days:
            continue
        p = json.loads(line)
        dump_ids.add(p["id"])
        per_day[day_of(m.group(1))][1] += 1
        if p["id"] in api:
            per_day[api[p["id"]][0]][2] += 1
            pairs.append((api[p["id"]][1], p.get("score"), api[p["id"]][2], p.get("num_comments")))
    pd.DataFrame([(d, *v) for d, v in sorted(per_day.items())],
                 columns=["day", "api", "dump", "both"]).to_csv(
        os.path.join(OUT_DIR, f"dump_vs_api_{sub}_posts.csv"), index=False)
    return summarise(sub, "posts", len(days), set(api), dump_ids, pairs), api


def check_comments(sub, dump_dir, made, is_general, api_posts):
    if is_general:
        stems = set(api_files(sub, "post_comments", made))
        api_ids = set()
        for pid in stems:
            for c in load(os.path.join(RAW_DIR, sub, "post_comments", f"{pid}.json")):
                api_ids.add(c["id"])
        # post creation times, needed for the 30-day window
        created = {}
        for line in read_lines(os.path.join(dump_dir, f"{sub}_submissions.zst")):
            m = re.search(r'"id":\s*"([a-z0-9]+)"', line)
            if m and m.group(1) in stems:
                created[m.group(1)] = int(RE_CREATED.search(line).group(1))
        dump_ids = set()
        for line in read_lines(os.path.join(dump_dir, f"{sub}_comments.zst")):
            m = RE_LINK.search(line)
            if not m or m.group(1) not in created:
                continue
            t = int(RE_CREATED.search(line).group(1))
            t0 = created[m.group(1)] - 1
            if t0 < t < t0 + HORIZON:
                dump_ids.add(json.loads(line)["id"])
        return summarise(sub, "post_comments", len(stems), api_ids, dump_ids)
    days = set(api_files(sub, "comments", made))
    if not days:
        return None
    api_ids = set()
    for d in days:
        api_ids |= {c["id"] for c in load(os.path.join(RAW_DIR, sub, "comments", f"{d}.json"))}
    dump_ids = set()
    for line in read_lines(os.path.join(dump_dir, f"{sub}_comments.zst")):
        m = RE_CREATED.search(line)
        if m and day_of(m.group(1)) in days:
            dump_ids.add(json.loads(line)["id"])
    return summarise(sub, "comments", len(days), api_ids, dump_ids)


def main():
    if len(sys.argv) < 2:
        print("Usage: python Scripts/07_check_dump_vs_api.py <dump folder> [subreddit ...]")
        return
    dump_dir, only = sys.argv[1], sys.argv[2:]
    made = dump_made()
    general = {s for cfg in C.COMPANIES.values() for s in cfg["general_subs"]}
    subs = sorted({s for cfg in C.COMPANIES.values() for s in cfg["general_subs"] + cfg["company_subs"]})
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for sub in subs:
        if only and sub not in only:
            continue
        if not all(os.path.exists(os.path.join(dump_dir, f"{sub}_{k}.zst"))
                   for k in ("submissions", "comments")):
            print(f"r/{sub}: no dump file, skipped")
            continue
        print(f"r/{sub}: comparing posts...")
        res = check_posts(sub, dump_dir, made)
        if res is None:
            print(f"r/{sub}: no API-downloaded files, skipped")
            continue
        rows.append(res[0])
        print(f"  {res[0]}")
        print(f"r/{sub}: comparing comments...")
        r = check_comments(sub, dump_dir, made, sub in general, res[1])
        if r:
            rows.append(r)
            print(f"  {r}")
    out = os.path.join(OUT_DIR, "dump_vs_api_summary.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nDone. Summary in {out}")


if __name__ == "__main__":
    main()
