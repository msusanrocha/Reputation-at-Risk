"""Step 2a: fill data/reddit/raw/ from per-subreddit dump files instead of the API.

The Arctic Shift API was too slow for the full collection (estimated 5-6 more
days), so the remaining raw data comes from the per-subreddit dump files
(Watchful1, "Subreddit comments/submissions 2005-06 to 2025-12", Academic
Torrents; zstandard-compressed, one JSON record per line). The records have the
same format as the API's: a sample for r/google matched the API data post for
post (same daily counts, same fields, engagement within +/-1 vote).

This script writes the SAME raw files that 02_reddit_collect.py would download:
  raw/<sub>/posts/YYYY-MM-DD.json          all posts of the sub on that UTC day
  raw/<sub>/comments/YYYY-MM-DD.json       all comments of the sub on that day (company subs)
  raw/<sub>/post_comments/<post id>.json   comments of one matching post (general subs),
                                           up to COMMENT_HORIZON_DAYS after posting
Each record is written exactly as stored in the dump. Files that already exist
(downloaded from the API) are never overwritten. A day or post with no records
gets an empty file ([]), so 02_reddit_collect.py does not ask the API for it.
Every file this script creates is listed in raw/_dump_manifest.csv.

Afterwards run 02_reddit_collect.py as usual: it finds every raw file on disk,
makes (almost) no API calls, and writes the cleaned CSVs.

Run:  python Scripts/02a_dumps_to_raw.py D:\\reddit\\subreddits25
Needs: pip install zstandard pandas
"""

import csv
import importlib.util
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

# Reuse the day labelling and settings of the collection script, so both
# scripts always agree on which days and posts are needed.
_spec = importlib.util.spec_from_file_location(
    "collect", os.path.join(os.path.dirname(os.path.abspath(__file__)), "02_reddit_collect.py"))
collect = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(collect)

RAW_DIR = collect.RAW_DIR
HORIZON = collect.COMMENT_HORIZON_DAYS * 86400
FLUSH_LINES = 200_000   # write buffered records to disk after this many lines

RE_CREATED = re.compile(r'"created_utc":\s*"?(\d+)')
RE_LINK = re.compile(r'"link_id":\s*"t3_([a-z0-9]+)"')


def day_of(ts):
    return datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m-%d")


def read_lines(path):
    """Yield each JSON line of a .zst dump file (text, not yet parsed)."""
    with open(path, "rb") as fh:
        reader = zstandard.ZstdDecompressor(max_window_size=2**31).stream_reader(fh)
        for line in io.TextIOWrapper(reader, encoding="utf-8", errors="replace"):
            line = line.strip()
            if line:
                yield line


class PartWriter:
    """Collects raw JSON lines per output file in temporary .part files,
    then turns each into a JSON list. Existing final files are left alone."""

    def __init__(self):
        self.buffer = defaultdict(list)
        self.n = 0
        self.touched = set()

    def add(self, final_path, line):
        self.buffer[final_path].append(line)
        self.n += 1
        if self.n >= FLUSH_LINES:
            self.flush()

    def flush(self):
        for final_path, lines in self.buffer.items():
            os.makedirs(os.path.dirname(final_path), exist_ok=True)
            with open(final_path + ".part", "a", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            self.touched.add(final_path)
        self.buffer.clear()
        self.n = 0

    def finish(self, manifest, sub, kind):
        self.flush()
        for final_path in sorted(self.touched):
            with open(final_path + ".part", encoding="utf-8") as fh:
                lines = [l for l in fh.read().split("\n") if l]
            write_final(final_path, "[" + ",".join(lines) + "]", manifest, sub, kind, len(lines))
            os.remove(final_path + ".part")
        self.touched.clear()


def write_final(path, text, manifest, sub, kind, n):
    """Write a finished raw file (temporary name first, then rename)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)
    manifest.writerow([sub, kind, os.path.basename(path)[:-5], n])


def remove_stale_parts():
    """Remove .part files left by an interrupted run (they would double-count)."""
    for root, _, files in os.walk(RAW_DIR):
        for f in files:
            if f.endswith(".part"):
                os.remove(os.path.join(root, f))


def needed_days():
    """Labelled days per company, exactly as 02_reddit_collect.py computes them."""
    cand = pd.read_csv(os.path.join(C.GDELT_DIR, "candidates.csv"), parse_dates=["onset"])
    out = {}
    for company, group in cand.groupby("company"):
        events = sorted(zip(group["event_id"], group["onset"].dt.normalize()), key=lambda e: e[1])
        days = collect.label_days(company, events)
        out[company] = {d.strftime("%Y-%m-%d") for d in days["day"]}
    return out


def main():
    if len(sys.argv) != 2:
        print("Usage: python Scripts/02a_dumps_to_raw.py <folder with the .zst files>")
        return
    dump_dir = sys.argv[1]
    remove_stale_parts()
    company_days = needed_days()

    # which days each subreddit needs, and which company patterns apply to general subs
    sub_days, general = defaultdict(set), defaultdict(list)
    for company, days in company_days.items():
        cfg = C.COMPANIES[company]
        for sub in cfg["general_subs"]:
            sub_days[sub] |= days
            general[sub].append((re.compile(cfg["reddit_pattern"], re.IGNORECASE), days))
        for sub in cfg["company_subs"]:
            sub_days[sub] |= days

    os.makedirs(RAW_DIR, exist_ok=True)
    man_path = os.path.join(RAW_DIR, "_dump_manifest.csv")
    new_manifest = not os.path.exists(man_path)
    with open(man_path, "a", newline="", encoding="utf-8") as mf:
        manifest = csv.writer(mf)
        if new_manifest:
            manifest.writerow(["subreddit", "kind", "file", "n_records"])

        for sub in sorted(sub_days):
            days = sub_days[sub]
            is_general = sub in general
            print(f"\n== r/{sub}: {len(days)} days needed ==")
            missing = [k for k in ("submissions", "comments")
                       if not os.path.exists(os.path.join(dump_dir, f"{sub}_{k}.zst"))]
            if missing:
                # e.g. r/facebook: no dump downloaded because the API already collected it
                print(f"  no dump file for {', '.join(missing)}: skipped "
                      f"(02_reddit_collect.py will use the API for anything still missing)")
                continue

            # ---- posts ----------------------------------------------------
            post_path = lambda d: os.path.join(RAW_DIR, sub, "posts", f"{d}.json")
            todo = {d for d in days if not os.path.exists(post_path(d))}
            matched = {}  # general subs: post id -> created_utc
            writer = PartWriter()
            n = 0
            if not todo and not is_general:
                print("  posts: all days already on disk")
            for line in ([] if (not todo and not is_general) else
                         read_lines(os.path.join(dump_dir, f"{sub}_submissions.zst"))):
                m = RE_CREATED.search(line)
                if not m:
                    continue
                d = day_of(m.group(1))
                if d not in days:
                    continue
                if d in todo:
                    writer.add(post_path(d), line)
                    n += 1
                if is_general:
                    p = json.loads(line)
                    text = f"{p.get('title') or ''} {p.get('selftext') or ''}"
                    if any(d in cdays and pat.search(text) for pat, cdays in general[sub]):
                        matched[p["id"]] = int(float(p["created_utc"]))
            writer.finish(manifest, sub, "posts")
            for d in sorted(todo):
                if not os.path.exists(post_path(d)):
                    write_final(post_path(d), "[]", manifest, sub, "posts", 0)
            print(f"  posts: {n} records written for {len(todo)} new days")

            # ---- comments -------------------------------------------------
            writer = PartWriter()
            n = 0
            src = os.path.join(dump_dir, f"{sub}_comments.zst")
            if is_general:
                cpath = lambda pid: os.path.join(RAW_DIR, sub, "post_comments", f"{pid}.json")
                todo_posts = {pid: t for pid, t in matched.items() if not os.path.exists(cpath(pid))}
                print(f"  {len(matched)} matching posts, {len(todo_posts)} need comments")
                for line in (read_lines(src) if todo_posts else []):
                    m = RE_LINK.search(line)
                    if not m or m.group(1) not in todo_posts:
                        continue
                    t = int(RE_CREATED.search(line).group(1))
                    t0 = todo_posts[m.group(1)] - 1
                    if t0 < t < t0 + HORIZON:   # same window as the API query
                        writer.add(cpath(m.group(1)), line)
                        n += 1
                writer.finish(manifest, sub, "post_comments")
                for pid in sorted(todo_posts):
                    if not os.path.exists(cpath(pid)):
                        write_final(cpath(pid), "[]", manifest, sub, "post_comments", 0)
            else:
                cpath = lambda d: os.path.join(RAW_DIR, sub, "comments", f"{d}.json")
                todo = {d for d in days if not os.path.exists(cpath(d))}
                for line in (read_lines(src) if todo else []):
                    m = RE_CREATED.search(line)
                    if not m:
                        continue
                    d = day_of(m.group(1))
                    if d in todo:
                        writer.add(cpath(d), line)
                        n += 1
                writer.finish(manifest, sub, "comments")
                for d in sorted(todo):
                    if not os.path.exists(cpath(d)):
                        write_final(cpath(d), "[]", manifest, sub, "comments", 0)
            print(f"  comments: {n} records written")

    print("\nDone. Now run: python Scripts/02_reddit_collect.py")


if __name__ == "__main__":
    main()
