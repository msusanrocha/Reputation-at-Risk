"""Step 10: hypothesis tests (H1, detection test, H3, H2) and sensitivity reruns.

Reads the scores from 08_risk_score.py and, ONLY HERE, the final Yes/No labels
(column `confirmed` in data/gdelt/candidates.csv). Scores were fixed before the
labels were joined.

Tests (as in Section 3.8 of the thesis):
  H1 main      : per confirmed (Yes) event, mean daily composite z in the event
                 window (days -1..+7) vs mean daily composite z over its own
                 baseline days (blackout days excluded). Wilcoxon signed-rank,
                 two-sided, n = number of Yes events. Sign test as a check.
  H1 robustness: leave-one-company-out rerun; per-company descriptive table of
                 window-minus-baseline differences; post-level Mann-Whitney U
                 (post scores on event-window days vs baseline days, Yes events).
  Detection    : all 86 candidates, composite 0-100 score predicting Yes:
                 ROC-AUC with DeLong 95% CI; precision and recall at
                 THRESHOLD; Mann-Whitney U Yes vs No (if >= 10 Yes events).
  H3           : ROC-AUC sentiment-only vs composite on the 86 candidates,
                 paired DeLong test.
  Sensitivity  : H1, detection AUC and H3 rerun with (a) weights 0.7/0.3 and
                 0.3/0.7, (b) post score added to engagement on the 67 events
                 without the archive-timing gap, (c) without the events with
                 fewer than MIN_WINDOW_POSTS event-window posts.
                 (The z >= 2.5 event set needs a new GDELT/Reddit run: not here.)
  H2           : Cohen's kappa between the two annotators (items both labelled);
                 Spearman correlation between the post score and the consensus
                 label, from the consensus column of labelling/h2_reconciliation.xlsx
                 (or labelling/h2_consensus.csv with columns item, consensus).
                 Until then the disagreements are written out for resolution.

Outputs: data/reddit/results/ (results_log.txt and one CSV per table).

Run:   python Scripts/10_analysis.py            (needs `confirmed` filled for all 86)
       python Scripts/10_analysis.py --dry-run  (random labels, to test the code
                                                 without seeing real results)
Needs: pip install pandas numpy scipy openpyxl
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import config as C

THRESHOLD = 50          # detection: a window scoring above its baseline level (50) is flagged
MIN_WINDOW_POSTS = 100  # sensitivity (c): events below this many event-window posts are left out
MIN_YES_FOR_MWU = 10    # Mann-Whitney U Yes vs No only with at least this many Yes events
DRY = "--dry-run" in sys.argv
SCORES = C.REDDIT_DIR / "scores"
OUT = C.REDDIT_DIR / ("results_dryrun" if DRY else "results")
LAB = C.REDDIT_DIR / "labelling"
os.makedirs(OUT, exist_ok=True)
lines = []


def log(msg=""):
    print(msg)
    lines.append(str(msg))


def p_fmt(p):
    return "n/a" if p is None or np.isnan(p) else (f"{p:.4f}" if p >= 0.0001 else "<0.0001")


# ---------------------------------------------------------------------------
# DeLong ROC-AUC (Sun and Xu 2014, fast version)
# ---------------------------------------------------------------------------
def _midrank(x):
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def delong(y, scores):
    """AUCs and their covariance for one or more score columns (paired)."""
    y = np.asarray(y).astype(bool)
    S = np.atleast_2d(np.asarray(scores, dtype=float))
    pos, neg = S[:, y], S[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    aucs, v01, v10 = [], [], []
    for k in range(S.shape[0]):
        tx, ty, tz = _midrank(pos[k]), _midrank(neg[k]), _midrank(np.r_[pos[k], neg[k]])
        aucs.append((tz[:m].sum() - m * (m + 1) / 2) / (m * n))
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    v01, v10 = np.array(v01), np.array(v10)
    cov = np.cov(v01) / m + np.cov(v10) / n
    return np.array(aucs), np.atleast_2d(cov)


def auc_ci(y, s):
    a, cov = delong(y, [s])
    se = np.sqrt(cov[0, 0])
    return a[0], a[0] - 1.96 * se, a[0] + 1.96 * se


def delong_test(y, s1, s2):
    a, cov = delong(y, [s1, s2])
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (a[1] - a[0]) / np.sqrt(var) if var > 0 else np.nan
    return a[0], a[1], z, 2 * stats.norm.sf(abs(z))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
ev = pd.read_csv(SCORES / "event_scores.csv")
daily = pd.read_csv(SCORES / "daily_components.csv")
cand = pd.read_csv(C.GDELT_DIR / "candidates.csv", usecols=["event_id", "confirmed"])
if DRY:
    rng = np.random.default_rng(1)
    cand["confirmed"] = np.where(rng.random(len(cand)) < 0.15, "yes", "no")
    log("*** DRY RUN: labels are RANDOM. These results mean nothing. ***")
lab = cand["confirmed"].astype(str).str.strip().str.lower()
if not DRY and not lab.isin(["yes", "no"]).all():
    print(f"`confirmed` must be yes/no for all {len(cand)} candidates "
          f"({(~lab.isin(['yes', 'no'])).sum()} are not). Fill it first, or use --dry-run.")
    sys.exit(1)
ev = ev.merge(cand.assign(yes=(lab == "yes").astype(int))[["event_id", "yes"]], on="event_id")
log(f"Events: {len(ev)}; Yes: {ev['yes'].sum()}; No: {(1 - ev['yes']).sum()}")

base_days = (daily["label"] == "baseline") & ~daily["day"].isin(C.BASELINE_EXCLUDE_DAYS)
win_days = daily["label"] == "event"


def window_vs_baseline(ws, we, eng_col="z_eng"):
    """Per event: mean daily composite z in the window and over the baseline."""
    d = daily.assign(comp=ws * daily["z_sent"] + we * daily[eng_col])
    w = d[win_days].groupby("event_id")["comp"].mean()
    b = d[base_days].groupby("event_id")["comp"].mean()
    return pd.DataFrame({"window": w, "baseline": b, "diff": w - b})


def h1(events, ws=C.W_SENTIMENT, we=C.W_ENGAGEMENT, eng_col="z_eng"):
    yes = events.loc[events["yes"] == 1, "event_id"]
    wb = window_vs_baseline(ws, we, eng_col).loc[yes]
    if len(wb) < 2:
        return dict(n=len(wb))
    w = stats.wilcoxon(wb["window"], wb["baseline"], alternative="two-sided")
    sign = stats.binomtest(int((wb["diff"] > 0).sum()), int((wb["diff"] != 0).sum()))
    return dict(n=len(wb), median_diff=wb["diff"].median(), n_positive=int((wb["diff"] > 0).sum()),
                wilcoxon_W=w.statistic, wilcoxon_p=w.pvalue, sign_p=sign.pvalue)


def detection(events, col):
    if events["yes"].nunique() < 2:          # AUC needs both Yes and No events
        return dict(auc=np.nan, auc_lo=np.nan, auc_hi=np.nan, precision=np.nan,
                    recall=np.nan, flagged=0)
    a, lo, hi = auc_ci(events["yes"], events[col])
    flag = events[col] > THRESHOLD
    tp = int((flag & (events["yes"] == 1)).sum())
    prec = tp / flag.sum() if flag.sum() else np.nan
    rec = tp / events["yes"].sum()
    out = dict(auc=a, auc_lo=lo, auc_hi=hi, precision=prec, recall=rec, flagged=int(flag.sum()))
    if events["yes"].sum() >= MIN_YES_FOR_MWU:
        u = stats.mannwhitneyu(events.loc[events["yes"] == 1, col],
                               events.loc[events["yes"] == 0, col], alternative="two-sided")
        out.update(mwu_U=u.statistic, mwu_p=u.pvalue)
    return out


def h3(events, comp_col, sent_col="score_sentiment_only"):
    if events["yes"].nunique() < 2:
        return dict(auc_sentiment_only=np.nan, auc_composite=np.nan, delong_z=np.nan, delong_p=np.nan)
    a_s, a_c, z, p = delong_test(events["yes"], events[sent_col], events[comp_col])
    return dict(auc_sentiment_only=a_s, auc_composite=a_c, delong_z=z, delong_p=p)


# ---------------------------------------------------------------------------
# H1
# ---------------------------------------------------------------------------
log("\n== H1: event window vs own baseline (Yes events) ==")
r = h1(ev)
log(f"n = {r['n']}; median difference (composite z) = {r.get('median_diff', np.nan):.3f}; "
    f"{r.get('n_positive')} of {r['n']} above baseline")
log(f"Wilcoxon signed-rank (two-sided): W = {r.get('wilcoxon_W')}, p = {p_fmt(r.get('wilcoxon_p'))}; "
    f"sign test p = {p_fmt(r.get('sign_p'))}")

loco = []
for company in sorted(ev["company"].unique()):
    rr = h1(ev[ev["company"] != company])
    loco.append(dict(left_out=company, **rr))
loco = pd.DataFrame(loco)
loco.to_csv(OUT / "h1_leave_one_company_out.csv", index=False)
log("Leave-one-company-out p-values: "
    + ", ".join(f"{a}: {p_fmt(p)}" for a, p in zip(loco["left_out"], loco.get("wilcoxon_p", []))))

wb = window_vs_baseline(C.W_SENTIMENT, C.W_ENGAGEMENT).join(ev.set_index("event_id")[["company", "yes"]])
per_co = wb[wb["yes"] == 1].groupby("company")["diff"].agg(["size", "mean", "median"]).reset_index()
per_co.columns = ["company", "yes_events", "mean_diff", "median_diff"]
per_co.to_csv(OUT / "h1_per_company.csv", index=False)
wb.reset_index().to_csv(OUT / "h1_event_differences.csv", index=False)
log("Per-company table saved (h1_per_company.csv).")

# post level: post scores on event-window days vs baseline days, Yes events
posts = pd.read_csv(SCORES / "post_scores.csv", usecols=["company", "id", "day", "post_score"])
cal = daily.loc[win_days | base_days, ["company", "event_id", "day", "label"]]
cal = cal[cal["event_id"].isin(ev.loc[ev["yes"] == 1, "event_id"])]
pp = posts.merge(cal, on=["company", "day"])
u = stats.mannwhitneyu(pp.loc[pp["label"] == "event", "post_score"],
                       pp.loc[pp["label"] == "baseline", "post_score"], alternative="two-sided")
log(f"Post level (Yes events): {int((pp['label'] == 'event').sum())} window posts vs "
    f"{int((pp['label'] == 'baseline').sum())} baseline posts; medians "
    f"{pp.loc[pp['label'] == 'event', 'post_score'].median():.1f} vs "
    f"{pp.loc[pp['label'] == 'baseline', 'post_score'].median():.1f}; "
    f"Mann-Whitney U = {u.statistic:.0f}, p = {p_fmt(u.pvalue)}")

# ---------------------------------------------------------------------------
# Detection and H3
# ---------------------------------------------------------------------------
log("\n== Detection test: composite score, Yes vs No (all candidates) ==")
d = detection(ev, "score_composite")
log(f"ROC-AUC = {d['auc']:.3f} (95% CI {d['auc_lo']:.3f}-{d['auc_hi']:.3f}); "
    f"threshold {THRESHOLD}: {d['flagged']} flagged, precision {d['precision']:.2f}, recall {d['recall']:.2f}")
log(f"Mann-Whitney U Yes vs No: U = {d.get('mwu_U', np.nan)}, p = {p_fmt(d.get('mwu_p'))}"
    if "mwu_U" in d else f"Mann-Whitney U skipped: fewer than {MIN_YES_FOR_MWU} Yes events")

log("\n== H3: sentiment-only vs composite AUC (paired DeLong) ==")
h = h3(ev, "score_composite")
log(f"AUC sentiment-only = {h['auc_sentiment_only']:.3f}; composite = {h['auc_composite']:.3f}; "
    f"z = {h['delong_z']:.2f}, p = {p_fmt(h['delong_p'])}")

# ---------------------------------------------------------------------------
# Sensitivity
# ---------------------------------------------------------------------------
log("\n== Sensitivity ==")
sens = []
for ws, we in C.SENSITIVITY_WEIGHTS:
    col = f"score_composite_{ws}_{we}"
    sens.append(dict(version=f"weights {ws}/{we}", **h1(ev, ws, we),
                     **detection(ev, col), **h3(ev, col)))
ok = ev[~ev["archive_gap"].astype(bool)]
sens.append(dict(version=f"post score in engagement ({len(ok)} events)",
                 **h1(ok, eng_col="z_eng_sens"),
                 **detection(ok, "score_composite_with_post_score"),
                 **h3(ok, "score_composite_with_post_score")))
big = ev[ev["window_posts"] >= MIN_WINDOW_POSTS]
sens.append(dict(version=f"without events < {MIN_WINDOW_POSTS} window posts ({len(big)} events)",
                 **h1(big), **detection(big, "score_composite"), **h3(big, "score_composite")))
sens = pd.DataFrame(sens)
sens.to_csv(OUT / "sensitivity.csv", index=False)
for _, s in sens.iterrows():
    log(f"{s['version']}: H1 n={s['n']}, p={p_fmt(s.get('wilcoxon_p'))}; AUC={s['auc']:.3f}; "
        f"H3 {s['auc_sentiment_only']:.3f} vs {s['auc_composite']:.3f}, p={p_fmt(s['delong_p'])}")

pd.DataFrame([dict(test="H1", **r), dict(test="detection", **d), dict(test="H3", **h)]).to_csv(
    OUT / "main_results.csv", index=False)

# ---------------------------------------------------------------------------
# H2
# ---------------------------------------------------------------------------
log("\n== H2: annotators ==")
LEVEL = {"low": 1, "medium": 2, "high": 3}
f1, f2 = LAB / "h2_annotator1.xlsx", LAB / "h2_annotator2.xlsx"
if f1.exists() and f2.exists():
    a1 = pd.read_excel(f1, sheet_name="Label")[["item", "label"]]
    a2 = pd.read_excel(f2, sheet_name="Label")[["item", "label"]]
    a = a1.merge(a2, on="item", suffixes=("_1", "_2"))
    for c in ("label_1", "label_2"):
        a[c] = a[c].astype(str).str.strip().str.lower().where(lambda s: s.isin(LEVEL))
    both = a.dropna()
    if len(both):
        po = (both["label_1"] == both["label_2"]).mean()
        p1, p2 = both["label_1"].value_counts(normalize=True), both["label_2"].value_counts(normalize=True)
        pe = sum(p1.get(k, 0) * p2.get(k, 0) for k in LEVEL)
        kappa = (po - pe) / (1 - pe) if pe < 1 else np.nan
        log(f"Items labelled by both: {len(both)}; agreement {po:.1%}; Cohen's kappa = {kappa:.3f}")
        dis = both[both["label_1"] != both["label_2"]]
        dis.to_csv(LAB / "h2_disagreements.csv", index=False)
        log(f"{len(dis)} disagreements written to labelling/h2_disagreements.csv for resolution")
    cons_path = LAB / "h2_consensus.csv"
    recon_path = LAB / "h2_reconciliation.xlsx"
    cons = None
    if cons_path.exists():
        cons = pd.read_csv(cons_path)        # columns: item, consensus
    elif recon_path.exists():                # consensus column of the reconciliation sheet
        cons = pd.read_excel(recon_path, usecols=["item", "consensus"])
        n_open = (~cons["consensus"].astype(str).str.strip().str.lower().isin(LEVEL)).sum()
        if n_open:
            log(f"h2_reconciliation.xlsx: {n_open} items still without a consensus label "
                f"(excluded from the Spearman correlation).")
    if cons is not None:
        key = pd.read_csv(LAB / "h2_sample_key.csv")
        k = key.merge(cons, on="item")
        k["level"] = k["consensus"].astype(str).str.strip().str.lower().map(LEVEL)
        k = k.dropna(subset=["level"])
        rho, p = stats.spearmanr(k["post_score"], k["level"])
        log(f"Spearman (post score vs consensus label): rho = {rho:.3f}, p = {p_fmt(p)}, n = {len(k)}")
    else:
        log("Consensus labels not available yet (labelling/h2_reconciliation.xlsx): Spearman skipped.")
else:
    log("Annotator files not found: H2 skipped.")

(OUT / "results_log.txt").write_text("\n".join(lines), encoding="utf-8")
print(f"\nSaved to {OUT}")
