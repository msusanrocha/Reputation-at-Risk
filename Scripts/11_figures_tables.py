"""Step 11: figures and results tables for the thesis (run after 10_analysis.py).

Figures (PNG, 300 dpi, Times New Roman, for Word) in data/reddit/figures/:
  fig1_score_over_time.png   mean daily composite z by day relative to onset,
                             Yes vs No events, with 95% CI bands; event window shaded
  fig2_event_vs_baseline.png window-minus-baseline difference per Yes event (H1)
  fig3_roc.png               ROC curves, composite vs sentiment-only (detection, H3)
  figA1_yes_events.png       appendix: daily composite z for each Yes event
  fig_data_flow.png          data sources and data flow, from GDELT and Reddit to the tests
  fig_event_timeline.png     the 86 candidate events over the study period, per company,
                             confirmed events highlighted
Tables (one Excel file, one sheet per table, title in row 1) in
data/reddit/figures/tables.xlsx:
  Table 1  Candidate and confirmed events per company
  Table 2  Reddit data per company after cleaning
  Table 3  H1: event window vs baseline (main test and leave-one-company-out)
  Table 4  Detection test and H3
  Table 5  Sensitivity analyses
  Table 6  H2: annotator agreement and correlation with the score (if available)
  Table A1 Per-event scores and counts (86 candidates)
  Table A2 Per-company window-minus-baseline differences (Yes events)
Figure captions and table titles still need numbering in the thesis order.

Run:  python Scripts/11_figures_tables.py            (after 10_analysis.py)
      python Scripts/11_figures_tables.py --dry-run  (random labels, like 10_analysis.py)
      python Scripts/11_figures_tables.py --new-only (only the data-flow and timeline figures)
Needs: pip install pandas numpy matplotlib openpyxl
"""

import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C

DRY = "--dry-run" in sys.argv
NEW_ONLY = "--new-only" in sys.argv   # only the data-flow and event-timeline figures
SCORES = C.REDDIT_DIR / "scores"
RES = C.REDDIT_DIR / ("results_dryrun" if DRY else "results")
OUT = C.REDDIT_DIR / ("figures_dryrun" if DRY else "figures")
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE = "#2a78d6", "#eb6834"      # validated pair (colour-blind safe)
INK, MUTED, GRID = "#222222", "#6b6a66", "#e6e5e1"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})

# ---------------------------------------------------------------------------
# Data and labels (same rule as 10_analysis.py)
# ---------------------------------------------------------------------------
ev = pd.read_csv(SCORES / "event_scores.csv")
daily = pd.read_csv(SCORES / "daily_components.csv")
cand = pd.read_csv(C.GDELT_DIR / "candidates.csv", usecols=["event_id", "confirmed"])
if DRY:
    rng = np.random.default_rng(1)
    cand["confirmed"] = np.where(rng.random(len(cand)) < 0.15, "yes", "no")
    print("*** DRY RUN: labels are RANDOM. ***")
lab = cand["confirmed"].astype(str).str.strip().str.lower()
if not DRY and not lab.isin(["yes", "no"]).all():
    sys.exit("`confirmed` must be filled for all candidates first (or use --dry-run).")
ev = ev.merge(cand.assign(yes=(lab == "yes").astype(int))[["event_id", "yes"]], on="event_id")
daily = daily.merge(ev[["event_id", "yes"]], on="event_id")
daily = daily[~((daily["label"] == "baseline") & daily["day"].isin(C.BASELINE_EXCLUDE_DAYS))]
daily["comp"] = C.W_SENTIMENT * daily["z_sent"] + C.W_ENGAGEMENT * daily["z_eng"]

# ---------------------------------------------------------------------------
# Data-flow figure: sources, steps and tests (numbers read from the data files)
# ---------------------------------------------------------------------------
from matplotlib.patches import FancyBboxPatch

n_cand, n_yes = len(ev), int(ev["yes"].sum())
clean_log = pd.read_csv(C.REDDIT_DIR / "clean" / "cleaning_log.csv")
n_posts = int(clean_log.loc[clean_log["kind"] == "posts", "rows_out"].sum())
n_comms = int(clean_log.loc[clean_log["kind"] == "comments", "rows_out"].sum())
rec = pd.read_excel(C.GDELT_DIR / "coding_reconciliation.xlsx")       # second-coder subset
c1 = rec["coder1"].str.strip().str.lower(); c2 = rec["coder2"].str.strip().str.lower()
po = (c1 == c2).mean()
pe = (c1 == "yes").mean() * (c2 == "yes").mean() + (c1 == "no").mean() * (c2 == "no").mean()
kappa = (po - pe) / (1 - pe)
log_txt = (RES / "results_log.txt").read_text(encoding="utf-8") if (RES / "results_log.txt").exists() else ""
m_h2 = re.search(r"Items labelled by both: (\d+)", log_txt)
n_h2 = m_h2.group(1) if m_h2 else "200"

fig, ax = plt.subplots(figsize=(6.3, 4.0))
ax.set_xlim(0, 10); ax.set_ylim(0, 6.9); ax.axis("off")
W, H, XL, XR = 3.9, 0.95, 2.1, 7.9                                  # box width/height, column centres

def box(x, y, w, h, title, body, colour):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor="white", edgecolor=colour, linewidth=1.3))
    ax.text(x, y + h / 2 - 0.13, title, ha="center", va="top", fontsize=8, fontweight="bold", color=INK)
    ax.text(x, y + h / 2 - 0.42, body, ha="center", va="top", fontsize=7.3, color=INK, linespacing=1.35)

def arrow(x0, y0, x1, y1, dashed=False):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, linewidth=1.1, shrinkA=0, shrinkB=0,
                                linestyle="--" if dashed else "-"))

ax.text(XL, 6.85, "Event selection (news)", ha="center", va="top", fontsize=8.5, color=BLUE, fontweight="bold")
ax.text(XR, 6.85, "Outcome data (Reddit)", ha="center", va="top", fontsize=8.5, color=ORANGE, fontweight="bold")
box(XL, 5.9, W, H, "GDELT DOC 2.0 API", "Daily news coverage, 7 companies,\nJanuary 2023 to December 2025", BLUE)
box(XL, 4.5, W, H, "Event rule (Section 3.2)", f"Coverage z \u2265 3, negative share above mean\n\u2192 {n_cand} candidate events", BLUE)
box(XL, 3.1, W, H, "Manual coding (Sections 3.3\u20133.4)",
    f"Codebook; second coder on 20 (\u03ba = {kappa:.2f})\n\u2192 {n_yes} confirmed, {n_cand - n_yes} other candidates", BLUE)
box(XR, 5.9, W, H, "Reddit archives (Section 3.5)", "Arctic Shift API and data dumps;\nr/technology and 7 company subreddits", ORANGE)
box(XR, 4.5, W, H, "Cleaning (Appendix D)", f"Bots and non-English texts removed\n\u2192 {n_posts:,} posts, {n_comms:,} comments", ORANGE)
box(XR, 3.1, W, H, "Risk score (Sections 3.6\u20133.7)", "RoBERTa sentiment and engagement against\neach event\u2019s own baseline \u2192 0\u2013100", ORANGE)
box(5.0, 0.85, 9.7, 1.25, "Hypothesis tests (Section 3.8)",
    f"H1: confirmed events vs own baseline (n = {n_yes})\nDetection and H3: confirmed vs other candidates (n = {n_cand})\n"
    f"H2: post-level score vs two annotators (n = {n_h2} posts)", INK)
for x in (XL, XR):
    arrow(x, 5.9 - H / 2, x, 4.5 + H / 2); arrow(x, 4.5 - H / 2, x, 3.1 + H / 2); arrow(x, 3.1 - H / 2, x, 0.85 + 1.25 / 2)
arrow(XL + W / 2, 4.65, XR - W / 2, 5.75, dashed=True)
ax.text(5.0, 4.62, "days \u221260 to +7 of\nevery candidate", ha="center", va="top", fontsize=7, color=MUTED, style="italic")
ax.text(XL + 0.08, 2.05, "labels joined only at\nthe analysis stage", ha="left", va="center", fontsize=7, color=MUTED, style="italic")
fig.savefig(OUT / "fig_data_flow.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Event timeline: candidate events per company over the study period
# ---------------------------------------------------------------------------
tl = ev[["event_id", "company", "event_onset", "yes"]].copy()
tl["event_onset"] = pd.to_datetime(tl["event_onset"])
companies = sorted(tl["company"].unique(), reverse=True)            # Apple at the top
ypos = {c: i for i, c in enumerate(companies)}
fig, ax = plt.subplots(figsize=(6.3, 2.7))
other, conf = tl[tl["yes"] == 0], tl[tl["yes"] == 1]
ax.scatter(other["event_onset"], other["company"].map(ypos), s=22, facecolor="white", edgecolor=MUTED,
           linewidth=1, zorder=3, label=f"Other candidates (n = {len(other)})")
ax.scatter(conf["event_onset"], conf["company"].map(ypos), s=46, color=BLUE, edgecolor="white",
           linewidth=1, zorder=4, label=f"Confirmed events (n = {len(conf)})")
conf = conf.sort_values(["company", "event_onset"]).reset_index(drop=True)
gap = conf.groupby("company")["event_onset"].diff().dt.days               # days since previous label
nxt = conf.groupby("company")["event_onset"].diff(-1).dt.days.abs()       # days to next label
for i, r in conf.iterrows():                                        # short label: event number
    ha = "left" if gap[i] < 45 else ("right" if nxt[i] < 45 else "center")   # keep close labels apart
    ax.text(r["event_onset"], ypos[r["company"]] + 0.28, r["event_id"].split("_")[1],
            ha=ha, va="bottom", fontsize=7, color=BLUE)
ax.set_yticks(range(len(companies)), companies)
ax.set_ylim(-0.6, len(companies) - 0.2)
ax.set_xlim(pd.Timestamp(C.STUDY_START), pd.Timestamp(C.STUDY_END))
ax.grid(axis="y", visible=False)
ax.set_xlabel("News-spike onset (day 0)")
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
fig.savefig(OUT / "fig_event_timeline.png")
plt.close(fig)
if NEW_ONLY:
    print(f"Saved fig_data_flow.png and fig_event_timeline.png to {OUT}")
    sys.exit()

# ---------------------------------------------------------------------------
# Figure 1: mean daily composite z by relative day, Yes vs No
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.3, 3.2))
for flag, colour, name in [(1, BLUE, "Confirmed events (Yes)"), (0, ORANGE, "Other candidates (No)")]:
    g = daily[daily["yes"] == flag].groupby("rel_day")["comp"]
    full = range(C.BASELINE_WINDOW[0], C.EVENT_WINDOW[1] + 1)      # NaN for the unused days -14..-2,
    m = g.mean().reindex(full)                                   # so the line breaks there
    se = (g.std() / np.sqrt(g.count())).reindex(full)
    ax.fill_between(m.index, m - 1.96 * se, m + 1.96 * se, color=colour, alpha=0.15, linewidth=0)
    ax.plot(m.index, m, color=colour, linewidth=2, label=f"{name}, n = {daily.loc[daily['yes'] == flag, 'event_id'].nunique()}")
ax.axvspan(C.EVENT_WINDOW[0] - 0.5, C.EVENT_WINDOW[1] + 0.5, color=GRID, alpha=0.6, linewidth=0)
ax.axhline(0, color=MUTED, linewidth=0.8)
ax.text(C.EVENT_WINDOW[0], ax.get_ylim()[1], " event window", va="top", ha="left", color=MUTED, fontsize=9)
ax.text(C.BASELINE_WINDOW[0], ax.get_ylim()[1], "baseline", va="top", ha="left", color=MUTED, fontsize=9)
ax.set_xlabel("Day relative to news-spike onset (baseline: days -60 to -15)")
ax.set_ylabel("Mean daily composite z")
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2)
fig.savefig(OUT / "fig1_score_over_time.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 2: window-minus-baseline difference per Yes event (H1)
# ---------------------------------------------------------------------------
diffs = pd.read_csv(RES / "h1_event_differences.csv")
diffs = diffs[diffs["yes"] == 1].sort_values("diff")
fig, ax = plt.subplots(figsize=(6.3, 0.28 * len(diffs) + 1.0))
y = np.arange(len(diffs))
ax.hlines(y, 0, diffs["diff"], color=GRID, linewidth=2)
ax.scatter(diffs["diff"], y, s=40, color=BLUE, zorder=3, edgecolor="white", linewidth=1.5)
ax.axvline(0, color=MUTED, linewidth=0.8)
ax.set_yticks(y, diffs["event_id"])
ax.set_xlabel("Event window minus baseline, mean daily composite z")
ax.grid(axis="y", visible=False)
fig.savefig(OUT / "fig2_event_vs_baseline.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 3: ROC curves, composite vs sentiment-only
# ---------------------------------------------------------------------------
def roc(yv, s):
    order = np.argsort(-s)
    yv = np.asarray(yv)[order]
    tpr = np.r_[0, np.cumsum(yv) / yv.sum()]
    fpr = np.r_[0, np.cumsum(1 - yv) / (1 - yv).sum()]
    return fpr, tpr, np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr)

fig, ax = plt.subplots(figsize=(3.8, 3.6))
ax.plot([0, 1], [0, 1], color=MUTED, linewidth=0.8, linestyle="--")
for col, colour, name in [("score_composite", BLUE, "Composite"),
                          ("score_sentiment_only", ORANGE, "Sentiment only")]:
    f, t, a = roc(ev["yes"].to_numpy(), ev[col].to_numpy())
    ax.plot(f, t, color=colour, linewidth=2, label=f"{name} (AUC = {a:.2f})", drawstyle="steps-post")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_aspect("equal")
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.18))
fig.savefig(OUT / "fig3_roc.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure A1: daily composite z for each Yes event (appendix)
# ---------------------------------------------------------------------------
yes_ids = ev.loc[ev["yes"] == 1].sort_values(["company", "event_onset"])["event_id"].tolist()
if yes_ids:
    cols = 4
    rows = int(np.ceil(len(yes_ids) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.3, 1.5 * rows + 0.4), sharex=True, sharey=True)
    for ax, eid in zip(np.ravel(axes), yes_ids):
        g = (daily[daily["event_id"] == eid].set_index("rel_day")["comp"]
             .reindex(range(C.BASELINE_WINDOW[0], C.EVENT_WINDOW[1] + 1)).reset_index())
        ax.axvspan(C.EVENT_WINDOW[0] - 0.5, C.EVENT_WINDOW[1] + 0.5, color=GRID, alpha=0.6, linewidth=0)
        ax.axhline(0, color=MUTED, linewidth=0.6)
        ax.plot(g["rel_day"], g["comp"], color=BLUE, linewidth=1.2)
        ax.set_title(eid, fontsize=9)
    for ax in np.ravel(axes)[len(yes_ids):]:
        ax.set_visible(False)
    fig.supxlabel("Day relative to onset", fontsize=9)
    fig.supylabel("Daily composite z", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "figA1_yes_events.png")
    plt.close(fig)

# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def rnd(df, n=3):
    return df.apply(lambda c: c.round(n) if c.dtype.kind == "f" else c)

tables = {}
t1 = ev.groupby("company").agg(candidates=("event_id", "size"), confirmed_yes=("yes", "sum")).reset_index()
t1.loc[len(t1)] = ["Total", t1["candidates"].sum(), t1["confirmed_yes"].sum()]
tables["Table 1"] = ("Candidate and confirmed events per company", t1)

log = pd.read_csv(C.REDDIT_DIR / "clean" / "cleaning_log.csv")
t2 = log.pivot_table(index="company", columns="kind", values="rows_out", aggfunc="sum").reset_index()
t2.columns.name = None
t2 = t2.rename(columns={"posts": "posts_after_cleaning", "comments": "comments_after_cleaning"})
tables["Table 2"] = ("Reddit data per company after cleaning", t2)

main = pd.read_csv(RES / "main_results.csv")
loco = pd.read_csv(RES / "h1_leave_one_company_out.csv")
h1_cols = [c for c in ["n", "median_diff", "n_positive", "wilcoxon_W", "wilcoxon_p", "sign_p"] if c in main]
t3 = pd.concat([main.loc[main["test"] == "H1", h1_cols].assign(sample="All Yes events"),
                loco.assign(sample="Without " + loco["left_out"])[[c for c in h1_cols if c in loco] + ["sample"]]])
tables["Table 3"] = ("H1: event window vs own baseline (Wilcoxon signed-rank, two-sided)",
                     rnd(t3[["sample"] + h1_cols]))

det = main[main["test"] == "detection"].dropna(axis=1, how="all")
h3r = main[main["test"] == "H3"].dropna(axis=1, how="all")
t4 = pd.concat([det.assign(test="Detection: composite score, Yes vs No"),
                h3r.assign(test="H3: sentiment-only vs composite (DeLong)")])
tables["Table 4"] = ("Detection test and H3 on all candidates", rnd(t4.dropna(axis=1, how="all")))

sens = pd.read_csv(RES / "sensitivity.csv")
keep = [c for c in ["version", "n", "wilcoxon_p", "auc", "auc_lo", "auc_hi", "precision", "recall",
                    "auc_sentiment_only", "auc_composite", "delong_p"] if c in sens]
tables["Table 5"] = ("Sensitivity analyses", rnd(sens[keep]))

res_log = (RES / "results_log.txt").read_text(encoding="utf-8") if (RES / "results_log.txt").exists() else ""
h2 = {}
m = re.search(r"Items labelled by both: (\d+); agreement ([\d.]+)%; Cohen's kappa = ([-\d.]+)", res_log)
if m:
    h2.update(items_both=int(m.group(1)), agreement_pct=float(m.group(2)), cohens_kappa=float(m.group(3)))
m = re.search(r"rho = ([-\d.]+), p = ([<\d.]+), n = (\d+)", res_log)
if m:
    h2.update(spearman_rho=float(m.group(1)), spearman_p=m.group(2), n_consensus=int(m.group(3)))
if h2:
    tables["Table 6"] = ("H2: annotator agreement and correlation with the post score", pd.DataFrame([h2]))

ta1 = ev[["event_id", "company", "event_onset", "yes", "window_posts", "window_comments",
          "baseline_days", "score_composite", "score_sentiment_only", "archive_gap"]].copy()
ta1["yes"] = ta1["yes"].map({1: "Yes", 0: "No"})
tables["Table A1"] = ("Per-event scores and counts (all candidates)", rnd(ta1.sort_values(["company", "event_onset"]), 1))
tables["Table A2"] = ("Per-company window-minus-baseline differences (Yes events)",
                      rnd(pd.read_csv(RES / "h1_per_company.csv")))

with pd.ExcelWriter(OUT / "tables.xlsx", engine="openpyxl") as xw:
    for sheet, (title, df) in tables.items():
        df.to_excel(xw, sheet_name=sheet, startrow=2, index=False)
        ws = xw.sheets[sheet]
        ws.cell(1, 1, f"{sheet}. {title}")
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 16
print(f"Saved figures and tables.xlsx to {OUT}")
