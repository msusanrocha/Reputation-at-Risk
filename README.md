# Reputation at Risk

Code and results for the MSc thesis **"Reputation at Risk: Detecting Reputational Threats to Technology Companies through Reddit Sentiment and Engagement"** (Madalena Rocha, MSc in Business Analytics, Nova School of Business and Economics, 2026–27; advisor: Nuno André da Silva).

The full thesis is in [`docs/2026-27_Fall_72541_Madalena Rocha.pdf`](docs/2026-27_Fall_72541_Madalena%20Rocha.pdf).

The code is licensed under MIT. The thesis (docs/) is © Madalena Susan Rocha, all rights reserved.

## Summary

The thesis tests whether a composite score of sentiment and engagement from Reddit can identify negative shifts in technology companies' public reputation. A 0–100 risk score was built for seven companies (Apple, Google, Meta, Microsoft, NVIDIA, Samsung, Tesla) from 2023 to 2025, combining RoBERTa sentiment with engagement normalized by subreddit size. It was tested against 86 news-coverage spikes from GDELT, 12 of which were manually confirmed as negative reputational events, and against human judgment of 200 posts.

| Hypothesis | Test | Result |
|---|---|---|
| H1: score higher in event window than baseline | Wilcoxon signed-rank, n = 12 | Not supported (p = 0.176) |
| H2: score agrees with human annotators | Spearman, n = 200 | Supported (ρ = 0.43) |
| H3: engagement improves on sentiment alone | Paired DeLong, 86 candidates | Not supported (AUC 0.60 vs 0.63, p = 0.576) |

## Repository structure

```
Scripts/              pipeline, run in numbered order from the repository root
docs/                 thesis, event coding codebook, H2 annotation guide
results/              test results (CSV, results_log.txt)
results/figures/      thesis figures and tables.xlsx
nvidia_2026_check/    GDELT check for a 2026 out-of-sample case (see its README)
```

## Pipeline

All settings are in `Scripts/config.py`.

| Step | Script | What it does |
|---|---|---|
| 1 | `01_gdelt_events.py` | Downloads GDELT DOC 2.0 coverage, applies the event rule (z ≥ 3, rising negative share), adds headlines for coding |
| 2 | `02_reddit_collect.py` | Collects Reddit posts and comments from the Arctic Shift API, labels event and baseline days, pseudonymizes usernames |
| 2a | `02a_dumps_to_raw.py` | Fills the remaining raw data from per-subreddit dumps |
| 3 | `03_second_coder_subset.py`, `03b_fill_confirmed.py` | Draws the second-coder subset; fills the final Yes/No labels |
| 4 | `04_clean.py` | Removes bots and non-English texts |
| 5 | `05_sentiment_sample.py` | Draws the sentiment validation sample |
| 6 | `06_export_for_sentiment.py`, `kaggle_sentiment.py` | Runs RoBERTa (`cardiffnlp/twitter-roberta-base-sentiment-latest`) on a GPU |
| 7 | `07_check_dump_vs_api.py` | Compares the dumps with the API data |
| 8 | `08_risk_score.py` | Builds daily components and event- and post-level scores |
| 9 | `09_h2_sample.py` | Draws the H2 annotation sample |
| 10 | `10_analysis.py` | Hypothesis tests and sensitivity analyses (`--dry-run` uses random labels) |
| 11 | `11_figures_tables.py` | Figures and tables (`--new-only` for the data-flow and timeline figures) |

Install the requirements with `pip install -r requirements.txt`. Pseudonymization needs a `salt.txt` file in the repository root (any long random text), which is not included.

## Data

Raw and processed data are not included, because they contain Reddit text and are large. They can be rebuilt with the scripts from:

- **GDELT DOC 2.0 API**: https://api.gdeltproject.org/api/v2/doc/doc
- **Arctic Shift** (Heitmann, n.d.): https://github.com/ArthurHeitmann/arctic_shift
- **Watchful1, "Subreddit comments/submissions 2005-06 to 2025-12"**, Academic Torrents, infohash `3e3f64dee22dc304cdd2546254ca1f8e8ae542b4` (no longer publicly listed)

Manual event coding and H2 annotation follow the documents in `docs/`.
