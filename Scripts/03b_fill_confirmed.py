"""Step 3b: fill the final Yes/No label (`confirmed`) for all candidate events.

Rule: the reconciled code for the double-coded events (coding_reconciliation.xlsx,
column agreed_code), and coder1's code for every other event
(candidates_coding.xlsx). candidates.csv is backed up first; only its
`confirmed` column changes.

Run:  python Scripts/03b_fill_confirmed.py
"""

import shutil
from datetime import date

import pandas as pd

import config as C

G = C.GDELT_DIR
cand_path = G / "candidates.csv"
cand = pd.read_csv(cand_path)
coder1 = pd.read_excel(G / "candidates_coding.xlsx", usecols=["event_id", "coder1"])
recon = pd.read_excel(G / "coding_reconciliation.xlsx", usecols=["event_id", "agreed_code"])

norm = lambda s: s.astype(str).str.strip().str.lower()
codes = dict(zip(coder1["event_id"], norm(coder1["coder1"])))
recon["agreed_code"] = norm(recon["agreed_code"])
bad = recon[~recon["agreed_code"].isin(["yes", "no"])]
if len(bad):
    raise SystemExit(f"agreed_code is not yes/no for: {', '.join(bad['event_id'])}")
codes.update(dict(zip(recon["event_id"], recon["agreed_code"])))

cand["confirmed"] = cand["event_id"].map(codes)
missing = cand.loc[~cand["confirmed"].isin(["yes", "no"]), "event_id"].tolist()
if missing:
    raise SystemExit(f"No yes/no code for: {', '.join(missing)}")

backup = G / f"candidates_backup_{date.today()}_before_confirmed.csv"
shutil.copy(cand_path, backup)
cand.to_csv(cand_path, index=False)
changed = recon.merge(coder1.assign(coder1=norm(coder1["coder1"])), on="event_id")
changed = changed[changed["agreed_code"] != changed["coder1"]]
print(f"Backup: {backup.name}")
print(f"confirmed filled for {len(cand)} events: {(cand['confirmed'] == 'yes').sum()} Yes, "
      f"{(cand['confirmed'] == 'no').sum()} No")
print(f"Changed from coder1 after reconciliation: "
      + (", ".join(f"{e} ({a} -> {b})" for e, a, b in
                   zip(changed['event_id'], changed['coder1'], changed['agreed_code'])) or "none"))
print(cand.groupby("company")["confirmed"].apply(lambda s: (s == "yes").sum()).to_string())
