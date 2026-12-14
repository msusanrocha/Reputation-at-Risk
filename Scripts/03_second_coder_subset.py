"""
03_second_coder_subset.py

Draws the random subset of candidate events for the second coder and
prepares their coding file.

Design (see Event Coding Codebook, "Second coder"):
- 20 of the 86 candidate events (23%).
- Stratified by the first coder's code (coder1), with Yes events
  oversampled: 6 Yes + 14 No. A simple random sample would contain only
  about 3 Yes events (15% of 86), which makes Cohen's kappa unstable.
- Fixed random seed, so the draw can be reproduced exactly.
- The second coder only sees event_id, company, onset and headlines,
  never the first coder's codes.

Input:  data/gdelt/candidates_coding.xlsx  (first coder's file)
Output: data/gdelt/second_coder_subset_ids.csv  (record of the draw)
        data/gdelt/second_coder.xlsx            (file for the second coder)
"""

from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

SEED = 20261118   # fixed seed for reproducibility
N_YES = 6         # Yes events in the subset
N_NO = 14         # No events in the subset

DATA = Path(__file__).resolve().parent.parent / "data" / "gdelt"

# --- 1. Load the first coder's codes -------------------------------------
df = pd.read_excel(DATA / "candidates_coding.xlsx", sheet_name="candidates",
                   dtype=str).fillna("")
assert df["coder1"].isin(["yes", "no"]).all(), "coder1 must be complete"

# --- 2. Stratified random draw -------------------------------------------
yes = df[df["coder1"] == "yes"].sample(n=N_YES, random_state=SEED)
no = df[df["coder1"] == "no"].sample(n=N_NO, random_state=SEED)

# Shuffle the combined subset so Yes and No events are mixed in the file
subset = pd.concat([yes, no]).sample(frac=1, random_state=SEED)

# Record which events were drawn (kept by the first coder, not shared)
subset[["event_id"]].to_csv(DATA / "second_coder_subset_ids.csv", index=False)

# --- 3. Build the second coder's file ------------------------------------
# Only the four columns allowed by the codebook, plus an empty coder2 column.
out = subset[["event_id", "company", "onset", "headlines"]].copy()
out["headlines"] = out["headlines"].str.replace(" | ", "\n", regex=False)

wb = Workbook()
ws = wb.active
ws.title = "coding"
cols = ["event_id", "company", "onset", "headlines", "coder2"]
ws.append(cols)
for row in out.itertuples(index=False):
    ws.append(list(row) + [""])

# Layout: readable headlines, frozen header, input column shaded
widths = {"A": 11, "B": 11, "C": 12, "D": 95, "E": 10}
for col, w in widths.items():
    ws.column_dimensions[col].width = w
for cell in ws[1]:
    cell.font = Font(bold=True)
for r in range(2, ws.max_row + 1):
    for c in range(1, 6):
        ws.cell(r, c).alignment = Alignment(wrap_text=True, vertical="top")
    ws.cell(r, 3).number_format = "@"          # keep onset as YYYY-MM-DD text
    ws.cell(r, 5).fill = PatternFill("solid", fgColor="FFF8E1")
ws.freeze_panes = "A2"

# coder2 accepts only yes / no
dv = DataValidation(type="list", formula1='"yes,no"', allow_blank=True,
                    showErrorMessage=True, error="Enter yes or no")
ws.add_data_validation(dv)
dv.add(f"E2:E{ws.max_row}")

wb.save(DATA / "second_coder.xlsx")
print(f"Drew {len(subset)} events (seed {SEED}): "
      f"{N_YES} Yes, {N_NO} No -> second_coder.xlsx")
