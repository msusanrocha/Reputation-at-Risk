# NVIDIA 2026 out-of-sample check

An attempt to apply the same event rule to NVIDIA around the 2026 leadership scandal (October–November 2026), as a descriptive case outside the study period. It was dropped because GDELT coverage breaks down from mid-September 2026:

- **Missing days:** 27 of the 192 requested days (June–December 2026) return no data point, which for a query as broad as "Nvidia" is not plausible.
- **Total monitored volume collapses:** GDELT's daily total of monitored articles (`norm`, independent of the query) falls from 105,000–167,000 on weekdays in June–September to a few thousand in late October and November (monthly median: July 153,333, October 76,893, November 21,325, December 5,736).
- **The rule cannot run:** the 28-day trailing z-score needs 28 consecutive days of data, which never occur after 14 September.

`gdelt/raw/` holds the unchanged GDELT replies, including a separate request for 15 October–16 November (`*_volraw_check.json`), which returned the same values and the same missing days, so the gaps are not a truncated reply. `config.py` is the configuration used: the main study's settings, restricted to NVIDIA and to 1 July–9 December 2026. To rerun, copy `Scripts/` to `Scripts_nvidia2026/` and replace its `config.py` with this one.
