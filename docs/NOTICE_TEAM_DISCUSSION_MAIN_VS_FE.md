# Notice for Team Discussion: `main` vs `origin/FE` Reconciliation (Item 4)

> **STATUS: NOT MODIFIED ON THIS BRANCH**  
> All items below belong to Modules 1 & 3 / repo-level synchronization and are **left untouched** for team alignment before merging into `main` for final submission.

---

## Branch & Rubric Alignment Map

![Notice — main vs origin/FE Gaps](figs/04_notice_main_vs_fe_gaps.png)

---

## Quick Decision Checklist for Team Sync

| # | Discussion Point | Suggested Owner | Blocking Module 5? | Required for Rubric? |
|---|---|---|---|---|
| **1** | Standardize repo on `origin/FE` v2 synthetic design, and restore updated `Module_1` + `Module_3` notebooks when merging `FE → main` | Long + Hùng Anh | No | **Yes** (End-to-end Modules 1–4 in repo) |
| **2** | Update `Data_Dictionary.md` from v1 (6 continuous cols) → v2 (5 categorical cols matching `synthetic_data.md`) | Long + Hùng Anh | No | **Yes** (*"complete data dictionary"*) |
| **3** | Commit the Python script/notebook that generates `data_synthetic.csv` into GitHub (currently only `synthetic_data.md` + Drive link) | Hùng Anh | No | **Yes** (*"all code authored by team members"*) |
| **4** | Decide on `inc_scale = 0.25` (`consistent` input uses `oldbalanceOrg`/`newbalanceOrig`): set `inc_scale = 0` if regenerating, or explicitly disclose in Module 8 report | Hùng Anh + Team | No | Optional (strengthens leakage defense) |

---

## Why We Left This Untouched Now

1. **Non-blocking:** `data_ready/` is already built directly from `origin/FE`'s `data_synthetic.csv` so Module 5–8 development can proceed immediately without overwriting teammates' Modules 1 & 3 work.
2. **Ownership clarity:** Rebuilding synthetic data or editing Module 1/3 notebooks affects everyone's upstream deliverables and should be agreed upon together before merging into `main`.
