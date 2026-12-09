# NL2SH Dataset Cleaning & Rebalancing Report (v2.1)

**Date:** 2026-12-09  
**Pipeline Script:** [`Scripts/prepare_alfa_dataset.py`](file:///C:/Users/LENOVO/OneDrive/Desktop/NL2SH/Scripts/prepare_alfa_dataset.py)  
**Source Dataset:** `westenfelder/NL2SH-ALFA` (`data/raw/alfa_train.csv`, 40,639 raw rows; `data/raw/alfa_test.csv`, 300 holdout rows preserved unchanged)  
**Random Seed:** `42` (deterministic, reproducible)

---

## 1. Record Accounting Summary

Every single raw record in `data/raw/alfa_train.csv` (`40,639` rows) is deterministically accounted for across the four output files:

| Output File | Record Count | Share of Raw | Description |
|---|---:|---:|---|
| `data/processed/train.jsonl` | **18,747** | 46.13% | Cleaned, de-biased, stratified SFT training split (~90%) |
| `data/processed/val.jsonl` | **2,081** | 5.12% | Cleaned, de-biased, stratified SFT validation split (~10%) |
| `data/processed/quarantined.jsonl` | **13,255** | 32.62% | Excluded records (overlaps, duplicates, `find`/`shuf` caps, root/3rd-party tools) |
| `data/processed/removed.jsonl` | **6,556** | 16.13% | Invalid records (placeholders, syntax errors, degenerate prompts, synthetic `!#` / ```` ``` ````) |
| **Total Accounted** | **40,639** | **100.00%** | Exact 1:1 accounting verified |

---

## 2. Hard Leak Check Results

- **Train vs. Validation Overlap:** **0** exact and **0** normalized-NL overlaps.
- **Train/Validation vs. `data/raw/alfa_test.csv` Overlap:** **0** exact and **0** normalized-NL overlaps.
- **Quarantined Test-Set Collisions (`test_set_instruction_overlap`):** **6** raw training rows matched exact or normalized instructions in `data/raw/alfa_test.csv` (`"Display the routing table"` × 3, `"Print \"Hello, world!\""`, `"List files in the current directory"`, `"Print the current shell"`) and were quarantined.
- **Symbol-Preserving Normalization (`normalize_nl`):** Preserves `*`, `~`, and `-` while stripping standard punctuation (`[^\w\s*~-]`), preventing false collisions on distinct glob/flag instructions (such as `'*~'` vs `*-*`, reducing `duplicate_normalized_instruction` from 353 to **337**).

---

## 3. Stratified Grouped Validation Split

The split groups records by `abstract_task_pattern` (keeping pattern groups intact to prevent leakage) and stratifies deterministically across `command_category` (`val_ratio = 0.10`, `random_seed = 42`):

| Command Category | Train (`18,747`) | Val (`2,081`) | Val Share | Train-vs-Val Diff |
|---|---:|---:|---:|---:|
| `archive_compression` | 239 (1.27%) | 27 (1.30%) | 10.15% | +0.02 pp |
| `file_deletion` | 103 (0.55%) | 11 (0.53%) | 9.65% | -0.02 pp |
| `file_management` | 705 (3.76%) | 78 (3.75%) | 9.96% | -0.01 pp |
| `file_search` | 2,836 (15.13%) | 315 (15.14%) | 10.00% | +0.01 pp |
| `network_remote` | 986 (5.26%) | 110 (5.29%) | 10.04% | +0.03 pp |
| `permissions` | 118 (0.63%) | 13 (0.62%) | 9.92% | -0.00 pp |
| `process_management` | 112 (0.60%) | 12 (0.58%) | 9.68% | -0.02 pp |
| `shell_control` | 94 (0.50%) | 10 (0.48%) | 9.62% | -0.02 pp |
| `system_info` | 967 (5.16%) | 107 (5.14%) | 9.96% | -0.02 pp |
| `text_processing` | 1,810 (9.65%) | 201 (9.66%) | 10.00% | +0.00 pp |
| `utility_cli` | 10,777 (57.49%) | 1,197 (57.52%) | 10.00% | +0.03 pp |

- **Limitation note:** Because `abstract_task_pattern` groups cannot be split across train and validation (and the largest `find` pattern group has >315 items), exact 10.00% per category is bounded by group granularity. Under stratified packing, every category stays within **±0.03 pp**, and `find` represents **15.02%** (`2,816/18,747`) of `train.jsonl` and **14.80%** (`308/2,081`) of `val.jsonl` (**15.00%** overall: `3,124/20,828`).

---

## 4. Cleaning, Normalization & Downsampling Criteria

### A. Backtick Review & Normalization
1. **Triple-backtick removal (`malformed_backtick_triple_fence`):** Removed **1** record.
2. **Outer inline-backtick stripping (`outer_inline_backticks_stripped`):** Normalized **472** commands wrapped in leading/trailing markdown backticks.
3. **Legacy Bourne substitution modernization (`backtick_to_dollar_paren`):** Converted **513** paired backtick substitutions outside single-quoted literals to `$(...)`.

### B. `shuf` Filtering & Downsampling
1. **Synthetic `!#` artifact removal (`synthetic_shuf_artifact`):** Removed **3** malformed `shuf` commands.
2. **Unrequested non-deterministic `shuf` (`non_deterministic_unrequested_shuf`):** Quarantined **173** `shuf` commands without randomness/sampling intent.
3. **Synthetic `find` + `shuf` augmentation (`synthetic_find_shuf_augmentation`):** Quarantined **369** `find ... shuf` synthetic rows.
4. **Explicit `shuf` cap (`excessive_shuf_repetition`):** Capped remaining clean explicit-intent `shuf` commands at **50** records, quarantining **1,769** excess repetitions.

### C. Duplicate Downsampling & `find` Class-Balance Cap (15.0%)
1. **Exact & normalized-NL deduplication:** Quarantined **73** exact `(nl, cmd)` duplicates, **337** symbol-preserving normalized-NL duplicates, and **1,499** conflicting mappings.
2. **Per-template `find` cap (`excessive_find_template_repetition`):** Capped at **5** per template signature (**330** quarantined).
3. **Global 15% `find` cap (`find_class_balance_cap_15pct`):** Quarantined **7,636** excess `find` records, bringing overall `find` share to **15.00%** (`3,124 / 20,828`).

---

## 5. Complete Removal & Quarantine Breakdown

### Removal Reasons (`6,556` total)
| Reason | Count |
|---|---:|
| `documentation_placeholder_path_to` | 5,629 |
| `documentation_placeholder_option_pipe` | 380 |
| `documentation_placeholder_ellipsis` | 223 |
| `documentation_placeholder_angle_brackets` | 211 |
| `degenerate_instruction` | 102 |
| `syntax_error: No closing quotation` | 5 |
| `synthetic_shuf_artifact` | 3 |
| `syntax_error: No escaped character` | 2 |
| `malformed_backtick_triple_fence` | 1 |

### Quarantine Reasons (`13,255` total)
| Reason | Count |
|---|---:|
| `find_class_balance_cap_15pct` | 7,636 |
| `excessive_shuf_repetition` | 1,769 |
| `conflicting_prompt_mapping_different_utilities` | 1,499 |
| `privileged_command_requires_root` | 933 |
| `synthetic_find_shuf_augmentation` | 369 |
| `duplicate_normalized_instruction` | 337 |
| `excessive_find_template_repetition` | 330 |
| `non_deterministic_unrequested_shuf` | 173 |
| `unavailable_third_party_tool_*` (11 tools) | 130 |
| `exact_duplicate_instruction_command_pair` | 73 |
| `test_set_instruction_overlap` | 6 |

---

## 6. Command Distribution: Before vs. After

| Rank | Raw Top 10 (`40,639` rows) | Raw Count | Cleaned v2.1 Top 10 (`20,828` rows) | Clean Count |
|---:|---|---:|---|---:|
| 1 | `find` | 11,562 (28.45%) | `find` | 3,124 (15.00%) |
| 2 | `shuf` | 1,259 (3.10%) | `echo` | 559 (2.68%) |
| 3 | `echo` | 806 (1.98%) | `git` | 511 (2.45%) |
| 4 | `git` | 699 (1.72%) | `cat` | 333 (1.60%) |
| 5 | `cat` | 443 (1.09%) | `grep` | 316 (1.52%) |
| 6 | `grep` | 370 (0.91%) | `awk` | 293 (1.41%) |
| 7 | `awk` | 302 (0.74%) | `sort` | 267 (1.28%) |
| 8 | `aws` | 300 (0.74%) | `aws` | 251 (1.21%) |
| 9 | `sort` | 288 (0.71%) | `sed` | 220 (1.06%) |
| 10 | `` `find `` | 278 (0.68%) | `ls` | 208 (1.00%) |
