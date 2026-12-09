# NL2SH Dataset Cleaning & Rebalancing Report (v2)

**Date:** 2026-12-09  
**Pipeline Script:** [`Scripts/prepare_alfa_dataset.py`](file:///C:/Users/LENOVO/OneDrive/Desktop/NL2SH/Scripts/prepare_alfa_dataset.py)  
**Source Dataset:** `westenfelder/NL2SH-ALFA` (`data/raw/alfa_train.csv`, 40,639 raw rows; `data/raw/alfa_test.csv`, 300 holdout rows preserved unchanged)  
**Random Seed:** `42` (deterministic, reproducible)

---

## 1. Record Accounting Summary

Every single raw record in `data/raw/alfa_train.csv` (`40,639` rows) is deterministically accounted for across the four output files:

| Output File | Record Count | Share of Raw | Description |
|---|---:|---:|---|
| `data/processed/train.jsonl` | **18,743** | 46.12% | Cleaned, de-biased SFT training split (90% grouped split) |
| `data/processed/val.jsonl` | **2,082** | 5.12% | Cleaned, de-biased SFT validation split (10% grouped split) |
| `data/processed/quarantined.jsonl` | **13,258** | 32.62% | Excluded records (overlaps, duplicates, `find`/`shuf` caps, root/3rd-party tools) |
| `data/processed/removed.jsonl` | **6,556** | 16.13% | Invalid records (placeholders, syntax errors, degenerate prompts, synthetic `!#` / ```` ``` ````) |
| **Total Accounted** | **40,639** | **100.00%** | Exact 1:1 accounting verified |

---

## 2. Hard Leak Check Results

- **Train vs. Validation Overlap:** **0** exact and **0** normalized-NL overlaps.
- **Train/Validation vs. `data/raw/alfa_test.csv` Overlap:** **0** exact and **0** normalized-NL overlaps.
- **Quarantined Test-Set Collisions (`test_set_instruction_overlap`):** **6** raw training rows matched exact or normalized instructions in `data/raw/alfa_test.csv` (including `"List files in the current directory"`, `"Display the routing table"`, and `"Print the current shell"`) and were quarantined.
- **Enforcement:** `Scripts/prepare_alfa_dataset.py` raises `RuntimeError` if any exact or normalized-NL overlap remains between `train`/`val` and `alfa_test.csv`.

---

## 3. Cleaning, Normalization & Downsampling Criteria

### A. Backtick Review & Normalization (Prior: 850 occurrences in `train.jsonl`)
1. **Triple-backtick removal (`malformed_backtick_triple_fence`):** Removed **1** record containing ```` ``` ```` markdown fences.
2. **Outer inline-backtick stripping (`outer_inline_backticks_stripped`):** Normalized **472** commands wrapped in leading/trailing markdown backticks (e.g., `` `find ...` `` → `find ...`) before running `shlex.split` and primary-binary checks.
3. **Legacy Bourne substitution modernization (`backtick_to_dollar_paren`):** Converted **513** paired backtick substitutions outside single-quoted literals (`` `cmd` `` → `$(cmd)`). Unbalanced or empty backtick substitutions outside single quotes are rejected.

### B. `shuf` Filtering & Downsampling (Prior: 2,141 occurrences in `train.jsonl`)
1. **Synthetic `!#` artifact removal (`synthetic_shuf_artifact`):** Removed **3** malformed `shuf` commands containing `!#` tokens.
2. **Unrequested non-deterministic `shuf` (`non_deterministic_unrequested_shuf`):** Quarantined **173** `shuf` commands where the instruction did not request randomness, shuffling, or sampling.
3. **Synthetic `find` + `shuf` augmentation (`synthetic_find_shuf_augmentation`):** Quarantined **369** `find ... shuf` synthetic combinations.
4. **Explicit `shuf` cap (`excessive_shuf_repetition`):** Capped remaining clean explicit-intent `shuf` commands at **50** records, quarantining **1,768** excess repetitions.

### C. Duplicate Downsampling & `find` Class-Balance Cap (15.0%)
1. **Exact & normalized-NL deduplication:** Quarantined **73** exact `(nl, cmd)` duplicates (`exact_duplicate_instruction_command_pair`), **353** normalized-NL duplicates (`duplicate_normalized_instruction`), and **1,499** conflicting mappings (`conflicting_prompt_mapping_different_utilities`).
2. **Per-template `find` cap (`excessive_find_template_repetition`):** Reduced per-signature `find` template cap from 10 to **5**, quarantining **327** repetitive `find` templates.
3. **Global 15% `find` cap (`find_class_balance_cap_15pct`):** Deterministically capped total `find` records to `15.0%` of the clean dataset (**3,123 / 20,825**), quarantining **7,627** excess `find` records (down from 37.25% in v1).

---

## 4. Complete Removal & Quarantine Breakdown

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

### Quarantine Reasons (`13,258` total)
| Reason | Count |
|---|---:|
| `find_class_balance_cap_15pct` | 7,627 |
| `excessive_shuf_repetition` | 1,768 |
| `conflicting_prompt_mapping_different_utilities` | 1,499 |
| `privileged_command_requires_root` | 933 |
| `synthetic_find_shuf_augmentation` | 369 |
| `duplicate_normalized_instruction` | 353 |
| `excessive_find_template_repetition` | 327 |
| `non_deterministic_unrequested_shuf` | 173 |
| `unavailable_third_party_tool_*` (12 tools: `qm`, `zpool`, `pvecm`, `samtools`, `zfs`, `b2`, `bw`, `distrobox-export`, `urpmi.update`, `loc`, `urpmi`) | 130 |
| `exact_duplicate_instruction_command_pair` | 73 |
| `test_set_instruction_overlap` | 6 |

---

## 5. Command Distribution: Before vs. After

| Rank | Raw Top 10 (`40,639` rows) | Raw Count | Cleaned v2 Top 10 (`20,825` rows) | Clean Count |
|---:|---|---:|---|---:|
| 1 | `find` | 11,562 (28.45%) | `find` | 3,123 (15.00%) |
| 2 | `shuf` | 1,259 (3.10%) | `echo` | 559 (2.68%) |
| 3 | `echo` | 806 (1.98%) | `git` | 511 (2.45%) |
| 4 | `git` | 699 (1.72%) | `cat` | 333 (1.60%) |
| 5 | `cat` | 443 (1.09%) | `grep` | 316 (1.52%) |
| 6 | `grep` | 370 (0.91%) | `awk` | 293 (1.41%) |
| 7 | `awk` | 302 (0.74%) | `sort` | 267 (1.28%) |
| 8 | `aws` | 300 (0.74%) | `aws` | 251 (1.21%) |
| 9 | `sort` | 288 (0.71%) | `sed` | 220 (1.06%) |
| 10 | `` `find `` | 278 (0.68%) | `ls` | 208 (1.00%) |
