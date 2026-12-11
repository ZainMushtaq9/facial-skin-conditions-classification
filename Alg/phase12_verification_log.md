# Phase 12 Verification Log — Project 61: Facial Skin Conditions Classification

- **Date:** 8 Dec 2026 (run 7 Dec 2026 22:27 – 23:02 UTC; log written 8 Dec 2026)
- **Worker:** Phase 12 worker (parent coordinator 0eb536b7)
- **Sources read first:** `audit_logs/audit_log_61.md` (Phases 1–11); `working/61/phase11_reviewer_simulation.md` (35 items); `phase2_dataset_audit.md`; `phase3_code_audit.md`; `phase4_novelty.md`; `phase5_6_model_validation.md`; `phase7_8_graphs_consistency.md`; `phase9_10_domain_robustness.md`; `kaggle-original/61-facial-skin-conditions/github/REPORT.md` (full text); `select_final.py`; `verification_log.md` (project's own); `evidence_p910/` (8 files).
- **Machine discipline:** load checked before launch (load average 0.32, no heavy Python/nbconvert process running; sibling Project 60 Phase 12 not running). All non-execution work (notebook build, report draft) done first; the final notebook run detached (`jupyter nbconvert --to notebook --execute`, `--allow-errors`, no timeout) only when the machine was free. No concurrent heavy execution.

## 1. Original-file integrity (md5, before and after)

Recorded before any work (7 Dec 2026 ~22:26 UTC) and re-verified after the run (8 Dec 2026 ~04:04 PKT / 7 Dec 23:04 UTC). Both match `working/61/pre_run_md5.txt` exactly — **all 7 files byte-identical, no original modified**:

| File | md5 | Before | After |
|---|---|---|---|
| `61-facial-skin-conditions-original.ipynb` | 54d8dc03e489f728a3285e6652ad640e | OK | OK |
| `61-facial-skin-conditions-final.ipynb` | 54d8dc03e489f728a3285e6652ad640e | OK | OK |
| `github/61-facial-skin-conditions-original.ipynb` | 54d8dc03e489f728a3285e6652ad640e | OK | OK |
| `results_summary.csv` | 9d72bbf7c16a3f5df11a02a4a95fb192 | OK | OK |
| `github/results_summary.csv` | 97bf84e7c75653846d3c772ecf1b49e2 | OK | OK |
| `github/README.md` | 3c161087f211e6ace3c8fc09dd2b1a75 | OK | OK |
| `github/REPORT.md` | c78f2af7a8cb8f3089bca529b1350879 | OK | OK |

The final notebook writes only inside `working/61/final/` (its own CSVs/PNGs); `data/` is a read-only symlink to the original data folder.

## 2. Final notebook — structure and execution

- **File:** `working/61/final/61-final.ipynb` (77,034 B, source); executed copy `61-final-executed.ipynb` (118,980 B).
- **Base:** Phase 3 corrected notebook `61-corrected.ipynb` (32 cells), plus 8 new cells (33–40). Build script `/tmp/build_final61.py`.
- **Structure (verified programmatically with nbformat + tokenize):** 40 code cells, **0 markdown cells, 0 comment tokens, 0 docstrings**. All 9 `savefig` calls carry `dpi=300`; `figure.dpi` rcParam 300. Four downstream caches that masked the original defects (`near_duplicates.csv`, `removed_files.csv`, `splits.csv`, `rgb_df.csv`) are forced to recompute in-notebook (`if False and os.path.exists(...)` guards); only the four unaffected caches were retained at the start (`readability_bad.csv`, `dims.csv`, `inventory_md5.csv`, `inventory_ahash.csv`) — the same cache policy as the Phase 3 corrected run.
- **Execution:** `~/workspace/venv_nb/bin/jupyter nbconvert --to notebook --execute 61-final.ipynb --output 61-final-executed.ipynb --allow-errors`, launched 22:27 UTC 7 Dec 2026, finished 23:02 UTC. **Runtime 2,088 s = 34 min 48 s** (start epoch in `run_start_epoch.txt`, end = executed-notebook mtime). Environment: Python 3.12.3, scikit-learn 1.9.1, XGBoost 3.4.1, scikit-image 0.26.0 (`~/workspace/venv_nb`).
- **Execution counts: 1–40 sequential, 0 errors, 0 warnings-as-errors.** One benign `UserWarning` (scikit-image `local_binary_pattern` float-image, cell 34, S2 feature extraction) — the same notice as the published run; it does not affect the numbers.
- **Inline images: 0.** The notebook uses the matplotlib Agg backend and `savefig` + `close()`, so figures exist as PNG files, not inline outputs. This matches both Phase 3 executed notebooks exactly (`61-corrected-executed.ipynb` and `61-reexecuted.ipynb` also have 0 inline images, 0 errors) — not a defect.
- **Run outputs written to `final/`:** `near_duplicates.csv` (107,885 rows), `removed_files.csv` (2,028 distinct), `splits.csv` (7,763), `features.csv` (7,763 × 30, 0 NaN), `rgb_df.csv`, `hsv_df.csv`, `lab_df.csv`, `lbp_df.csv`, `edge_df.csv`, `s2_removed_files.csv`, `s2_groups.csv`, `s2_features.csv` (8,466 × 29, 0 NaN), `s1_results.csv`, `s3_results.csv`, `s5_results.csv`, `s6_results.csv`, `s7_cis.csv`, `s8_confusion.csv`, 9 figures (top level and `figures/`).

## 3. Headline numbers reproduced

The final notebook runs the **corrected** pipeline (cells 1–32); it does not re-run the original (leaking) split. Original-split headline numbers (0.8555 / 0.8262) are reproduced by the Phase 3 original re-execution (`61-reexecuted.ipynb`, 0 errors, all 32 stdout outputs identical to the published run) and by the Phase 5+6 independent refits (0.0000 deltas) — not by this notebook. Corrected-split headline reproduced exactly by this run:

| Number | Audit settled value | Final notebook (cell) | Match |
|---|---|---|---|
| Corrected split | 6,258 / 442 / 1,063 | 6,258 / 442 / 1,063 (cell 23) | exact |
| Near-duplicate pairs (H≤4) | 107,885 | 107,885 (cell 10) | exact |
| Files removed (corrected rule) | 2,028 | 2,028 (cell 11) | exact |
| Kept / groups | 7,763 / 5,449 | 7,763 / 5,449 (cells 12, 23) | exact |
| RGB R means | Acne 117.4, Fungal 146.5, Hyper 152.7, Normal 119.1, Cancer 184.9, Vitiligo 148.8 | identical (cell 13, `rgb_df.csv`) | exact |
| SVM C=10 test acc (corrected) | 0.8984 (n=1,063) | 0.8984 (cells 27, 28, 31) | exact |
| SVM C=10 test macro-F1 (corrected) | 0.7801 | 0.7801 (cells 27, 28, 31) | exact |
| SVM C=10 CV (corrected) | 0.8527 ± 0.0055, folds [0.8547, 0.8452, 0.8581] | identical (cell 27) | exact |
| SVM C=10 train acc (corrected) | — (not in audit record) | 0.9402 (cell 27) | new |
| Train–test gap (corrected) | — | 0.0418, within 0.05 flag (cell 30) | new |
| Learning curve (corrected) | — | train [0.9800, 0.9606, 0.9516, 0.9479, 0.9422]; CV [0.7440, 0.8097, 0.8274, 0.8431, 0.8530] (cell 30) | new |
| Demo (corrected) | 3 of 3 | 3 of 3, Acne/Normal/Normal (cell 32) | exact |
| Quality gate | BELOW 90% | BELOW 90% (cell 31) | exact |

## 4. S1 + S2 (R2 condition) — executed, not promised

- **S2 (cell 33):** Hamming ≤ 2 pairs 40,813 (within-class 39,716; cross-class 1,097). Removal 1,325 files (reason rows: identical average-hash 1,132; exact MD5 437; cross-class near-duplicate 252; files may carry more than one reason). Clean set 8,466 images in 6,986 capped groups (cap 50). Largest uncapped component 341 images (4.03% of clean set — exceeds the 2% check before capping); largest capped group 50 (0.59% — passes). The sibling's pHash + ResNet-50 embedding gate could not be used: no torch / pretrained weights on this machine.
- **S2 features (cell 34):** 703 S2-kept files lacked cached features; extracted in-notebook with the same extractor in 23.6 s. S2 feature matrix 8,466 rows, 0 NaN.
- **S1 (cell 35):** nested group-aware CV + locked holdout, 3 outer seeds. Class-share check (≤ 3 pts): seeds 42 and 43 pass on first attempt; seed 44 fails at 3.96 pts (Skin Cancer) and passes on deterministic retry attempt **2044** (max diff 2.08). Inner 3-fold GroupKFold CV over development only, six models + SVM C grid {0.1, 1, 10}, scaler inside a `Pipeline`, selection by inner-CV macro-F1. Inner winner **SVM C=10 on all three seeds** (inner-CV macro-F1 0.8285 / 0.8194 / 0.8220). Locked-holdout macro-F1: **seed 42: 0.8212 (n=1,625), seed 43: 0.8182 (n=1,664), seed 44 (attempt 2044): 0.8289 (n=1,627)**. **Mean 0.8228; range 0.8182–0.8289.** Quality gate (macro-F1 ≥ 0.90) on the holdout only: **BELOW 90%**. The holdout mean (0.8228) sits above the corrected-split test macro-F1 (0.7801) and just below the original-split test macro-F1 (0.8262) — expected: the holdout composition was constrained to match overall class shares, unlike the corrected test (65.6% Normal Skin), and unlike the original test its numbers are selection-free.
- **R2 condition verdict:** S1+S2 executed with results reported. R2's Reject condition is met on the evidence; whether R2 withdraws Reject is the editor's judgement, not this log's claim.

## 5. S3 / S5 / S6 / S7 / S8 — executed results

- **S3 (cell 36), corrected split, all six models + SVM C=1.0 refit, Pipeline scaler, 3-fold CV:**

| Model | CV acc ± std | Test acc | Test macro-F1 |
|---|---|---|---|
| LogisticRegression | 0.7451 ± 0.0046 | 0.8485 | 0.6692 |
| SVM C=10.0 | 0.8530 ± 0.0054 | 0.8984 | 0.7801 |
| SVM C=1.0 | 0.8201 ± 0.0008 | 0.8937 | 0.7721 |
| RandomForest | 0.8236 ± 0.0070 | 0.8928 | 0.7497 |
| XGBoost | 0.8476 ± 0.0020 | 0.9003 | 0.7716 |
| MLP | 0.8348 ± 0.0085 | 0.9097 | 0.7927 |

Per-class F1 tables for all six models are in the notebook output and REPORT §7.7. **New finding, reported honestly in the report: on the corrected split the MLP has the highest macro-F1 point estimate (0.7927) and the highest test accuracy (0.9097); the SVM is the highest point estimate only on the original split.** No SVM-vs-MLP significance test was computed; the MLP lead is a point-estimate ranking only. McNemar SVM vs XGBoost (corrected): 38 vs 40 discordant, chi2 0.0128, **p=0.9099** — not significant. Note: S3 SVM CV 0.8530 ± 0.0054 differs from cell 27's 0.8527 ± 0.0055 by +0.0003 — the Pipeline scaler inside CV (fixing C-05), matching the audit's quantified pre-CV-scaler effect (+0.0003 corrected) exactly.
- **S5 (cell 37), corrected split, SVM C=10:** colour-only 0.8457 / macro-F1 0.6870; texture-only 0.8015 / 0.5935; edge-only 0.4290 / 0.2588; full 27 features 0.8984 / 0.7801. Permutation importance (macro-F1 drop, 10 repeats), top 5: edge_mean 0.1403, lbp_bin_8 0.1397, lbp_bin_0 0.1315, G_std 0.1147, S_std 0.1072. Colour carries the signal as a set; texture features dominate permutation importance.
- **S6 (cell 38), corrected split, `CalibratedClassifierCV` (sigmoid, cv=3):** Brier **0.2789**, log-loss **0.5503**, ECE **0.2267**, calibrated test acc 0.8937 / macro-F1 0.7606. See §7 residual discrepancy — this disagrees with the audit-computed libsvm Platt numbers and is investigated there, not hidden.
- **S7 (cell 39), corrected split, bootstrap 2,000 / Wilson:** accuracy Wilson CI 0.8788–0.9152; macro-F1 bootstrap CI 0.7354–0.8178. Per-class F1 CIs: Acne 0.7292 [0.6136, 0.8190]; Fungal 0.6667 [0.5312, 0.7826]; Hyperpigmentation 0.6168 [0.5000, 0.7191]; Normal 0.9604 [0.9492, 0.9704]; Cancer 0.8481 [0.7853, 0.9045]; Vitiligo 0.8598 [0.8140, 0.8966]. These agree with the audit-computed CIs to ~0.01 (bootstrap RNG differences).
- **S8 (cell 39):** corrected-split confusion matrix reproduced exactly against Phase 9+10 §3.2 (all 36 counts match; 955/1,063 correct). Disease→Normal 11/366 (3.0%, incl. 1 Cancer); Fungal→Cancer 9/40.

## 6. Figures — extracted and visually checked

All 9 figures in `final/figures/` (copies of the run outputs), all 300 dpi (PIL-verified, 299.9994 dpi in file metadata):

| Figure | File | Size px | Visual check |
|---|---|---|---|
| 1 Width/height | fig_width_height.png | 3600×1500 | PASS — 640 px spike (~6,200 images) as expected |
| 2 RGB means (corrected) | fig_rgb_means.png | 3300×1500 | PASS — bars match corrected values (Acne R 117.4, Cancer R 184.9); replaces the FAIL figure |
| 3 LAB centres | fig_lab_centres.png | 2400×1800 | PASS — points match LAB table; cosmetic: "Skin Cancer / Lesions" and "Fungal Infection" labels overlap (near-identical a*/b*), pre-existing from the original notebook |
| 4 Texture | fig_texture.png | 3600×1500 | PASS — LBP bin-4 peak, Normal Skin bin-8 spike 0.207, edge bars match table; cosmetic: edge-panel x-tick labels overlap, pre-existing |
| 5 Samples | fig_samples.png | 2400×4200 | PASS — 12 real photos, 2 per class, correct labels (viewed via downscaled copy; full file 5,710,882 B) |
| 6 Feature corr | fig_feature_corr.png | 3600×3000 | PASS — 27×27 matrix, diagonal 1.0, expected block structure |
| 7 Confusion (corrected) | fig_confusion.png | 2700×2100 | PASS — all 36 counts match `s8_confusion.csv` cell for cell |
| 8 Learning curve (corrected) | fig_learning_curve.png | 2700×1500 | PASS — matches cell-30 values (train 0.98→0.9422, CV 0.744→0.853) |
| 9 Calibration | fig_calibration.png | 2100×1800 | PASS — bars sit above the diagonal in 0.6–0.9 (under-confidence), matching ECE 0.2267; cosmetic: empty bins render as dots at 0.0 |

Two report-caption errors found during this visual check and fixed before delivery: Figure 7 was first captioned as the original test set (n=533) — it is the corrected test set (n=1,063); Figure 8 was first captioned as the published run — it is the corrected run. Both captions now state the corrected run, and §7.4 now gives both the published-run and corrected-run learning-curve values.

## 7. MUST-FIX disposition (12/12 fixed)

| # | Item | Status | Evidence |
|---|---|---|---|
| M1 | Withdraw 9 leakage sentences + README heading | FIXED | All 9 sentences rewritten with the Phase 11 §4.3 wording (REPORT §2, §5.2, §5.5, §7.5, §8); README heading fix recorded in §12 (README itself not modified — originals never modified) |
| M2 | True duplicate counts (107,885 / 2,028 / 7,763) | FIXED | REPORT §2, §5.6, §6.1, §6.2; notebook cells 10–11 reproduce them exactly |
| M3 | RGB table / narrative / figure | FIXED | REPORT §6.3 table + narrative use the corrected values; `fig_rgb_means.png` re-exported from the corrected run (visually verified §6) |
| M4 | Narrow "first" claims | FIXED | REPORT §2, §3, §4 use the narrowed wording + sibling acknowledgement |
| M5 | CC0 → licence unestablished | FIXED | REPORT §6, §11 ref 2, §12 use the Phase 11 M5 wording verbatim in substance |
| M6 | "SVM wins / best" → "highest point estimate" | FIXED | REPORT §2, §5.4, §7.1; McNemar p=0.14 stated; Bonferroni note included |
| M7 | Test-selection disclosure | FIXED | REPORT §5.2 first item + abstract sentence, with winner's-curse bound; S1 executed as the fix |
| M8 | Corrected-split results, macro-F1 leading (§7.7) | FIXED | REPORT §7.7 uses the Phase 11 M8 wording; composition-adjusted 0.8517 stated; gate restated in macro-F1 |
| M9 | P56-2 provenance — one final model | FIXED | See §8 below; REPORT §5.2 carries the resolution with one reason (highest point estimate) used consistently |
| M10 | mikedelong listing-level citation | FIXED | REPORT §3 table, §3 text, §11 ref 1 use the Phase 11 M10 wording |
| M11 | Remove CV–test agreement as anti-leakage evidence | FIXED | REPORT §5.5, §8 use the Phase 11 M11 replacement |
| M12 | Withdraw ceiling / "most likely" / clinical framing | FIXED | REPORT §5.6, §7.3, §7.5, §8 use the Phase 11 M12 replacements; all 23 O-sentences rewritten (verified by grep: no "cannot leak", "not leakage", "wins on", "best honest model", "most likely", "honest ceiling", or unqualified "first duplicate audit" remains) |

## 8. P56-2 provenance resolution (M9 bracket — resolved, do not submit unresolved)

Established from the files (no inference from memory):

1. **Work notebook** `61-facial-skin-conditions-full-5models-executed.ipynb` (37 cells, executed 5 Dec 2026 16:30): cell 31 selects SVM C=10 by test accuracy; cell 34's refit, triggered by the gap 0.0812 > 0.05, reassigns the best model to SVM C=1.0; cell 35's stored output records the final model as SVM C=1.0 (test 0.8236, macro-F1 0.7973); cell 36 writes `results_summary.csv` with `final_best_model` = "SVM RBF (C=1.0, balanced)", `final_test_acc` 0.8236, all `kept_in_final_notebook` flags False.
2. **On-disk CSVs** (mtime 5 Dec 2026 16:34:59, after the work run): `final_*` columns record SVM C=10 (0.8555 / 0.8262), the C=10 row is flagged kept, and the C=1.0 refit is appended as a sixth row. Both copies agree on the `final_*` columns.
3. **The edit step is recoverable:** the project's own `verification_log.md` (6 Dec 2026, item 1) records it — the builder had kept C=1.0 because the C=10 gap exceeded its own 0.05 threshold; that threshold is not a user rule, and CV agrees with test for C=10, so the CSV's `final_best_model` and kept flags were updated to C=10, the C=1.0 refit was added as a sixth row, `select_final.py` was re-run, and the final notebook was re-executed (72 s) and copied to the deliverable. No script on disk performs that edit (`select_final.py` only reads the CSV; `build_notebook.py` writes the C=1.0 version) — the edit was manual, and its reason and timing are recorded in the verification log.
4. **Final model for this paper: SVM RBF C=10, chosen for the single stated reason used consistently throughout the corrected report: it is the highest point estimate among the six models.** One consistent account now holds across work notebook (as documented history, not as the final word), CSV, final notebook and REPORT.

## 9. SHOULD-FIX disposition (10)

| # | Item | Status | Evidence |
|---|---|---|---|
| S1 | Nested group-aware CV + locked holdout, 3 seeds | DONE | §4; REPORT §5.7, §7.8 |
| S2 | Tighten similarity definition first | DONE (fallback) | Hamming ≤ 2 + cap 50 (§4); embedding gate unavailable locally — no torch / pretrained weights — stated honestly in REPORT §5.7 |
| S3 | Multi-model comparison, corrected split | DONE | §5; REPORT §7.7 |
| S4 | Deep-learning comparator + uncleaned-random-split re-run | NOT DONE — carried forward as CANNOT-FIX in this phase | No torch installed; no pretrained weights available locally. Disclosed in REPORT §10 item 1 as not done; the 0.971 inference stays an inference |
| S5 | Ablation + permutation importance in notebook | DONE | §5; REPORT §7.7 |
| S6 | Calibration via `CalibratedClassifierCV` | DONE (with residual discrepancy, §10) | §5; REPORT §5.8, §7.7 |
| S7 | Per-class CIs in every results table | DONE | §5; REPORT §7.2 (original-split CIs remain audit-computed and are labelled as such), §7.7 (project-produced) |
| S8 | Confusion count tables + error-direction analysis | DONE | §5; REPORT §7.3 (both splits + leak-free-subset pattern finding) |
| S9 | Figures at 300 dpi, numbered/captioned | DONE | §6; REPORT §5.9, §6.3, §7.3, §7.4, §7.7 |
| S10 | Full references + small disclosures | DONE as far as implementable | REPORT §11 (refs 1–6, 12–16 fully cited; refs 7–11 carry the figures the audit re-found, with full citations flagged to be completed from the sources before submission); scaler caveat, population-vs-sample std, refit work-notebook-only, README "How to run" note all in REPORT §5.2/§12 |

**SHOULD-FIX: 9 of 10 done; 1 not possible (S4) and why: no deep-learning framework on this machine.**

## 10. Residual discrepancies (exact numbers, none hidden)

1. **Calibration variant discrepancy (S6).** Project-produced `CalibratedClassifierCV` (sigmoid, cv=3) on the corrected split: Brier 0.2789, log-loss 0.5503, ECE 0.2267, mean max confidence 0.6675. Audit-computed libsvm `SVC(probability=True)` Platt on the same split: Brier 0.1533, log-loss 0.3106, ECE 0.0351, mean max confidence 0.8702. Investigated in this phase (not assumed): the notebook's ECE/Brier/log-loss code was verified by reproducing the audit's numbers exactly with `SVC(probability=True)` (0.1533 / 0.3106 / 0.0351 to 4 decimals) — the code is correct; the methods differ. Cause: `CalibratedClassifierCV` calibrates each class one-vs-rest, and its probabilities are under-confident (0.6–0.7 bin: 560 images at confidence 0.649 vs accuracy 0.963); libsvm's `probability=True` uses pairwise-coupled Platt scaling, which is well calibrated here (0.9–1.0 bin: 669 images at 0.9695 vs 0.9821). Variants tested and rejected in this phase: `CalibratedClassifierCV` cv=5 (ECE 0.2025), ensemble=False (ECE 0.2165), isotonic (ECE 0.1448), manual one-vs-rest Platt on 5-fold out-of-fold decision values (ECE 0.1257) — all one-vs-rest variants stay far above the pairwise-coupled 0.0351. Hard predictions are identical either way (calibrated acc 0.8937 vs uncalibrated 0.8984). The corrected report does **not** claim the model is well calibrated on the `CalibratedClassifierCV` numbers; the well-calibrated claim rests only on the audit-computed libsvm numbers, labelled as such, until a pairwise-coupled calibration is folded into the notebook. This is a genuine open item for Phase 13/22, not a fix faked in this phase.
2. **S3 SVM CV 0.8530 vs cell-27 CV 0.8527** (+0.0003): the Pipeline scaler inside CV (C-05 fix) vs the pre-fit scaler in cells 26–27. Matches the audit's quantified effect exactly (+0.0003 corrected). Not an error.
3. **S7 bootstrap CIs differ from audit-computed CIs by ~0.01** (e.g. Acne [0.6136, 0.8190] vs audit [0.625, 0.824]): bootstrap resampling RNG — both use 2,000 resamples, seed 42, but different resampling streams (per-class loop vs single stream). Both are valid; the report uses the notebook's values in §7.7 and the audit's in §7.2, each labelled.
4. **S4 not done** (see §9). **N1–N7 not executed** (listed as future work/limitations in REPORT §10). **README not yet edited** (M1 heading + "How to run" local-CV note recorded in REPORT §12; the original README is never modified in this phase).
5. **Figure cosmetics (pre-existing, not data errors):** texture figure edge-panel x-tick labels overlap; LAB figure "Skin Cancer / Lesions" and "Fungal Infection" labels overlap; calibration figure empty bins render as dots at 0.0. All inherited from the original notebook's plotting code, which Phase 12 did not redesign.

## 11. Deliverables

- `working/61/final/61-final.ipynb` — 40 code cells, 0 markdown, 0 comments, 0 docstrings (source, unexecuted).
- `working/61/final/61-final-executed.ipynb` — executed copy (exec 1–40, 0 errors, 34 min 48 s).
- `working/61/final/REPORT-corrected.md` — 14,034 words, 0 unfilled placeholders, 9 figure links, all 12 MUST-FIX applied with the Phase 11 exact wording.
- `working/61/final/phase12_verification_log.md` — this file.
- `working/61/final/figures/` — 9 PNGs at 300 dpi (copies of the run outputs).
- Run artefacts in `working/61/final/`: `near_duplicates.csv`, `removed_files.csv`, `splits.csv`, `features.csv`, `rgb_df.csv`, `hsv_df.csv`, `lab_df.csv`, `lbp_df.csv`, `edge_df.csv`, `s2_removed_files.csv`, `s2_groups.csv`, `s2_features.csv`, `s1_results.csv`, `s3_results.csv`, `s5_results.csv`, `s6_results.csv`, `s7_cis.csv`, `s8_confusion.csv`, `phase12_nbconvert.log`, `phase12_run.log`, `run_start_epoch.txt`. Build script: `/tmp/build_final61.py` (notebook construction); fill script: `/tmp/fill_report61.py` (report placeholder filling from run outputs).

## 12. Phase 12 verdict

**MUST-FIX 12/12 fixed. SHOULD-FIX 9/10 done (S4 impossible on this machine — no torch). S1+S2 executed with results: nested group-aware CV + locked holdout gives holdout macro-F1 mean 0.8228 (range 0.8182–0.8289) across seeds 42/43/44; quality gate BELOW 90% on the holdout. P56-2 provenance resolved from the files (verification_log.md records the manual CSV edit). The corrected report is complete with 0 unfilled placeholders. No original file was modified (md5 verified before and after). Remaining honest gaps: no deep-learning comparator (S4), the calibration-variant discrepancy (§10 item 1), and the README edits not yet applied. The R2 condition (S1+S2 executed, not merely promised) is met.**
