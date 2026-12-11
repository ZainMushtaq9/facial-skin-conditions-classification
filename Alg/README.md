# Project 61 — Facial Skin Conditions Classification (Kaggle, shanmukhadattaboda/facial-skin-conditions-real-image-collection): Delivery Index

Final delivery folder for the Master Research Audit program, Phases 13–15 (8 December 2026).
This folder (`Alg/`) is the audited, final package for Project 61. Nothing in it was submitted
to or modified on Kaggle or GitHub. The original project files under
`~/workspace/kaggle-original/61-facial-skin-conditions/` were never edited, overwritten, or deleted.

## Headline results (verified — see Verification_Checklist.md)

- **Model:** 27 handcrafted colour/texture/edge features (RGB/HSV/LAB channel stats + LBP + edge density) + SVM RBF (C = 10, class-weighted), CPU-only, no GPU, no pretraining, no deep-learning comparator.
- **Original split (as published, leak-measured): test accuracy 0.8555 (n = 533), macro-F1 0.8262, 3-fold CV 0.8582 ± 0.0053.** The original split leaks: 96/533 test images (18.0%) have a true near-duplicate in train (leaked-subset accuracy 0.9583 vs 0.8330 unleaked); the headline is inflated by **~2.3 accuracy points**. Leak-free subset (n = 437): accuracy **0.8330**, macro-F1 **0.7981**.
- **Corrected split (duplicate-group-aware, leak-free): test accuracy 0.8984 (n = 1,063), macro-F1 0.7801 (bootstrap 95% CI [0.735, 0.818]; Wilson accuracy CI [0.879, 0.915]), CV 0.8527 ± 0.0055.** Accuracy is composition-flattered (test is 65.6% Normal Skin; composition-adjusted accuracy 0.8517) — **macro-F1 leads**.
- **S1 nested group-aware CV + locked holdout (3 seeds, tightened Hamming ≤ 2 + group cap 50): holdout macro-F1 0.8212 / 0.8182 / 0.8289, mean 0.8228 (range 0.8182–0.8289).** Inner winner SVM C = 10 on all three seeds. This is the selection-free generalisation estimate.
- **SVM "wins" only as a point estimate:** on the original split its win over XGBoost is not significant (McNemar p = 0.14); on the corrected split McNemar SVM vs XGBoost p = 0.9099. On the corrected split the **MLP has the highest macro-F1 point estimate (0.7927)** and the highest test accuracy (0.9097) — no significance test was computed for SVM vs MLP, so this is a point-estimate ranking only.
- **Quality gate: BELOW 90%** on every split (original, corrected, and S1 holdout). The 90% target was not reached.
- **Dataset:** 9,791 real images, 6 classes (Acne, Fungal Infection, Hyperpigmentation, Normal Skin, Skin Cancer/Lesions, Vitiligo); duplicate audit finds **107,885 true near-duplicate pairs** (the original notebook's enumeration missed 87% of them); corrected clean set **7,763 images** (2,028 removed) in 5,449 groups, splits 6,258 / 442 / 1,063 with zero cross-split true pairs. Labels are uploader folder names — no biopsy/dermatologist ground truth, no patient IDs, no skin-tone metadata.
- **Calibration (discrepancy disclosed, not hidden):** project `CalibratedClassifierCV` (sigmoid, cv = 3) gives ECE 0.2267 / Brier 0.2789 / log-loss 0.5503, while the audit-computed libsvm Platt scaling gives ECE 0.0351 / Brier 0.1533 / log-loss 0.3106 — one-vs-rest sigmoid vs pairwise-coupled Platt. The report does not claim the model is well calibrated on the `CalibratedClassifierCV` numbers; the well-calibrated claim rests only on the audit numbers, labelled as such.
- **Cost (measured):** full final-notebook clean-kernel execution 2,088 s (34 min 48 s) CPU-only; demo 3/3 (corrected split, Acne/Normal/Normal).
- **Scope:** the contribution is a leakage-free, multi-model classical baseline and duplicate audit **for this collection** — not an algorithmic, architectural, or clinical result, and not a diagnostic tool in any sense. Disease→"Normal Skin" errors are 9/389 (2.3%) on the original test and 11/366 (3.0%, incl. 1 Cancer) on the corrected test; Fungal→Cancer 9/40 on the corrected test.

## ⚠️ Licence placeholder — paper NOT SUBMITTED and not submittable until the licence is confirmed

> [LICENCE — UNESTABLISHED — NOT CC0: no licence is stated on disk, in the archive, or in the retrieved Kaggle dataset page text; the dataset page states that original creators retain their applicable rights and redistribution rights must be checked before any public release.]

The dataset's licence is **UNESTABLISHED — NOT CC0**. The original REPORT.md §6 claim of "CC0" was unverified and has been corrected everywhere in this package. No licence or attribution is invented anywhere. The placeholder appears in the corrected report (§6, §11 ref 2, §12), in the paper (title-page notice), and in the audit documents. **Do not submit or publish the paper until the licence is confirmed.** This is a publication blocker, not a formatting issue.

**Paper status: NOT SUBMITTED.** Manuscript status is stated as NOT SUBMITTED in the paper (title page). Target venue: Journal of Imaging (MDPI); fallback Applied Sciences (MDPI); stretch Scientific Reports (see phase11_reviewer_simulation.md §5). Nothing has been submitted anywhere.

## Contents

| File | What it is |
|---|---|
| `61-final.ipynb` | Final notebook — 40 code cells, 0 markdown cells, 0 comments, 0 docstrings. **This is the unexecuted source file** (77,034 bytes, md5 `d745405788fbf74947125255fff48451`). It was executed clean from a clean kernel in Phase 12 as `61-final-executed.ipynb` (execution counts 1–40 sequential, 0 errors, 2,088 s; that executed copy is kept in `working/61/final/`, not shipped here — see Verification_Checklist.md §1). Byte-identical to `working/61/final/61-final.ipynb`. |
| `Project_61_Final_Report.docx` | Final research paper (Phase 22) — 14 sections, 15,680 words, 22 tables, 9 figures, 21 references. 6,841,035 bytes. |
| `Project_61_Final_Report.pdf` | Same paper as PDF — 41 pages A4, 9 unique embedded images. 6,568,200 bytes. |
| `REPORT-corrected.md` | Corrected report (Phase 12) — 14,034 words (wc -w), 88,647 bytes, 0 unfilled placeholders, 9 figure links, all 12 MUST-FIX items applied with the Phase 11 exact wording. Byte-identical to `working/61/final/REPORT-corrected.md` (md5 `462dbd2b0f6e410e86f8e38f67e99585`). |
| `graphs/` | Figures fig_width_height, fig_rgb_means (corrected values), fig_lab_centres, fig_texture, fig_samples, fig_feature_corr, fig_confusion (corrected test, n = 1,063), fig_learning_curve (corrected run), fig_calibration — 9 PNGs, all 300 dpi (PIL-verified 299.9994 dpi). |
| `phase2_dataset_audit.md` | Phase 2 dataset audit: inventory, duplicates, MD5/aHash audit, split integrity, licence gap (CC0 unverified), aHash over-merging qualification. |
| `phase3_code_audit.md` | Phase 3 code audit: line-by-line review, 3 Major / 6 Minor / 5 Info issues (C-01 missed pairs, C-02 RGB indexing, C-03 coarse chaining), corrected notebook, clean-kernel re-executions. |
| `phase4_novelty.md` | Phase 4 novelty: 20 sources, verified headline figures, narrowed "first" claims, sibling-dataset grouped splits, leakage-inflation literature, banned-claims list, 12 open items. |
| `phase5_6_model_validation.md` | Phases 5+6 model & validation audit: all six model rows reproduced exactly (0.0000 deltas), McNemar p = 0.14, ablation, test-used-for-selection FAIL, leakage quantified (~2.3 pts), P56-2 provenance break. |
| `phase7_8_graphs_consistency.md` | Phases 7+8 graphs & consistency audit: 7/8 figures PASS, fig_rgb_means FAIL (C-02); 3 Critical / 7 Major / 11 Minor report inconsistencies. |
| `phase9_10_domain_robustness.md` | Phases 9+10 domain & robustness: research-only scope, leak-free-subset figures, residual H≤8 probe, per-class CIs, calibration (missing from project; audit-computed), winner's-curse bound, 23 overreaching sentences quoted. |
| `phase11_reviewer_simulation.md` | Phase 11 simulated peer review: R1 Major Revision, R2 Reject (invitation to resubmit after validation redesign), R3 Reject as clinical / Major Revision as benchmarking-methods; revision plan 12 MUST-FIX / 10 SHOULD-FIX / 7 NICE-TO-HAVE / 6 CANNOT-FIX. |
| `phase12_verification_log.md` | Phase 12 verification log: final-notebook build + 2,088 s execution, MUST-FIX 12/12, SHOULD-FIX 9/10 (S4 not done — no torch), S1+S2 executed, P56-2 resolved, calibration discrepancy, figure checks. |
| `Verification_Checklist.md` | Phase 14 QC results per deliverable (PASS/FAIL with counts), licence status, and the Section 18 status recommendation. |
| `SHA256SUMS.txt` | SHA-256 checksums for every file in this folder except itself (a file cannot contain its own hash). Verify with `sha256sum -c SHA256SUMS.txt` from inside `Alg/`. |

## How to reproduce

1. Download the dataset (shanmukhadattaboda/facial-skin-conditions-real-image-collection, Kaggle, Version 2, updated 2026-10-29 — licence unestablished, see above) and place its `Face_Skin_datset/` folder into `data/` beside the notebook. In the original Kaggle notebook the data live under the standard input mount.
2. Open `61-final.ipynb` and run all cells top to bottom (clean kernel; ~35 min CPU-only in the audit environment: Python 3.12.3, scikit-learn 1.9.1, XGBoost 3.4.1, scikit-image 0.26.0; all randomness seeded, seed 42). The notebook writes its CSVs/PNGs beside itself and reads `data/` through a read-only symlink in the audit setup — do not point it at the original data folder with write access.
3. The notebook was already executed clean from a clean kernel in Phase 12 (2,088 s, 0 errors, execution counts 1–40); re-execution is **not** required to use this package, and was not repeated in Phase 14.
4. Verify integrity: `cd Alg && sha256sum -c SHA256SUMS.txt` (all files must report OK).

## Status

Proposed Section 18 status: **VERIFIED WITH LIMITATIONS** — see Verification_Checklist.md §6 for the justification (licence unestablished so the paper is not submittable; S4 deep-learning comparator not done; calibration-variant discrepancy open; same-person leakage unmeasurable; README edits recorded in Phase 12 not yet applied to the original README). Proposed by the Phases 13/14/15 worker; the coordinator/parent confirms the final label.
