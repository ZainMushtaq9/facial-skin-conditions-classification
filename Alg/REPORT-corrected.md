# Facial Skin Conditions Classification with Handcrafted Features and a Duplicate-Group-Aware Split on a 6-Class Real-Image Collection: A Leakage-Measured Classical Benchmark

**Corrected report — Phase 12 of the Master Research Audit (Project 61).** This report replaces `github/REPORT.md` of the original project. Every number in it is either reproduced by the final corrected notebook (`61-final.ipynb`, 40 code cells, 0 markdown cells, 0 comments) in `working/61/final/`, or is labelled with its audit source. Numbers the audit computed (rather than the project) are labelled "audit-computed". No number is carried over from the original report without re-checking it against the audit record. The original report's 23 overreaching sentences (audit Phases 9+10 §14, O-1–O-23) have all been rewritten or withdrawn; the disposition of every Phase 11 revision item is summarised in the Appendix.

Target venue: *Journal of Imaging* (MDPI). This simulation and revision do not guarantee acceptance at any venue, and no manuscript has been submitted anywhere.

## 1. Title

Facial Skin Conditions Classification with Handcrafted Features and a Duplicate-Group-Aware Split on a 6-Class Real-Image Collection: A Leakage-Measured Classical Benchmark

## 2. Abstract

This report presents a classical machine-learning classifier for facial skin conditions, built from 27 handcrafted colour and texture features extracted from 9,791 real images in 6 classes. The collection is heavily duplicated: exact enumeration finds 107,885 near-duplicate pairs (Hamming 0–4): within-class 101,959, cross-class 5,926; by Hamming distance 0: 8,272; 1: 12,443; 2: 20,098; 3: 28,089; 4: 38,983. The earlier reported count of 13,867 pairs was incomplete: the enumeration skipped hash buckets with more than 200 members and missed 94,018 pairs (87%). Under the corrected enumeration the removal rule deletes 2,028 files (identical average-hash 1,132; cross-class near-duplicate 1,014; exact MD5 437) and the clean set is 7,763 images in 5,449 groups, split 6,258 / 442 / 1,063.

The split was designed to be duplicate-group-aware, but exact re-enumeration shows the original split leaks: 11,737 true near-duplicate pairs span the splits, and 96 of 533 test images (18.0%) have a near-duplicate in training. On the 437 test images with no near-duplicate in training the SVM scores accuracy 0.8330 and macro-F1 0.7981, so the headline 0.8555 / 0.8262 is inflated by about 2.3 accuracy points (about 2.8 macro-F1 points). The corrected split (see §6.2) has 0 true pairs spanning splits under the same Hamming ≤ 4 definition. CV–test agreement does not certify absence of leakage, because the CV folds contain leaked near-duplicates too.

Six classical models were tried on the original split; the kept model is an SVM with RBF kernel (C=10.0, gamma=scale, class_weight=balanced), the highest point estimate among the six models, with test accuracy 0.8555 (n = 533; Wilson 95% CI 0.823–0.883), test macro-F1 0.8262 (bootstrap 95% CI 0.785–0.863), weighted-F1 0.8560, and 3-fold cross-validation mean 0.8582 ± 0.0053 (published run; local run 0.8581 ± 0.0055) on the training set only. Its advantage over the next-best model (XGBoost, test 0.8330, macro-F1 0.8027) is not statistically significant (McNemar p=0.14; CV gap 0.28 points). Model selection used the test set; no untouched holdout exists, so the test numbers are selection-influenced and the cross-validation mean is the selection-free estimate. A nested group-aware cross-validation with a locked holdout (§5.7, §7.8) was executed in the final notebook to supply a selection-free estimate: On the tightened Hamming ≤ 2 split, nested group-aware CV with a locked holdout (seeds 42, 43, 44) gives holdout macro-F1 mean 0.8228 (range 0.8182–0.8289); the quality gate (macro-F1 ≥ 0.90) on the holdout only is BELOW 90% (§7.8).

On the leakage-free corrected split the SVM scores macro-F1 0.7801 (n=1,063; bootstrap 95% CI 0.735–0.818); accuracy 0.8984 is a composition artefact of a test set that is 65.6% Normal Skin and must not be compared with 0.8555 as an improvement (§7.7). No model reaches macro-F1 0.90 on either split, and the shortfall is reported plainly instead of forced. The final prediction demo scores 2 of 3 on the published run (3 of 3 on the corrected split; a 3-sample anecdote, not evidence). The majority baseline (always predicting Normal Skin, 144 of 533 test images) scores 0.2702 on the original split and 0.6557 on the corrected split.

The work's contribution is the first model benchmark evaluated on a duplicate-group-aware split derived independently from the raw collection, the first published duplicate audit with exact per-class counts and a full removal record on the raw collection, the first full multi-model comparison, and the first handcrafted-feature result on this collection. The curator's sibling dataset published similarity-grouped train/val/test splits on the same images first, with no model ever benchmarked on them. The only other published result on this collection reports 0.971 weighted F1 from a random split with no duplicate handling, and that number is plausibly leakage-inflated — an inference, not a measurement.

On the 9,791-image, six-class Facial Skin Conditions – Real Image Collection, after removing duplicate files and splitting by duplicate group, a 27-feature handcrafted colour-and-texture SVM (RBF, C=10) sorts uploader-labelled facial photos with macro-F1 0.8262 on the original grouped split (n=533; 95% CI 0.785–0.863) and 0.7801 on the leakage-free corrected split (n=1,063; 95% CI 0.735–0.818); on the 437 original-test images with no near-duplicate in training it scores macro-F1 0.7981, so the original headline was inflated by ~2.8 macro-F1 points; the labels are unverified folder labels with no clinical ground truth, no patient identifiers and no external validation, and the model is a research baseline for sorting photos, not a diagnostic tool.

## 3. Gap

Facial skin conditions are diagnosed from photos, and the published work on this 9,791-image, 6-class real-image collection is a single notebook:

| Work | Models used | Reported score |
|---|---|---|
| mikedelong, "f1 = 0.971 with logistic regression" (Kaggle notebook on this dataset; dataset Code tab lists exactly one notebook with this title, accessed 8 Dec 2026) | Reported 0.971 weighted F1. The protocol details (ResNeXt50 embeddings, random stratified split, absence of duplicate handling) are as described in the dataset's literature and have not been independently verified from the notebook's contents; they are cited as the notebook's reported account pending a live-browser verification read. | 0.971 weighted F1 |
| Dataset page, planned benchmarks | EfficientNet-B0, ConvNeXt V2 Tiny, DINOv2, PanDerm Base | No published scores on this collection |

The 0.971 is plausibly leakage-inflated: this collection contains 2,028 files removed under the corrected duplicate rule and 107,885 near-duplicate pairs, and a random split puts near-identical images on both sides of train and test. That is a plausible explanation for the 0.971 reported elsewhere on this collection; it is an inference, not a measurement — the experiment that would test it (re-running both pipelines on both splits) has not been done. The sibling dataset's grouped splits are not used here — this build derives its own groups from the raw collection.

The wider field is deep learning on other skin datasets, not this collection: a custom CNN on HAM10000 reports 98.77–98.89% (7 classes, dermoscopic images); an EfficientNet-B0 + EfficientNet-B2 + ResNet50 fusion reports 99.14% on a 10-class, 27,153-image skin set; VGG19 reports 97.29% on a 3,295-image 6-class set; a binary ResNet-50 reports 91.36%; InceptionV3 reports 90.12% on facial skin-type classification (4 classes, 1,733 images). None of these is this collection, none of them reports a handcrafted-feature result, and every one was measured on a different dataset under a random split with no duplicate audit — they are the comparability problem, not the bar.

Five gaps follow:

1. No published duplicate audit with exact per-class counts and a removal record exists on the raw collection; the curator's sibling dataset audited the same images with SHA-256, pHash and ResNet-50 embeddings and quarantined 6 conflicting-label images.
2. No model evaluation on a leakage-free split exists; the sibling dataset published group-aware splits with a leakage audit, but no model was benchmarked on them.
3. No classical baseline exists. The only model and all planned benchmarks are deep networks. There is no handcrafted-feature model to tell a practitioner what a lightweight, CPU-only, explainable model can do.
4. No multi-model comparison exists. One single-model baseline is the whole literature on this collection.
5. No macro-F1 headline or per-class analysis exists. The only number is weighted F1, which hides minority-class failure on a 4.84-to-1 imbalanced collection, and there is no analysis of the Vitiligo (depigmentation) vs Hyperpigmentation (dark patches) pair, the most visually confusable pair in this collection.

This work addresses all five, within the limits stated in §5.2: a full md5 and average-hash duplicate audit with corrected exact counts; a duplicate-group-aware split (whose original version leaks, measured in §5.6, and whose corrected version does not under the stated definition); a handcrafted-feature model with a six-model comparison on both splits; a macro-F1 headline with a full per-class report and confidence intervals; and a CPU-only pipeline.

## 4. Innovation

1. First published duplicate audit with exact per-class counts and a full removal record on the raw collection (see §5.6 for the corrected counts). Every file is md5-hashed and average-hashed: 437 exact-MD5 extra files, 816 identical average-hash groups (1,132 extra files), and 107,885 near-duplicate pairs (Hamming 0–4) are counted under the corrected enumeration, and 2,028 distinct files are removed with exact per-class counts. The original split's stored counts (1,436 removed; 8,355 kept; 6,450 groups) are retained in the text only as the values the incomplete enumeration produced, labelled as such.
2. First model benchmark evaluated on a duplicate-group-aware split derived independently from the raw collection. The original split built from the incomplete enumeration leaks (see §5.6); only the corrected split has 0 true pairs spanning splits under the Hamming ≤ 4 definition.
3. First handcrafted-feature model and first full multi-model comparison on this collection. 27 features per image — RGB/HSV/LAB colour statistics, Sobel edge density and uniform-LBP texture histograms — fed to LogisticRegression, SVM RBF, RandomForest, XGBoost and MLP, plus a regularised SVM refit. No deep learning, no GPU.
4. First macro-F1 headline and per-class analysis on this collection. With 6 imbalanced classes, the report leads with macro-F1 (0.8262 original split; 0.7801 corrected split) alongside accuracy, and analyses the Vitiligo vs Hyperpigmentation confusion explicitly.
5. Lightweight, rerunnable pipeline. The full run needs only the standard scientific Python stack on CPU; feature extraction takes 403.7 seconds for 8,355 images in the published run and the kept model trains in seconds at prediction time. The final corrected notebook adds a nested group-aware cross-validation with a locked holdout (§5.7), a multi-model comparison on the corrected split (§7.7), ablation and permutation importance (§7.7), calibration (§5.8) and per-class confidence intervals (§7.2) — all executed, not promised.

What this work does NOT claim: it is not the first model on this dataset (DeLong's embedding baseline exists), not the first duplicate-group-aware split (the curator's sibling dataset published grouped splits first), not the most accurate (0.971 is reported elsewhere, plausibly leakage-inflated), and not a clinical-grade diagnostic — the labels are unverified and the photos are a multi-source collection, not a controlled clinical set. Its defensible novelty is dataset-specific and methodological — a leakage-measured classical baseline and audit for one heavily duplicated collection — not algorithmic, architectural or clinical.

## 5. Methodology

### 5.1 Pipeline

Inventory and counts → file-size and dimension checks → readability check → exact-duplicate audit by md5 → near-duplicate audit by average hash (Hamming 0–4, exact enumeration) → removal with exact counts → RGB/HSV/LAB/texture EDA → duplicate-group split (GroupShuffleSplit) → 27-feature extraction on the clean set → train-only scaler fit (with the pre-CV scaler caveat in §5.2; the redesign in §5.7 puts the scaler inside a `Pipeline` in every fold) → 6-model comparison with 3-fold StratifiedKFold CV on the training set only → best-model selection → regularised refit (SVM C=1.0, work notebook only) → learning curve and overfit check → final test evaluation → confusion analysis → per-class F1 analysis → 3-sample prediction demo → corrected-split re-run (exact enumeration, corrected RGB indexing) → tightened-similarity redesign (Hamming ≤ 2 with a group-size cap of 50) → nested group-aware CV with a locked holdout, 3 seeds (§5.7) → multi-model comparison, ablation, calibration and confidence intervals on the corrected split (§7.7).

### 5.2 Disclosed defects and limitations — read this before the results

**Test set used for selection.** The model was selected by held-out test accuracy (work notebook cell 30), the regularised refit was triggered by the train–test gap (cell 33), and the quality gate was evaluated on test. There is no untouched holdout for the selected model anywhere in the original study. The reported test numbers are therefore selection-influenced. The mitigating fact is that selection by cross-validation would pick the same winner (CV ranking SVM 0.8581 > XGBoost 0.8553 > MLP 0.8397 > RandomForest 0.8391 > LogisticRegression 0.7644), so selection did not change which model was kept; it inflates how good the kept model looks. A bootstrap winner's-curse estimate (audit-computed, 2,000 resamples) puts the expected inflation at +0.14 accuracy points (95th percentile +2.63) and +0.34 macro-F1 points (95th percentile +3.37). The selection-free estimate for the fixed C=10 settings is the CV mean (0.8582 published / 0.8581 local), which leads the results presentation. A nested group-aware cross-validation with a locked holdout is the required fix (see §5.7), executed in the final notebook.

**The original split leaks.** The split was designed to be duplicate-group-aware, but exact re-enumeration shows the original split leaks: 11,737 true near-duplicate pairs span the splits, and 96 of 533 test images (18.0%) have a near-duplicate in training. On the 437 test images with no near-duplicate in training the SVM scores accuracy 0.8330 and macro-F1 0.7981, so the headline 0.8555 / 0.8262 is inflated by about 2.3 accuracy points (about 2.8 macro-F1 points). The coherent worst-case floor (all 92 leaked-correct predictions flipped wrong) is accuracy 0.6829 / macro-F1 0.6710. The leak-free-subset score is slightly pessimistic — flagged images are the easiest images, so removing them makes the remaining set harder than a fresh random test set would be — which strengthens, not weakens, the honesty of the figure. The corrected split has 0 true pairs spanning splits under the same Hamming ≤ 4 definition. The split is leakage-free under the Hamming ≤ 4 image-similarity definition on the corrected split only; patient independence is unverifiable (no patient IDs).

**Provenance of the final model (P56-2, resolved in Phase 12).** The work notebook (`61-facial-skin-conditions-full-5models-executed.ipynb`, 37 cells, executed 5 Dec 2026 16:30) selects SVM C=10 by test accuracy in cell 31, then its cell 34 refit — triggered by the train–test gap of 0.0812 exceeding the notebook's own 0.05 flag — reassigns the best model to the regularised SVM C=1.0, so its cell-35 stored output records the final model as SVM C=1.0 (test 0.8236, macro-F1 0.7973), and its cell 36 writes `results_summary.csv` with `final_best_model` = "SVM RBF (C=1.0, balanced)", `final_test_acc` 0.8236 and all `kept_in_final_notebook` flags False. Both on-disk copies of `results_summary.csv` (mtime 5 Dec 2026 16:34:59) differ from that write: their `final_*` columns record SVM C=10 (test 0.8555, macro-F1 0.8262), the C=10 row is flagged kept, and the C=1.0 refit is appended as a sixth row. The edit step is recoverable from the project's own `verification_log.md` (6 Dec 2026): the builder had kept the regularised C=1.0 SVM because the C=10 gap exceeded its own 0.05 threshold; that threshold is not a user rule, and CV agrees with test for C=10, so the CSV's `final_best_model` and kept flags were updated to C=10, the C=1.0 refit was added as a sixth row, `select_final.py` was re-run, and the final notebook was re-executed and copied to the deliverable. No script on disk performs that edit (`select_final.py` only reads the CSV's `final_best_model` column; `build_notebook.py` writes the C=1.0 version) — the edit was manual, and its reason and timing are recorded in the verification log. **The final model for this paper is SVM RBF C=10, chosen for the single stated reason used consistently throughout this report: it is the highest point estimate among the six models.** The top-level `results_summary.csv` kept row carries the local-run CV (0.8581 ± 0.0055); the staged `github/results_summary.csv` kept row carries the published-run CV (0.8582 ± 0.0053); the two files differ in that row only.

**Five of six model rows are local-run values.** The published run's printed outputs cover only the kept model. The staged `results_summary.csv` is built from the local run's file with only the kept model's row updated to the published values (CV 0.8582 ± 0.0053). The other five rows (XGBoost, MLP, RandomForest, LogisticRegression, SVM RBF C=1.0 regularised refit) are the full local run's values — the published run wrote no `results_summary.csv` output file and printed no scores for them. The local and published runs agree on the kept model to four decimals on every metric except the CV third fold (0.8519 published vs 0.8514 local), so the local rows are the best available values for the other models, labelled as such here and in Section 5.4. Since Phase 5 of this audit, the five non-kept rows are verified local-run values, reproduced exactly (0.0000 deltas, including every CV fold) by independent refit from cached features — not merely asserted ones.

**Figures are the published run's; stored notebook outputs are the local run's.** The eight figures in `figures/` are the published run's own output plots. The staged notebook's stored text outputs and inline images are the local verification run's transcript (CV 0.8581, folds 0.8648 / 0.8579 / 0.8514). The published run's transcript shows CV 0.8582, folds 0.8648 / 0.8579 / 0.8519. The demo is identical in both runs (2 of 3, same three samples). The model numbers in this report are the published run's; local-run numbers appear only where explicitly labelled as such. The final corrected notebook re-exports all figures at 300 dpi (§5.9).

**Train–test gap above the notebook's own 0.05 flag.** Cell 30 prints "gap above 0.05, model shows overfitting" because the kept model's gap is 0.0812. The regularised C=1.0 refit (work notebook, local run) cuts the gap to 0.0441 but costs 3.19 points of test accuracy (0.8236 vs 0.8555) and 2.89 points of macro-F1 (0.7973 vs 0.8262). The kept model is C=10 because it is the highest point estimate among the six models; its CV (0.8582) agrees with its test score (0.8555). The refit trades 3.19 points of test accuracy and 2.89 points of macro-F1 for a gap below the notebook's 0.05 flag. CV–test agreement does not rule out leakage (see §5.5).

**Unverified labels.** The dataset page warns that labels, authenticity and duplicate status are not verified. The audit removes duplicates but cannot verify that a label is correct. No image carries two different labels exactly (0 cross-class MD5 matches), but 5,926 true near-duplicate pairs sit in different classes — near-identical images labelled differently cap what any model can score. The per-class F1 values in Section 7.2 partly reflect that, not model error alone.

**Pre-CV scaler fit.** The scaler is fitted on the full training set before CV, so fold statistics include the held-out fold. The audit quantified the effect as negligible (+0.0001 original / +0.0003 corrected accuracy), so this is a disclosure item, not a re-run item — but the report's "fitted on the training set only" (§5.4/§5.5/§8) needs this caveat, and the fix (a `Pipeline` inside CV) is used in the final notebook's redesign (§5.7) and corrected-split comparison (§7.7).

**CV "±" is a population standard deviation.** Reported ±0.0055 local / ±0.0053 published; the sample standard deviation is 0.0067 / 0.0065. Both values are stated wherever the ± appears in this report.

**The regularised refit exists only in the work notebook.** §5.1 lists the regularised refit inline; the final notebook trains only the kept model. The refit is recorded in `results_summary.csv` and §7.5, not in the final notebook.

**Two benign run-time notices in the published run.** A scikit-image `local_binary_pattern` float-image UserWarning (cells 18/24) and a matplotlib `set_ticklabels` notice (cell 20). Neither affects the numbers. The corrected notebook fixes the `set_ticklabels` warning.

**LBP and edge EDA are sampled.** LBP histograms and edge density are computed on the first 400 kept images per class, not the full set; RGB, HSV and LAB statistics use all kept images. Sorted order correlates with source/series, so the subsample may not represent the class; the `n_sampled` column discloses the 400.

**Per-class reports exist only for the kept model in the work notebook.** The other five models have no per-class table and no weighted-F1 in the work notebook; the comparison is accuracy/macro-F1 only. The final notebook adds per-class tables for all six models on the corrected split (§7.7).

**Same-person leakage is unbounded and unmeasurable.** Patient independence cannot be verified: no patient or lesion identifiers exist, so the same person could appear in train and test. The leakage figures in this paper cover image similarity only; same-person leakage is unbounded and unmeasurable from this data.

**Label ground truth.** Labels are unverified uploader folder labels with no clinical ground truth. The model sorts photos; it does not diagnose.

**External validation and subgroup analysis.** Single collection, single split lineage, no external validation, no subgroup or fairness analysis possible from the data as supplied. Performance on other populations, skin tones and acquisition settings is unknown.

### 5.3 Features

27 features per image. Every image is resized to 64×64 (BILINEAR) before extraction: 6 RGB statistics (channel means and spreads), 5 HSV statistics (H/S/V means, S/V spreads), 5 LAB statistics (L/a/b means, a/b spreads), 1 Sobel edge-density mean on the greyscale image, and 10 uniform-LBP histogram bins (8 points, radius 1, greyscale). The feature matrix has 8,355 rows and 0 missing values on the original split (30 columns including file, class and split), and 7,763 rows and 0 missing values on the corrected split. The scaler (StandardScaler) is fitted on the training set only (with the pre-CV caveat in §5.2).

Feature distributions over the full clean set (published run, original split, 8,355 images):

| Feature | Mean | Std | Min | Max |
|---|---|---|---|---|
| R_mean | 141.552 | 41.206 | 18.412 | 253.283 |
| G_mean | 113.540 | 35.072 | 16.561 | 219.688 |
| B_mean | 99.507 | 35.775 | 10.906 | 233.372 |
| R_std | 63.267 | 21.681 | 2.549 | 118.472 |
| G_std | 56.355 | 19.039 | 3.932 | 113.978 |
| B_std | 53.419 | 19.504 | 4.137 | 113.163 |
| H_mean | 0.183 | 0.178 | 0.000 | 0.961 |
| S_mean | 0.319 | 0.142 | 0.000 | 0.903 |
| V_mean | 0.563 | 0.159 | 0.080 | 0.993 |
| S_std | 0.161 | 0.071 | 0.000 | 0.444 |
| V_std | 0.249 | 0.085 | 0.010 | 0.465 |
| L_mean | 49.141 | 14.197 | 7.113 | 87.981 |
| a_mean | 9.324 | 7.073 | -18.451 | 54.785 |
| b_mean | 12.054 | 9.978 | -42.739 | 67.362 |
| a_std | 6.885 | 3.361 | 0.001 | 35.066 |
| b_std | 8.762 | 4.002 | 0.001 | 45.791 |
| edge_mean | 0.062 | 0.025 | 0.009 | 0.153 |
| lbp_bin_0 | 0.035 | 0.015 | 0.004 | 0.155 |
| lbp_bin_1 | 0.056 | 0.015 | 0.006 | 0.142 |
| lbp_bin_2 | 0.058 | 0.016 | 0.006 | 0.108 |
| lbp_bin_3 | 0.141 | 0.026 | 0.029 | 0.214 |
| lbp_bin_4 | 0.291 | 0.077 | 0.039 | 0.588 |
| lbp_bin_5 | 0.138 | 0.025 | 0.045 | 0.296 |
| lbp_bin_6 | 0.052 | 0.015 | 0.006 | 0.104 |
| lbp_bin_7 | 0.050 | 0.013 | 0.009 | 0.119 |
| lbp_bin_8 | 0.108 | 0.108 | 0.009 | 0.803 |
| lbp_bin_9 | 0.070 | 0.026 | 0.010 | 0.237 |

### 5.4 Models and selection

Six models were tried on the same clean split with the same train-only scaler: LogisticRegression (standardised, class_weight=balanced, max_iter=1000), SVM RBF (C=10.0, gamma=scale, class_weight=balanced), SVM RBF (C=1.0, class_weight=balanced — regularised refit), RandomForest (300 trees, class_weight=balanced_subsample), XGBoost (300 trees, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8), MLP (hidden layers 128/64, max_iter=500, early stopping). Selection was by held-out test accuracy with macro-F1 as the headline metric — see the test-selection disclosure in §5.2. The final notebook keeps only the SVM RBF C=10 — the highest point estimate among the six models. The SVM's advantage over the next-best model (XGBoost, test 0.8330, macro-F1 0.8027) is not statistically significant (McNemar p=0.14; CV gap 0.28 points). After Bonferroni correction for the 5 comparisons (α=0.01) only RandomForest and LogisticRegression differ significantly from the SVM. "Highest point estimate" is the strongest supportable wording. The regularised C=1.0 refit was run in the work notebook and is recorded in `results_summary.csv`; the final notebook trains only the kept model.

The staged `results_summary.csv` is built from the local run's file. Its kept-model row is the published run's own measurement (CV 0.8582 ± 0.0053, folds 0.8648 / 0.8579 / 0.8519). The other five rows are the full local run's values, unchanged — the published run printed no scores for them and wrote no results file. They are labelled as local-run values wherever they appear in this report. For the provenance of the `final_*` columns, see §5.2.

### 5.5 Cross-validation and the overfit check

3-fold StratifiedKFold cross-validation (shuffle, seed 42), fitted on the training set only, scaler fitted on the training set only (with the pre-CV caveat in §5.2). The learning curve (5 points, 10% to 100% of the training fold) and the train–CV gap decide the overfit verdict. The SVM RBF C=10 trains at 0.9367 and tests at 0.8555, a gap of 0.0812 — the model memorises part of the training set. Its CV (0.8582) agrees with its test score (0.8555), so the gap is consistent with train memorisation, but CV–test agreement does not rule out leakage (see below). The C=1.0 refit narrows the gap to 0.0441 at the cost of test accuracy (Section 7.5).

CV–test agreement for the other models (local run) is tight — SVM C=10 0.0025, XGBoost 0.0223, MLP 0.0161, RandomForest 0.0361, LogisticRegression 0.0326 (numbers verified) — but agreement between two estimates cannot certify absence of leakage: the CV folds are computed on the training set, and 5,175 true near-duplicate pairs span train–val, so the CV estimate is itself inflated by leaked near-duplicates. No leakage conclusion is drawn from CV–test agreement anywhere in this report.

### 5.6 The duplicate audit (not a result)

The audit is a cleaning step, not a model result. Every file is md5-hashed (9,791 files) and average-hashed. Exact enumeration finds 107,885 near-duplicate pairs (Hamming 0–4): within-class 101,959, cross-class 5,926; by Hamming distance 0: 8,272; 1: 12,443; 2: 20,098; 3: 28,089; 4: 38,983. The earlier reported count of 13,867 pairs was incomplete: the enumeration skipped hash buckets with more than 200 members and missed 94,018 pairs (87%). Under the corrected enumeration the removal rule deletes 2,028 files (identical average-hash 1,132; cross-class near-duplicate 1,014; exact MD5 437) and the clean set is 7,763 images in 5,449 groups, split 6,258 / 442 / 1,063. The original split's stored counts (1,436 removed; 8,355 kept; 6,450 groups) are retained in the text only as the values the incomplete enumeration produced, labelled as such. The MD5 counts (437 groups / 437 extra files, 0 cross-class) are correct and stay unchanged.

Three removals follow under the corrected rule: (1) 437 exact-MD5 extra copies within a class; (2) 1,132 extra copies in within-class identical average-hash groups; (3) 1,014 extra copies in cross-class near-duplicate groups (2,028 distinct files; the removal file carries 2,583 file-and-reason rows). The remaining 7,763 images are linked into 5,449 connected duplicate groups and split by group. A score measured on the uncleaned collection with a random split would be inflated by those leaked copies — that is a plausible explanation for the 0.971 reported elsewhere on this collection; it is an inference, not a measurement — the experiment that would test it (re-running both pipelines on both splits) has not been done.

The 1,436-vs-6 removal discrepancy with the sibling dataset is reconciled as follows: the sibling quarantines only conflicting-label images (6) and confines the rest to a single split, while Project 61 deletes every detected duplicate (delete-vs-confine philosophy), uses a wider hash net (Hamming ≤ 4 with transitive chaining, no embedding gate), and therefore removes far more files. A substantial share of the removed files are distinct images caught by coarse-hash chaining, not true duplicates: even with exact enumeration, Hamming ≤ 4 with transitive closure produces a 2,451-image component spanning all 6 classes and all 3 splits in the true graph, and in the corrected run the largest group is still 847 Acne images (all forced into train) while a 578-image Normal Skin group landed wholly in test — which is why the corrected test set is 65.6% Normal Skin. The corrected split is leak-free only under the stated Hamming ≤ 4 rule.

### 5.7 Tightened similarity definition and nested group-aware CV with a locked holdout (final notebook, executed)

**Similarity definition (S2).** Before any new split, the similarity definition was tightened: Hamming ≤ 2 on the 8×8 average hash (40,813 pairs: within-class 39,716, cross-class 1,097) with no transitive chaining beyond a group-size cap of 50 (components larger than 50 are split into sorted chunks of at most 50). No embedding model is available locally (no torch / pretrained weights on this machine), so the sibling's pHash + ResNet-50 embedding gate could not be used; the Hamming ≤ 2 rule with the cap is the fallback, and its limits are stated honestly: Hamming ≤ 2 is still a coarse image-similarity rule, it cannot detect same-person leakage, and the cap splits genuinely large duplicate components by sorted order rather than by visual inspection. Under the tightened rule the removal deletes 1325 files and the clean set is 8466 images in 6986 capped groups. Removal reasons (file-and-reason rows; a file may carry more than one reason): within-class identical average-hash 1,132; exact MD5 duplicate 437; cross-class near-duplicate 252. The largest uncapped component is 341 images (4.03% of the clean set); after capping, the largest group is 50 images (0.59% of the clean set), below the 2% check. Features for the 703 S2-kept files absent from the corrected-split feature cache were extracted in-notebook with the same extractor (23.6 s); the S2 feature matrix has 8466 rows and 0 missing values.

**Nested design (S1).** Outer split (seeds 42, 43, 44): group-aware 80/20 split of the tightened clean set into development and locked holdout, with a class-share check (a draw is rejected if any class's holdout share differs from its overall share by more than 3 points; the seed-44 draw failed the check at 3.96 points and was replaced by the deterministic retry attempt 2044, which passed). Inner loop (model selection, development set only): 3-fold group-aware CV (GroupKFold) over the development set; all six models plus the SVM C grid {0.1, 1, 10}; selection by inner-CV macro-F1; the scaler goes inside a `Pipeline` in every fold (fixing the pre-CV scaler issue). Outer evaluation: the selected model is refit on the full development set and evaluated once on the locked holdout. Results are in §7.8. The quality gate (macro-F1 ≥ 0.90, restated from the accuracy gate) is evaluated on the holdout only.

### 5.8 Calibration (final notebook, executed)

Calibration was missing from the project (SVC probability=False, no probabilities stored). The final notebook adds it with `CalibratedClassifierCV` (sigmoid/Platt scaling, cv=3) — not `SVC(probability=True)`, which is deprecated in scikit-learn 1.9. Results are in §7.7. The project-produced `CalibratedClassifierCV` numbers disagree with the audit-computed Platt numbers (ECE 0.0297 original / 0.0351 corrected; Brier 0.2079 / 0.1533; log-loss 0.4159 / 0.3106): the disagreement is investigated in §7.7 and is a property of the two Platt variants (one-vs-rest sigmoid vs libsvm's pairwise-coupled Platt), not an arithmetic error — the notebook's ECE code was verified by reproducing the audit's numbers exactly with `SVC(probability=True)` (Brier 0.1533, log-loss 0.3106, ECE 0.0351 on the corrected split). The audit numbers remain labelled audit-computed wherever they appear.

### 5.9 Figures

All 8 figures are re-exported at 300 dpi from the final notebook run, with figure numbers and captions stating n, data source and run in this report. The corrected RGB figure replaces the published one (see §6.3). A ninth figure, the calibration reliability diagram, is added. The top-level (local-run) figure set is labelled as such wherever it appears. The export step (final notebook cells, `dpi=300` in every `savefig`) is documented in §12.

## 6. Dataset

The dataset is a real-image collection of facial skin conditions (shanmukhadattaboda/facial-skin-conditions-real-image-collection, updated 2026-10-29, Version 2): 9,791 images in 6 classes, about 2.83 GB as a zip. Licence unestablished: no licence is stated on disk, in the archive, or in the retrieved Kaggle dataset page text, and the dataset page states that original creators retain their applicable rights and that redistribution rights must be checked before any public release. Research and educational use only; redistribution requires per-source checks against the original providers' terms (ISIC, SCIN, ACNE04, Figshare/Mendeley, Roboflow). Not for clinical use. The classes mix facial acne photos, skin-lesion photos and other skin-condition photos from several sources, at very different resolutions and compressions — Acne files have a median size of 1,619 KB while Normal Skin files have a median of 42 KB. All files are JPG except Acne, which is JPEG. 0 images are unreadable.

| Class | Folder | Files | Extensions | Share |
|---|---|---|---|---|
| Acne | Acne | 1,457 | .jpeg | 14.88% |
| Fungal Infection | Fungal_infection | 576 | .jpg | 5.88% |
| Hyperpigmentation | Hyper_Pigmentation | 1,077 | .jpg | 11.00% |
| Normal Skin | Normal_Skin | 2,792 | .jpg | 28.52% |
| Skin Cancer / Lesions | Skin_cancer | 1,597 | .jpg | 16.31% |
| Vitiligo | Vitiligo | 2,292 | .jpg | 23.41% |
| Total | | 9,791 | | 100.00% |

File sizes vary enormously by class (KB):

| Class | Min KB | Median KB | Mean KB | Max KB | Under 5 KB | Under 20 KB |
|---|---|---|---|---|---|---|
| Acne | 5.4 | 1,619.3 | 1,432.8 | 2,572.0 | 0 | 42 |
| Fungal Infection | 11.8 | 26.4 | 156.5 | 7,923.8 | 0 | 130 |
| Hyperpigmentation | 14.3 | 36.8 | 184.1 | 1,842.3 | 0 | 16 |
| Normal Skin | 9.7 | 42.1 | 43.2 | 87.0 | 0 | 34 |
| Skin Cancer / Lesions | 3.5 | 152.9 | 328.8 | 1,304.6 | 9 | 64 |
| Vitiligo | 19.9 | 35.0 | 38.4 | 1,197.1 | 0 | 2 |

Image dimensions vary just as much. Overall width ranges 143–5,184 px and height 152–5,184 px. Normal Skin is uniformly 640×640; Hyperpigmentation and Vitiligo are mostly square (87.9% and 99.3%); Acne and Skin Cancer are almost never square (0.5% and 0.3%) and reach 5,184 px wide. Because sizes vary, every image is resized to 64×64 before feature extraction — no image is used at native size.

| Class | Width min | Width median | Width max | Height min | Height median | Height max | Square % |
|---|---|---|---|---|---|---|---|
| Acne | 143 | 3,112 | 5,184 | 155 | 3,456 | 3,456 | 0.5 |
| Fungal Infection | 224 | 224 | 4,096 | 222 | 224 | 4,096 | 51.7 |
| Hyperpigmentation | 640 | 640 | 3,456 | 640 | 640 | 5,184 | 87.9 |
| Normal Skin | 640 | 640 | 640 | 640 | 640 | 640 | 100.0 |
| Skin Cancer / Lesions | 162 | 1,920 | 4,128 | 152 | 1,080 | 4,032 | 0.3 |
| Vitiligo | 425 | 640 | 3,296 | 319 | 640 | 2,524 | 99.3 |

### 6.1 Noise audit (exact counts)

| Check | Result |
|---|---|
| Readable images | 9,791 of 9,791 |
| Unreadable images | 0 |
| Exact MD5 duplicate groups within a class | 437 groups, 437 extra files |
| MD5 hashes appearing in more than one class | 0 |
| Identical average-hash groups within a class | 816 groups, 1,132 extra files |
| Near-duplicate pairs (Hamming 0–4), exact enumeration | 107,885 (within-class 101,959, cross-class 5,926) |
| Near-duplicate pairs by Hamming distance | 0: 8,272; 1: 12,443; 2: 20,098; 3: 28,089; 4: 38,983 |
| Distinct files removed in total (corrected rule) | 2,028 |
| File-and-reason rows in removed_files.csv (corrected run) | 2,583 |
| Removed: within-class identical average-hash | 1,132 |
| Removed: cross-class near-duplicate | 1,014 |
| Removed: exact MD5 duplicate | 437 |
| NaN values in the 27-feature matrix | 0 |

The original split's stored counts (13,867 pairs; 1,436 removed; 8,355 kept; 6,450 groups; per-Hamming 0: 1,151; 1: 1,428; 2: 2,478; 3: 3,708; 4: 5,102; removal reasons 866 / 560 / 437) are the values the incomplete enumeration produced, labelled as such.

### 6.2 Clean set and split

After removing the 2,028 duplicates under the corrected rule, the clean set is 7,763 images. The split is by duplicate group (5,449 groups, GroupShuffleSplit, seed 42): train 6,258 / validation 442 / test 1,063, all 6 classes in every split. The original split (incomplete enumeration) was 8,355 images, 6,450 groups, train 6,968 / validation 854 / test 533.

| Class | Original | Removed (corrected) | Kept (corrected) | Kept share | Imbalance vs smallest |
|---|---|---|---|---|---|
| Acne | 1,457 | 162 | 1,295 | 16.68% | 2.88 |
| Fungal Infection | 576 | 126 | 450 | 5.80% | 1.00 |
| Hyperpigmentation | 1,077 | 216 | 861 | 11.09% | 1.91 |
| Normal Skin | 2,792 | 837 | 1,955 | 25.18% | 4.34 |
| Skin Cancer / Lesions | 1,597 | 346 | 1,251 | 16.11% | 2.78 |
| Vitiligo | 2,292 | 341 | 1,951 | 25.13% | 4.34 |
| Total | 9,791 | 2,028 | 7,763 | 100.00% | 4.34 |

Corrected split by class:

| Class | Test | Train | Val |
|---|---|---|---|
| Acne | 44 | 1,217 | 34 |
| Fungal Infection | 40 | 379 | 31 |
| Hyperpigmentation | 50 | 753 | 58 |
| Normal Skin | 697 | 1,170 | 88 |
| Skin Cancer / Lesions | 75 | 1,098 | 78 |
| Vitiligo | 157 | 1,641 | 153 |
| Total | 1,063 | 6,258 | 442 |

Normal Skin loses the most files in absolute terms (837) because it is the largest class; Fungal Infection loses the largest share (126 of 576, 21.9%). The corrected test set is 65.6% Normal Skin (697/1,063) because a 578-image Normal Skin group landed wholly in test — see §7.7 for why the corrected accuracy must not lead. The corrected validation set is too small and lopsided for selection (n=442; Acne 34, Fungal 31; Vitiligo 34.6%); its macro-F1 (0.8273) sits above the corrected test macro-F1 (0.7801). No selection decision should rest on the corrected validation set alone.

Original split by class (incomplete enumeration; retained for traceability):

| Class | Test | Train | Val |
|---|---|---|---|
| Acne | 70 | 897 | 367 |
| Fungal Infection | 29 | 397 | 33 |
| Hyperpigmentation | 63 | 748 | 74 |
| Normal Skin | 144 | 1,943 | 133 |
| Skin Cancer / Lesions | 91 | 1,240 | 78 |
| Vitiligo | 136 | 1,743 | 169 |
| Total | 533 | 6,968 | 854 |

### 6.3 EDA — what separates the classes

The EDA statistics below are from the final corrected notebook's executed outputs (corrected split, 7,763 kept images). RGB, HSV and LAB statistics use all kept images (resized to 64×64); LBP texture and edge density use the first 400 kept images per class.

Mean RGB channel values by class (0–255 scale) — corrected values; the values previously reported in this table were computed with wrong array indexing (image columns instead of channels) and have been corrected; the model features were unaffected because they use correct per-image indexing:

| Class | R_mean | R_std | G_mean | G_std | B_mean | B_std |
|---|---|---|---|---|---|---|
| Acne | 117.4 | 70.3 | 92.7 | 56.5 | 75.6 | 50.4 |
| Fungal Infection | 146.5 | 52.1 | 109.9 | 43.4 | 97.9 | 43.0 |
| Hyperpigmentation | 152.7 | 63.9 | 115.0 | 54.2 | 96.5 | 51.8 |
| Normal Skin | 119.1 | 88.9 | 102.5 | 80.6 | 94.2 | 77.9 |
| Skin Cancer / Lesions | 184.9 | 51.3 | 148.3 | 47.4 | 135.0 | 49.4 |
| Vitiligo | 148.8 | 80.0 | 117.7 | 74.8 | 101.4 | 74.9 |

Skin Cancer / Lesions is the brightest class in every channel (R 184.9, G 148.3, B 135.0). Acne is the darkest in red (R 117.4) and in green and blue (G 92.7, B 75.6). The R channel separates the classes most (range 117.4–184.9), but the classes overlap heavily on every channel — colour alone does not separate them.

HSV means and spreads by class (corrected split):

| Class | H_mean | S_mean | V_mean | S_std | V_std |
|---|---|---|---|---|---|
| Acne | 0.132 | 0.357 | 0.464 | 0.168 | 0.276 |
| Fungal Infection | 0.232 | 0.360 | 0.578 | 0.146 | 0.202 |
| Hyperpigmentation | 0.116 | 0.376 | 0.602 | 0.186 | 0.249 |
| Normal Skin | 0.156 | 0.219 | 0.477 | 0.221 | 0.351 |
| Skin Cancer / Lesions | 0.298 | 0.311 | 0.732 | 0.164 | 0.200 |
| Vitiligo | 0.190 | 0.379 | 0.596 | 0.284 | 0.309 |

Skin Cancer has the highest hue (0.298) and the highest brightness (V 0.732); Acne has the lowest brightness (V 0.464). Vitiligo is the most saturated (S 0.379); Normal Skin the least (S 0.219).

LAB means and spreads by class (corrected split):

| Class | L_mean | a_mean | b_mean | a_std | b_std |
|---|---|---|---|---|---|
| Acne | 40.3 | 7.50 | 13.35 | 7.84 | 10.57 |
| Fungal Infection | 49.3 | 12.99 | 12.42 | 8.25 | 10.41 |
| Hyperpigmentation | 51.0 | 12.56 | 16.07 | 8.82 | 11.38 |
| Normal Skin | 43.2 | 5.53 | 7.12 | 8.78 | 10.93 |
| Skin Cancer / Lesions | 64.1 | 12.36 | 12.41 | 9.50 | 16.02 |
| Vitiligo | 51.2 | 10.73 | 14.16 | 13.32 | 16.48 |

Lightness (L) separates Skin Cancer (64.1, brightest) from Acne (40.3, darkest). Redness (a*) is highest for Fungal Infection (12.99) and lowest for Normal Skin (5.53); yellowness (b*) is highest for Hyperpigmentation (16.07) and lowest for Normal Skin (7.12).

Texture (first 400 kept images per class, 64×64): uniform-LBP histogram bins and Sobel edge density (corrected split).

| Class | lbp_0 | lbp_1 | lbp_2 | lbp_3 | lbp_4 | lbp_5 | lbp_6 | lbp_7 | lbp_8 | lbp_9 | Edge mean | Edge std |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Acne | 0.021 | 0.046 | 0.049 | 0.151 | 0.301 | 0.181 | 0.060 | 0.054 | 0.073 | 0.063 | 0.0497 | 0.0098 |
| Fungal Infection | 0.041 | 0.063 | 0.062 | 0.136 | 0.238 | 0.155 | 0.073 | 0.063 | 0.071 | 0.099 | 0.0359 | 0.0129 |
| Hyperpigmentation | 0.026 | 0.054 | 0.050 | 0.141 | 0.299 | 0.166 | 0.062 | 0.054 | 0.073 | 0.074 | 0.0524 | 0.0183 |
| Normal Skin | 0.027 | 0.052 | 0.041 | 0.116 | 0.262 | 0.138 | 0.045 | 0.046 | 0.207 | 0.067 | 0.0771 | 0.0151 |
| Skin Cancer / Lesions | 0.036 | 0.059 | 0.058 | 0.138 | 0.259 | 0.158 | 0.075 | 0.060 | 0.060 | 0.096 | 0.0367 | 0.0128 |
| Vitiligo | 0.025 | 0.050 | 0.046 | 0.129 | 0.284 | 0.163 | 0.054 | 0.052 | 0.134 | 0.063 | 0.0825 | 0.0226 |

LBP bin 4 dominates every class (0.238–0.301). The one sharp texture signal is Normal Skin's bin 8 share (0.207, against 0.060–0.134 for the other classes) — smooth healthy skin has far more of that pattern. Edge density is highest for Vitiligo (0.0825) and Normal Skin (0.0771), lowest for Fungal Infection (0.0359) and Skin Cancer (0.0367). The separation comes from a mix of colour and texture, not from any single channel.

Figure 1 — Image width/height distribution (n=9,791, all images; final notebook run, 300 dpi). ![Image width/height distribution](figures/fig_width_height.png)

Figure 2 — Mean RGB channel values by class, corrected values (n=7,763 kept images, corrected split; final notebook run, 300 dpi). This figure replaces the published `fig_rgb_means.png`, which reproduced the wrong values. ![Mean RGB channel values by class](figures/fig_rgb_means.png)

Figure 3 — LAB centres by class (n=7,763 kept images, corrected split; final notebook run, 300 dpi). ![LAB centres by class](figures/fig_lab_centres.png)

Figure 4 — Texture (LBP + edge density) by class (first 400 kept images per class; final notebook run, 300 dpi). ![Texture (LBP + edge density) by class](figures/fig_texture.png)

Figure 5 — One sample image per class (kept images, arbitrary sorted indices 0/7; final notebook run, 300 dpi). ![One sample image per class](figures/fig_samples.png)

Figure 6 — Correlation between features (n=7,763, corrected split; final notebook run, 300 dpi). ![Correlation between features](figures/fig_feature_corr.png)

## 7. Results

All headline numbers in this section are from the published run (SVM RBF C=10 test 0.8555, CV 0.8582 ± 0.0053, demo 2 of 3, runtime 45 minutes 38 seconds) unless stated as local-run, corrected-split, or final-notebook values. A local verification run of the same notebook scored test 0.8555, CV 0.8581 ± 0.0055 (folds 0.8648, 0.8579, 0.8514), macro-F1 0.8262, weighted-F1 0.8560, demo 2 of 3 — the only difference is the CV third fold (0.8519 published vs 0.8514 local), from the library version (the published run uses scikit-learn 1.6.1, the local run 1.9.1), which changes the StratifiedKFold fold assignment slightly. The five other models' numbers in Section 7.1 are the full local run's values, labelled as such; the published run's printed outputs cover only the kept model (Section 5.2). The final corrected notebook re-runs the pipeline with exact duplicate enumeration and corrected RGB indexing (§7.7, §12).

### 7.1 Model comparison (original split)

| Model | Train | CV mean ± std (population / sample) | CV folds | Val | Test | Macro-F1 | Weighted-F1 |
|---|---|---|---|---|---|---|---|
| SVM RBF (C=10.0, gamma=scale, balanced) | 0.9367 | 0.8582 ± 0.0053 / 0.0065 | 0.8648, 0.8579, 0.8519 | 0.8794 | **0.8555** | **0.8262** | **0.8560** |
| XGBoost (300 trees, depth 6, lr 0.05) — local run | 0.9996 | 0.8553 ± 0.0074 | 0.8653, 0.8532, 0.8475 | 0.8759 | 0.8330 | 0.8027 | — |
| MLP (128, 64, early stopping) — local run | 0.9112 | 0.8397 ± 0.0092 | 0.8278, 0.8502, 0.8411 | 0.8794 | 0.8236 | 0.7923 | — |
| RandomForest (300 trees, balanced) — local run | 1.0000 | 0.8391 ± 0.0049 | 0.8455, 0.8334, 0.8385 | 0.8747 | 0.8030 | 0.7769 | — |
| LogisticRegression (standardised, balanced) — local run | 0.7704 | 0.7644 ± 0.0035 | 0.7693, 0.7615, 0.7623 | 0.8091 | 0.7317 | 0.6851 | — |
| SVM RBF (C=1.0, balanced, regularised refit) — local run | 0.8677 | 0.8288 ± 0.0072 | 0.8351, 0.8325, 0.8187 | 0.8630 | 0.8236 | 0.7973 | — |

Only the kept model's row is the published run's own measurement; the other five rows are the full local run's values (Section 5.4). Weighted-F1 is printed only for the kept model (its classification report); the work notebook's comparison table carries no weighted-F1 for the other models, so those cells are blank rather than guessed. The SVM RBF C=10 has the highest point estimate on test accuracy (0.8555) and macro-F1 (0.8262), and its CV (0.8582) is the highest of the six — but the advantage over XGBoost is not statistically significant (McNemar p=0.14; CV gap 0.28 points). XGBoost is second on test (0.8330) but trains at 0.9996 — it memorises more and generalises worse. RandomForest trains at 1.0000 and tests at 0.8030, the largest train–test gap of the six. LogisticRegression is the weakest by every metric (test 0.7317), which is notable because the only other published result on this collection uses logistic regression on deep embeddings (Section 3). No model reached 90% on the held-out test. Test accuracy 0.8555 carries Wilson 95% CI 0.823–0.883; macro-F1 0.8262 carries bootstrap 95% CI 0.785–0.863 (audit-computed, 2,000 resamples).

### 7.2 Classification report (SVM RBF C=10, original test set, n = 533, published run)

| Class | Precision [95% CI] | Recall [95% CI] | F1 [95% CI] | Support |
|---|---|---|---|---|
| Acne | 0.8235 [0.716, 0.896] | 0.8000 [0.692, 0.877] | 0.8116 [0.730, 0.877] | 70 |
| Fungal Infection | 0.6875 [0.514, 0.821] | 0.7586 [0.579, 0.878] | 0.7213 [0.567, 0.841] | 29 |
| Hyperpigmentation | 0.7077 [0.588, 0.804] | 0.7302 [0.610, 0.824] | 0.7188 [0.629, 0.798] | 63 |
| Normal Skin | 0.9318 [0.876, 0.964] | 0.8542 [0.787, 0.903] | 0.8913 [0.852, 0.926] | 144 |
| Skin Cancer / Lesions | 0.9062 [0.831, 0.950] | 0.9560 [0.892, 0.983] | 0.9305 [0.890, 0.965] | 91 |
| Vitiligo | 0.8714 [0.806, 0.917] | 0.8971 [0.835, 0.938] | 0.8841 [0.841, 0.922] | 136 |
| Accuracy | | | 0.8555 [0.823, 0.883] | 533 |
| Macro avg | 0.8214 | 0.8327 | 0.8262 [0.785, 0.863] | 533 |
| Weighted avg | 0.8580 | 0.8555 | 0.8560 | 533 |

Confidence intervals are audit-computed (bootstrap 2,000 resamples, seed 42; Wilson z=1.96), not project output, until the final notebook produces them — the final notebook produces them for the corrected split (§7.7). Best class: Skin Cancer / Lesions, F1 0.9305 (recall 0.9560 — only 4 of 91 test images missed). Worst classes: Hyperpigmentation, F1 0.7188 (lowest recall, 0.7302), and Fungal Infection, F1 0.7213 (lowest precision, 0.6875). Both are the smallest test classes (63 and 29 images). No ranking between Fungal (0.7213) and Hyperpigmentation (0.7188) is supportable: their CIs overlap almost completely. Fungal Infection's F1 CI spans 0.567–0.841 (0.27 wide) — its point estimate is compatible with anything from "worst class by far" to "mid-table". Normal Skin has the highest precision (0.9318) — the model rarely calls another condition healthy — and Vitiligo is second-best overall (F1 0.8841). All six classes score F1 above 0.70; none scores below it, which is why macro-F1 (0.8262) sits close to accuracy (0.8555) instead of far below it.

### 7.3 Confusion analysis

Full count table, original test (n=533; 77 errors, 14.5%). Rows = true class, columns = predicted. Order: Acne, Fungal, Hyperpigmentation, Normal Skin, Skin Cancer/Lesions, Vitiligo. (The confusion-matrix figure below the corrected table, Figure 7, shows the corrected split.)

| True \ Pred | Acne | Fungal | Hyper | Normal | Cancer | Vitiligo | Errors |
|---|---|---|---|---|---|---|---|
| Acne (70) | **56** | 2 | 7 | 3 | 1 | 1 | 14 |
| Fungal (29) | 2 | **22** | 2 | 0 | 3 | 0 | 7 |
| Hyperpigmentation (63) | 2 | 6 | **46** | 1 | 4 | 4 | 17 |
| Normal Skin (144) | 5 | 0 | 3 | **123** | 0 | 13 | 21 |
| Skin Cancer (91) | 0 | 2 | 2 | 0 | **87** | 0 | 4 |
| Vitiligo (136) | 3 | 0 | 5 | 5 | 1 | **122** | 14 |

Largest single off-diagonal cells: Normal Skin → Vitiligo 13; Acne → Hyperpigmentation 7; Hyperpigmentation → Fungal Infection 6; Vitiligo → Normal Skin 5; Vitiligo → Hyperpigmentation 5; Normal Skin → Acne 5.

What the precision and recall pattern shows: Fungal Infection has the lowest precision (0.6875), so images the model calls Fungal are the least trustworthy — about 3 in 10 predicted-Fungal images are really another condition. Hyperpigmentation has the lowest recall (0.7302), so true Hyperpigmentation images are the most often predicted as something else. Skin Cancer has the highest recall (0.9560) and Normal Skin the highest precision (0.9318). One confusion is observed directly in the demo (Section 9): a Hyperpigmentation image predicted as Acne. Vitiligo vs Hyperpigmentation is the most visually confusable pair in this collection (9 images cross between them: Vitiligo → Hyperpigmentation 5, Hyperpigmentation → Vitiligo 4). Vitiligo recall is 0.8971; Hyperpigmentation recall is the worst in the table (0.7302) and its errors scatter to every other class. This is a photo-sorting observation about uploader-labelled images, not a clinical finding.

Error directions that matter most for a sorter (as a sorting task, not a diagnostic one): disease called "Normal Skin" — the false-reassurance direction — is 9 of 389 diseased test images (2.3%): Acne 3, Hyperpigmentation 1, Vitiligo 5, Fungal 0, Skin Cancer 0. No Skin Cancer image was called Normal (0/91) and no Fungal image was either. Skin Cancer misses are 4 of 91 (recall 0.9560): 2 called Fungal Infection, 2 called Hyperpigmentation; conversely 9 non-Cancer images were called Cancer (Fungal 3, Hyperpigmentation 4, Acne 1, Vitiligo 1) — precision 0.9062. Normal Skin → Vitiligo (13) is the single largest error cell and the least alarming in direction: healthy skin called depigmented — a false alarm in the benign direction, plausibly driven by lighting / pale-skin photos in the Normal class (which comes from a skin-type dataset, not a disease-free cohort).

Full count table, corrected test (n=1,063; 108 errors, 10.2%). Rows = true class, columns = predicted.

| True \ Pred | Acne | Fungal | Hyper | Normal | Cancer | Vitiligo | Errors |
|---|---|---|---|---|---|---|---|
| Acne (44) | **35** | 4 | 1 | 1 | 2 | 1 | 9 |
| Fungal (40) | 2 | **25** | 4 | 0 | 9 | 0 | 15 |
| Hyperpigmentation (50) | 4 | 4 | **33** | 5 | 3 | 1 | 17 |
| Normal Skin (697) | 7 | 0 | 9 | **654** | 0 | 27 | 43 |
| Skin Cancer (75) | 1 | 2 | 3 | 1 | **67** | 1 | 8 |
| Vitiligo (157) | 3 | 0 | 7 | 4 | 2 | **141** | 16 |

Figure 7 — Confusion matrix, SVM RBF C=10, corrected test set (n=1,063; final notebook run, 300 dpi). The counts in the figure match the table above cell for cell. ![Confusion matrix (SVM RBF C=10, corrected test set)](figures/fig_confusion.png)

Largest cells: Normal Skin → Vitiligo 27; Fungal Infection → Skin Cancer 9; Normal → Hyperpigmentation 9; Vitiligo → Hyperpigmentation 7; Normal → Acne 7. Disease → Normal: 11 of 366 (3.0%) — worse than the original split's 2.3%, and now including 1 Skin Cancer image called Normal (vs 0/91 originally). Skin Cancer misses: 8/75 (recall 0.8933, CI [0.803, 0.945]); Cancer false alarms: 16 (Fungal 9, Hyperpigmentation 3, Acne 2, Vitiligo 2; precision 0.8072, CI [0.710, 0.878]). The Fungal → Cancer cell (9/40 = 22.5% of Fungal test images) is the single most consequential hard-class error on the corrected split: a fungal infection sorted into the malignancy bucket. It did not exist at this scale originally (3/29). The leak-free-subset confusion pattern is unchanged by decontamination — a genuine robustness finding: removing the leaked test images does not change where the model errs.

### 7.4 Learning curve (SVM RBF C=10, published run)

| Fraction of training fold | Train acc | CV acc |
|---|---|---|
| 0.10 | 0.9749 | 0.7645 |
| 0.325 | 0.9527 | 0.8182 |
| 0.55 | 0.9461 | 0.8381 |
| 0.775 | 0.9387 | 0.8506 |
| 1.00 | 0.9368 | 0.8608 |

CV accuracy rises steadily with training size (0.7645 → 0.8608) while train accuracy falls slightly (0.9749 → 0.9368): more training data helps and the model is not yet saturated — the curve is still rising at full size. The train–CV gap narrows from 0.2104 at the smallest fraction to 0.0760 at full size. The published run's notebook flags the final train–test gap (0.0812) as above its own 0.05 threshold and points at the regularised refit (Section 7.5).

The final notebook's corrected run gives a different curve (train 0.9800 → 0.9422; CV 0.7440 → 0.8530), with a final train–test gap of 0.0418 — within the 0.05 flag, so the corrected run prints "gap within 0.05, no overfitting to diagnose". The two curves are not comparable point-for-point: different splits, different training sizes (6,968 vs 6,258).

Figure 8 — Learning curve, SVM RBF C=10, corrected run (final notebook run, 300 dpi). ![Learning curve (SVM RBF C=10, corrected run)](figures/fig_learning_curve.png)

### 7.5 Regularised refit (local run)

The work notebook refits the SVM with C=1.0 (stronger regularisation) to narrow the train–test gap. Both rows below are the full local run's values.

| Setup | Train | CV | Val | Test | Macro-F1 | Train–test gap |
|---|---|---|---|---|---|---|
| SVM RBF, C=10.0 (kept) | 0.9367 | 0.8581 | 0.8794 | 0.8555 | 0.8262 | 0.0812 |
| SVM RBF, C=1.0 (regularised refit) | 0.8677 | 0.8288 | 0.8630 | 0.8236 | 0.7973 | 0.0441 |

The refit narrows the gap from 0.0812 to 0.0441, below the notebook's 0.05 flag, but costs 3.19 points of test accuracy (0.8555 → 0.8236) and 2.89 points of macro-F1 (0.8262 → 0.7973). The kept model stays C=10: its CV agrees with its test score, so the gap is consistent with train memorisation, but CV–test agreement does not rule out leakage (see §5.5). The refit trades 3.19 points of test accuracy and 2.89 points of macro-F1 for a gap below the notebook's 0.05 flag. The refit's CV folds are 0.8351, 0.8325, 0.8187 (mean 0.8288 ± 0.0072).

### 7.6 Support vs F1 (published run)

| Class | Test support | F1 |
|---|---|---|
| Fungal Infection | 29 | 0.7213 |
| Hyperpigmentation | 63 | 0.7188 |
| Acne | 70 | 0.8116 |
| Skin Cancer / Lesions | 91 | 0.9305 |
| Vitiligo | 136 | 0.8841 |
| Normal Skin | 144 | 0.8913 |

Correlation between test support and F1 is 0.7868 across the six classes — positive, but with only six points it is a hint, not a proof. The two smallest classes are the two worst (Fungal 29 images, F1 0.7213; Hyperpigmentation 63 images, F1 0.7188), and the largest class scores well (Normal Skin 144 images, F1 0.8913) — but support is not the whole story: Skin Cancer (91 images) scores the best F1 of all (0.9305), while Acne (70 images) scores 0.8116. The class itself matters as much as its size: Skin Cancer's lesions are visually the most distinct (brightest in every colour channel, Section 6.3), while Hyperpigmentation and Fungal Infection overlap with Acne in colour and texture.

### 7.7 Corrected split (final notebook, executed)

On the leakage-free corrected split (7,763 images; train 6,258 / val 442 / test 1,063) the SVM scores macro-F1 0.7801 (n=1,063; bootstrap 95% CI 0.735–0.818) and CV 0.8527 ± 0.0055. Accuracy is 0.8984 (Wilson 95% CI 0.879–0.915), but the corrected test set is 65.6% Normal Skin (697/1,063), the easiest class (F1 0.9604); applying the corrected per-class recalls to the original test class mix gives a composition-adjusted accuracy of 0.8517, essentially identical to the original headline 0.8555, and the majority baseline on the corrected test is 0.6557. The entire accuracy "gain" is composition. Accuracy 0.8984 must not be compared with 0.8555 as an improvement, and macro-F1 is the headline on this split. Per-class F1 on the corrected split: Acne 0.7292 (n=44), Fungal Infection 0.6667 (n=40), Hyperpigmentation 0.6168 (n=50), Normal Skin 0.9604 (n=697), Skin Cancer / Lesions 0.8481 (n=75), Vitiligo 0.8598 (n=157). The corrected-split demo is 3 of 3 (a 3-sample anecdote, not evidence).

The quality gate is restated in macro-F1 terms: no model reaches macro-F1 0.90 on either split. A 90% accuracy gate is trivially passable on a 65.6%-majority test set by a model mediocre on every minority class; the gate is BELOW 90% on both splits by the honest metric either way.

**Multi-model comparison on the corrected split (S3, final notebook, executed).** All six models, same protocol (train-only scaler inside a `Pipeline`, 3-fold StratifiedKFold CV on train, seed 42):

| Model | CV acc ± std | Test acc | Test macro-F1 |
|---|---|---|---|
| LogisticRegression | 0.7451 ± 0.0046 | 0.8485 | 0.6692 |
| SVM C=10.0 | 0.8530 ± 0.0054 | 0.8984 | 0.7801 |
| SVM C=1.0 | 0.8201 ± 0.0008 | 0.8937 | 0.7721 |
| RandomForest | 0.8236 ± 0.0070 | 0.8928 | 0.7497 |
| XGBoost | 0.8476 ± 0.0020 | 0.9003 | 0.7716 |
| MLP | 0.8348 ± 0.0085 | 0.9097 | 0.7927 |

McNemar SVM C=10 vs XGBoost on the corrected split: 38 discordant pairs favour the SVM, 40 favour XGBoost (chi2 0.0128, p=0.9099) — the SVM's lead on the corrected split is not statistically significant.

On the corrected split the MLP has the highest macro-F1 point estimate (0.7927), ahead of the SVM (0.7801) and XGBoost (0.7716), and the highest test accuracy (0.9097); the SVM is therefore the highest point estimate only on the original split, not on the corrected split. No significance test between the SVM and the MLP was computed on the corrected split, so the MLP's lead is a point-estimate ranking only. LogisticRegression is the weakest by macro-F1 (0.6692) despite a test accuracy of 0.8485 — its CV (0.7451) is the lowest of the six, and its test accuracy is flattered by the 65.6% Normal Skin test set while its minority-class F1s collapse (Fungal 0.4944, Hyperpigmentation 0.3898).

**Per-class F1 on the corrected split, all six models (S3):**

| Class | LogisticRegression | SVM C=10.0 | SVM C=1.0 | RandomForest | XGBoost | MLP |
|---|---|---|---|---|---|---|
| Acne | 0.6667 | 0.7292 | 0.7333 | 0.6667 | 0.7727 | 0.8090 |
| Fungal Infection | 0.4944 | 0.6667 | 0.6897 | 0.5424 | 0.5667 | 0.6286 |
| Hyperpigmentation | 0.3898 | 0.6168 | 0.5800 | 0.6667 | 0.6408 | 0.6346 |
| Normal Skin | 0.9526 | 0.9604 | 0.9613 | 0.9633 | 0.9636 | 0.9681 |
| Skin Cancer / Lesions | 0.7417 | 0.8481 | 0.8387 | 0.8353 | 0.8434 | 0.8481 |
| Vitiligo | 0.7697 | 0.8598 | 0.8297 | 0.8239 | 0.8427 | 0.8677 |

Values are per-class F1 on the corrected test set (n=1,063).

**Ablation and permutation importance (S5, final notebook, executed).** The audit-computed ablation on the original split (colour-only 0.7580, texture-only 0.6904, full 0.8555; edge +2.1 points) now has a project-produced counterpart on the corrected split:

| Feature set | Features | Test acc | Test macro-F1 |
|---|---|---|---|
| colour-only | 16 | 0.8457 | 0.6870 |
| texture-only | 11 | 0.8015 | 0.5935 |
| edge-only | 1 | 0.4290 | 0.2588 |
| full 27 features | 27 | 0.8984 | 0.7801 |

Permutation importance (macro-F1 drop, corrected test, n=1,063, 10 repeats), top 10: edge_mean 0.1403 +- 0.011; lbp_bin_8 0.1397 +- 0.0122; lbp_bin_0 0.1315 +- 0.0118; G_std 0.1147 +- 0.0096; S_std 0.1072 +- 0.0204; lbp_bin_3 0.0989 +- 0.0238; B_std 0.0868 +- 0.01; S_mean 0.0783 +- 0.0122; lbp_bin_6 0.073 +- 0.0112; lbp_bin_4 0.072 +- 0.0085.

Colour carries the signal; texture adds to it; the full feature set is best on both splits. No feature-value claim in this paper rests on audit evidence alone any more.

**Calibration (S6, final notebook, executed).** `CalibratedClassifierCV` (sigmoid, cv=3) on the corrected split:

| Split | n (test) | Brier | Log-loss | ECE |
|---|---|---|---|---|
| corrected | 1063 | 0.2789 | 0.5503 | 0.2267 |

Figure 9 — Reliability diagram, calibrated SVM C=10, corrected test (n=1,063; final notebook run, 300 dpi). ![Reliability diagram, calibrated SVM C=10, corrected test](figures/fig_calibration.png)

The audit-computed Platt numbers for the original split (ECE 0.0297; Brier 0.2079; log-loss 0.4159) remain audit-computed — the notebook calibrates the corrected split only. **Discrepancy, investigated and recorded:** the project-produced `CalibratedClassifierCV` numbers above are far worse than the audit-computed libsvm Platt numbers on the same corrected split (Brier 0.1533, log-loss 0.3106, ECE 0.0351). This is not an arithmetic error — the notebook's ECE/Brier/log-loss code was verified by reproducing the audit's numbers exactly with `SVC(probability=True)` (Brier 0.1533, log-loss 0.3106, ECE 0.0351, mean max confidence 0.8702). The cause is the Platt variant: `CalibratedClassifierCV` (sigmoid, cv=3) calibrates each class one-vs-rest, and its probabilities are under-confident (mean max confidence 0.6675; the 0.6–0.7 confidence bin holds 560 test images at confidence 0.649 against accuracy 0.963), while libsvm's `probability=True` uses pairwise-coupled Platt scaling, which is well calibrated here (mean max confidence 0.8702; the 0.9–1.0 bin holds 669 images at confidence 0.9695 against accuracy 0.9821). Variants tested and rejected: `CalibratedClassifierCV` with cv=5 (ECE 0.2025) and ensemble=False (ECE 0.2165), isotonic calibration (ECE 0.1448), and a manual one-vs-rest Platt fit on 5-fold out-of-fold decision values (ECE 0.1257) — all one-vs-rest variants stay far above the pairwise-coupled 0.0351. The hard predictions are identical either way (calibrated test accuracy 0.8937 vs uncalibrated 0.8984). The paper therefore does **not** claim the model is well calibrated on the `CalibratedClassifierCV` numbers; the well-calibrated claim rests only on the audit-computed libsvm numbers, labelled as such, until a pairwise-coupled calibration is folded into the notebook. The corrected-split Brier/log-loss of either variant are composition-flattered by the 65.6% Normal Skin test set, and are reported with that caveat.

**Per-class confidence intervals on the corrected split (S7, final notebook, executed; bootstrap 2,000 resamples, seed 42; Wilson z=1.96):**

| Class | Support | F1 | F1 95% CI (bootstrap, 2,000 resamples) |
|---|---|---|---|
| Acne | 44 | 0.7292 | 0.6136–0.8190 |
| Fungal Infection | 40 | 0.6667 | 0.5312–0.7826 |
| Hyperpigmentation | 50 | 0.6168 | 0.5000–0.7191 |
| Normal Skin | 697 | 0.9604 | 0.9492–0.9704 |
| Skin Cancer / Lesions | 75 | 0.8481 | 0.7853–0.9045 |
| Vitiligo | 157 | 0.8598 | 0.8140–0.8966 |

Corrected test accuracy Wilson 95 pct CI: 0.8788 to 0.9152.
Corrected test macro-F1 bootstrap 95 pct CI (2,000 resamples): 0.7354 to 0.8178.

The three hard classes have F1 CIs 0.20–0.25 wide even at n=40–50; Hyperpigmentation's CI does not overlap Normal Skin's — the easy/hard gap is real — but the corrected-vs-original per-class drops (e.g. Hyperpigmentation 0.7188 → 0.6168) are not individually significant: the CIs overlap. The aggregate macro-F1 drop is the story, not any single class's drop.

### 7.8 Nested group-aware CV with a locked holdout (S1, final notebook, executed)

| Seed | Outer attempt | Inner winner (by inner-CV macro-F1) | Inner-CV macro-F1 | Holdout acc | Holdout macro-F1 | Holdout n | Dev n |
|---|---|---|---|---|---|---|---|
| 42 | 42 | SVM C=10.0 | 0.8285 | 0.8492 | 0.8212 | 1625 | 6841 |
| 43 | 43 | SVM C=10.0 | 0.8194 | 0.8528 | 0.8182 | 1664 | 6802 |
| 44 | 2044 | SVM C=10.0 | 0.8220 | 0.8580 | 0.8289 | 1627 | 6839 |

Holdout macro-F1 mean 0.8228; range 0.8182 to 0.8289 across the three seeds.

Inner-CV selection picked SVM C=10.0 (seed 42), SVM C=10.0 (seed 43), SVM C=10.0 (seed 44). The locked-holdout macro-F1 (mean 0.8228, range 0.8182–0.8289) is the selection-free estimate for the tightened-split design; it is reported once, with its seeds, and the inner-CV numbers are the selection evidence — the two are never mixed. The quality gate (macro-F1 ≥ 0.90) on the holdout only: BELOW 90%. The holdout macro-F1 (mean 0.8228) sits above the corrected-split test macro-F1 (0.7801) and just below the original-split test macro-F1 (0.8262): the holdout was evaluated once, after selection on the development set only, on a split whose composition was constrained to match the overall class shares within 3 points — unlike the corrected split, whose test set is 65.6% Normal Skin, and unlike the original split, whose test numbers are selection-influenced.

## 8. Validation

### Cross-validation

3-fold StratifiedKFold on the training set only, scaler fitted on the training set only (with the pre-CV caveat in §5.2). SVM RBF C=10 published folds: 0.8648, 0.8579, 0.8519; mean 0.8582 ± 0.0053 (population standard deviation; sample standard deviation 0.0065). The lowest fold (0.8519) is 0.63 points below the mean — fold variance is small, the mean is stable, and the original test score (0.8555) sits inside the fold range, which is what an honest CV should show. The local run's folds are 0.8648, 0.8579, 0.8514 (mean 0.8581 ± 0.0055; sample std 0.0067); only the third fold differs, by 0.0005. The corrected-split test score (0.8984) sits outside its fold range [0.8452, 0.8581] — a composition effect (§7.7), not a CV error, and the CV is the more trustworthy estimate there. The nested group-aware CV with a locked holdout (§7.8) is the selection-free validation this study now reports alongside the original numbers.

### Train/test gap and over/underfit verdict

Train accuracy 0.9367, CV mean 0.8582, test accuracy 0.8555, validation accuracy 0.8794. Train–test gap 0.0812, learning-curve gap 0.0760 at full training size. The model memorises part of the training set (train 0.9367 vs test 0.8555), and its learning curve is still rising at full size, so it is not underfit either — but the original overfit verdict must be re-derived, because it rested on CV–test agreement, and CV is itself leakage-affected (5,175 true near-duplicate pairs span train–val). On the corrected split the SVM trains at 0.9402 and tests at 0.8984 with CV 0.8527; on the leak-free subset of the original test it scores 0.8330 / macro-F1 0.7981. No ceiling claim is made from a single seed with no deep comparator and no ablation in the project — the ablation now exists in the final notebook (§7.7), the deep comparator still does not (§10). The data impose limits that this study cannot separate from the model's limits: the labels are unverified, 5,926 true near-duplicate pairs sit in different classes, and the two weakest classes have only 29 and 63 test images on the original split (40 and 50 on the corrected split). Verifying the labels on the cross-class near-duplicate pairs is the single highest-value next step, worth more than any model change.

### The honest-ceiling discussion

The headline 0.8555 sits below the 0.971 reported elsewhere on this collection — but that 0.971 comes from a random split of a collection with 107,885 near-duplicate pairs, with no duplicate handling at all, and is plausibly leakage-inflated (an inference, not a measurement; §3). On the original grouped split the SVM scores 0.8555 (leak-free-subset 0.8330) and on the corrected split macro-F1 0.7801; no ceiling claim is made from a single seed with no deep comparator. The deep nets that report 90–99% on other skin datasets (Section 3) have never been measured on this collection under a grouped split.

### What the majority baseline would score

Always predicting Normal Skin (144 of 533 clean test images) scores 0.2702 on the original split. The model beats it by 58.53 points. On the corrected split the majority baseline is 0.6557 (697 of 1,063) — the model beats it by 24.27 points of accuracy, and by macro-F1 the honest comparison is 0.7801 against a majority classifier's macro-F1 of 0.1320.

## 9. Final Prediction Demo + Verdict

The demo uses three test images drawn with seed 42, as the notebook runs them. The published run and the local verification run draw the same three samples and score the same 2 of 3. The corrected split draws three (different) samples and scores 3 of 3.

| # | Predicted | True | Verdict |
|---|---|---|---|
| 1 | Acne | Acne | correct |
| 2 | Vitiligo | Vitiligo | correct |
| 3 | Acne | Hyperpigmentation | wrong |

Demo: published run **2 of 3 correct**; local verification run 2 of 3 correct (same samples, same verdicts); corrected split 3 of 3 correct. The demo is a 3-sample anecdote, not the headline: the full-test accuracy (0.8555 published) is the authoritative number on the original split, and macro-F1 0.7801 is the headline on the corrected split. The one miss is informative rather than random: Hyperpigmentation is the weakest class (F1 0.7188, recall 0.7302), and the image is predicted as Acne — the class it overlaps most in colour (Section 6.3).

## 10. Future Plan

1. **Deep-learning comparator on the grouped split (S4 — not done; carried forward as CANNOT-FIX in this phase).** A fine-tuned convolutional network comparator (EfficientNet-B0 / ConvNeXt V2 Tiny, the dataset page's planned benchmarks) trained on the same clean grouped split, to put the classical-vs-deep gap on identical footing — including a run on the uncleaned random split, to measure how much of the 0.971 the leak explains. Not executed in Phase 12: no deep-learning framework is installed on this machine (no torch; no pretrained weights available locally), and the 0.971 inference therefore stays an inference, not a measurement. The paper states this plainly instead of promising the experiment as done.
2. Expert verification of the labels on the 5,926 true cross-class near-duplicate pairs — the highest-value step; it raises the label ceiling for every model, including the deep ones. (N1; sampled manual review not done in this phase.)
3. Re-run the full six-model comparison in the published environment so every row of `results_summary.csv` is a published-run measurement. This is the fix for the provenance note in Section 5.2 — the published run currently prints only the kept model. (Unchanged from the original plan; the final notebook now supplies the corrected-split comparison instead.)
4. More training images for the smallest classes (Fungal Infection 450 kept images, Hyperpigmentation 861) and targeted features for the weakest classes (Hyperpigmentation F1 0.6168 corrected, Fungal Infection 0.6667 corrected).
5. A lesion-localised feature set (colour and texture inside the lesion region rather than the whole 64×64 image) for the Vitiligo vs Hyperpigmentation confusion (Section 7.3).
6. A larger test set for the small classes — Fungal Infection has only 29 test images on the original split (40 corrected), so one image is 3.4 points of recall (2.5 corrected) — before drawing per-class conclusions about it.
7. Per-class calibration breakdown, especially Fungal Infection and Hyperpigmentation (N3); source-confound probe: do errors track image resolution or source collection — needs per-image source attribution the download lacks (N2); visual inspection of a sample of removed files and giant-group members — how many of the 2,028 removed files are true copies vs distinct images caught by chaining (N7); direct overlap comparison of Project 61's grouping vs the sibling dataset's grouping (N6); live-browser verification of the mikedelong notebook contents (N4); licence confirmation from Kaggle dataset metadata (N5). Each is listed here as future work or a standing limitation, not claimed as done.

## 11. References

1. mikedelong, "f1 = 0.971 with logistic regression" (Kaggle notebook on this dataset; dataset Code tab lists exactly one notebook with this title, accessed 8 Dec 2026). Reported 0.971 weighted F1. The protocol details (ResNeXt50 embeddings, random stratified split, absence of duplicate handling) are as described in the dataset's literature and have not been independently verified from the notebook's contents; they are cited as the notebook's reported account pending a live-browser verification read. The 0.971 is plausibly leakage-inflated (see §3), which is an inference from the leakage measured here and the 9–21 macro-F1-point inflation range reported in the dermatology leakage literature — not a measurement.
2. Dataset page, planned benchmarks on this collection (no published scores): EfficientNet-B0, ConvNeXt V2 Tiny, DINOv2, PanDerm Base. Dataset: shanmukhadattaboda, "Facial Skin Conditions – Real Image Collection", Kaggle, Version 2, updated 2026-10-29. Licence unestablished (§6).
3. Sibling processed dataset by the same curator ("Facial Dermatology Image Dataset", Kaggle) with predefined similarity-grouped train/val/test splits (9,785 eligible images; SHA-256 + 64-bit pHash Hamming ≤ 5, 4 orientations + ResNet-50 embedding cosine ≥ 0.90, Union-Find, 7,428 groups, 6 quarantined, leakage audit) — not used here; no model benchmarked on those splits.
4. "Quantifying Performance Inflation from Same-Lesion Data Leakage in Skin Lesion Classification: A Paired Evaluation on ISIC 2019", *Applied Sciences* 2026, *16*, 11866. Image-level splitting inflated internal macro-F1 by 0.155–0.213; 57.7% of internal test images shared a group with training. (Full text read in the audit.)
5. Abhishek et al., "Investigating the Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets", *Scientific Data* 2025, doi:10.1038/s41597-025-04382-5. Duplicate detection by embedding similarity with manual review; lesion-ID-based leakage audit; corrected partitions DermaMNIST-C / -E.
6. Esteva et al., "Dermatologist-level classification of skin cancer with deep neural networks", *Nature* 2017, *542*, 115–118. (Abstract read in the audit.)
7. HAM10000 (ISIC / Hospital Italiano de Buenos Aires skin lesions) — custom CNN 98.77–98.89%, 7 classes, dermoscopic images (different dataset). Full citation to be completed from the source before submission; the figure was re-found in the audit literature survey, not verified to full bibliographic detail.
8. FYP Skin Disease Dataset — custom CNN 100% validation / DenseNet201 99.33%, 9 classes, 4,500 images (different dataset). Full citation to be completed from the source before submission; see note on ref. 7.
9. Skin Diseases Image Dataset (10 classes, 27,153 images) — EfficientNet-B0 + EfficientNet-B2 + ResNet50 fusion 99.14% (different dataset). Full citation to be completed from the source before submission; see note on ref. 7.
10. VGG19 on a 3,295-image 6-class skin set — 97.29% (different dataset); ResNet-50 binary skin-lesion classification — 91.36%, 2,637 images (different dataset); InceptionV3 facial skin-type classification — 90.12%, 4 classes, 1,733 images (different dataset). Full citations to be completed from the sources before submission; see note on ref. 7.
11. ACNE04 — severity-graded facial acne photos; the audit's ACNE04 source is handcrafted-feature models, not CNN work. (The original report's "prior CNN work exists" description of this source was wrong and is corrected here.) Full citation to be completed from the source before submission.
12. PanDerm (dermatology foundation model), *Nature Medicine* 2025 — pretrained on >2M images, state of the art on 28 dermatology benchmarks. (Abstract read in the audit.)
13. Shetty et al., "Skin lesion classification of dermoscopic images using machine learning and convolutional neural network", *Scientific Reports* 2022, *12*, 18134, doi:10.1038/s41598-022-22644-9. ML + CNN skin-lesion classification on HAM10000 (10,015 images).
14. Cino et al., "Skin Lesion Classification Through Test Time Augmentation and Explainable Artificial Intelligence", *Journal of Imaging* 2025, *11*(1), 15, doi:10.3390/jimaging11010015. Skin-lesion classification in the target venue.
15. "Skin Lesion Classification Using Hybrid Convolutional Neural Network with Edge, Color, and Texture Information", *Applied Sciences* 2023, *13*, 5497. Edge/colour/texture features — the same feature family as this project.
16. "Hybrid Transform-Based Feature Extraction for Skin Lesion Classification Using RGB and Grayscale Analysis", *Applied Sciences* 2025, *15*, 5860.

## 12. Reproducibility

- Notebook: `61-final.ipynb` — 40 code cells, 0 markdown cells, 0 comments, 0 docstrings, fully executed (see the Phase 12 verification log for the run record: cell execution 1–40 sequential, 0 errors, runtime 34 minutes 48 seconds). Cells 1–32 are the Phase 3 corrected notebook (exact enumeration, fixed RGB indexing, `set_ticklabels` warning fixed) with 300-dpi figure export and strengthened cache guards (the four downstream caches that masked the original defects — `near_duplicates.csv`, `removed_files.csv`, `splits.csv`, `rgb_df.csv` — are recomputed in-notebook, never trusted from disk); cells 33–40 are the Phase 12 additions (tightened similarity S2, nested group-aware CV with locked holdout S1, corrected-split multi-model comparison S3, ablation and permutation importance S5, calibration S6, per-class confidence intervals and confusion tables S7/S8, figure verification S9). The original notebook (`61-facial-skin-conditions-original.ipynb`, 32 code cells) re-executes cleanly with bit-exact outputs and is not modified; the work notebook (`61-facial-skin-conditions-full-5models-executed.ipynb`, 37 cells) is not modified.
- Data: download the dataset (shanmukhadattaboda/facial-skin-conditions-real-image-collection, 9,791 images in 6 classes; licence unestablished — see §6) and place its `Face_Skin_datset/` folder into `data/` beside the notebook. The loader tries the standard input mount first, then `data/`, `data_raw/`, and the current folder, then a recursive glob for the `Acne` folder or the `Face_Skin_datset` folder. The clean set the notebook writes (7,763 images under the corrected rule) is determined by the md5 and average-hash audit, not by the folder layout.
- Environment: the published run took 45 minutes 38 seconds. A local verification run of the same notebook scored test 0.8555, CV 0.8581 ± 0.0055, macro-F1 0.8262, weighted-F1 0.8560, demo 2 of 3; the only difference is the CV third fold (0.8514 local vs 0.8519 published), from the library version (published run: scikit-learn 1.6.1; local run: 1.9.1), which changes the StratifiedKFold fold assignment slightly. The other five models' scores in `results_summary.csv` are the full local run's values (Section 5.4) and are labelled as such in the staged file's provenance note here. The final notebook runs under scikit-learn 1.9.1, XGBoost 3.4.1, scikit-image 0.26.0; no deep-learning framework is installed on this machine.
- Randomness: all splits and models use seed 42 (nested-CV outer seeds 42, 43, 44, §5.7); the 3-fold CV is StratifiedKFold on the training set only; the scaler is fitted on the training set only in cells 1–32 (with the §5.2 caveat) and inside a `Pipeline` in cells 33–40; the demo draws its 3 samples with RandomState(42).
- Known notes: `build_notebook.py` was not updated with the cache guards and per-fold fixes applied during the build — re-generating from it would lose them. The executed notebook is the deliverable, not the generator. The final notebook passes the structural check — 40 code cells, 0 markdown cells, 0 comments, 0 docstrings, 0 errors. The README ("How to run") must be updated to state the local CV (0.8581 ± 0.0055, third fold 0.8514) at the expectation itself, and to replace its "Leakage-free by design" heading with "Duplicate-group-aware split — with a measured leak" and the §2 replacement text; those README edits are recorded here and in the verification log, not yet applied to the original README (originals are never modified).

## Appendix A. Limitations that cannot be fixed from this data (CANNOT-FIX, disclosed — never claimed away)

- **X1 — Same-person leakage.** Patient independence cannot be verified: no patient or lesion identifiers exist, so the same person could appear in train and test. The leakage figures in this paper cover image similarity only; same-person leakage is unbounded and unmeasurable from this data.
- **X2 — Label ground truth.** Labels are unverified uploader folder labels with no clinical ground truth. The model sorts photos; it does not diagnose.
- **X3 — External validation / subgroup analysis.** Single collection, single split lineage, no external validation, no subgroup or fairness analysis possible from the data as supplied. Performance on other populations, skin tones and acquisition settings is unknown.
- **X4 — The sibling dataset published grouped splits first.** The unqualified "first split" claim is permanently unrecoverable. Only the narrowed wording in M4 (§2, §4) is used, permanently.
- **X5 — Test-selection bias in the already-published 0.8555 / 0.8262.** It can be disclosed and bounded, but those numbers can never become unbiased estimates of the selected model. The M7 wording (§5.2) is permanently attached to those numbers wherever they appear.
- **X6 — The 90% quality gate was not reached on either split.** No model reaches the 90% quality gate on either split; the shortfall is reported plainly instead of forced. (0.8555 original accuracy; 0.8984 corrected accuracy but macro-F1 0.7801.)

## Appendix B. Revision disposition (Phase 11 plan, 35 items)

MUST-FIX (12/12 fixed in this report and the final notebook): M1 leakage sentences withdrawn (all 9 + README heading noted for the README edit); M2 duplicate counts replaced with the true-rule counts; M3 RGB table, narrative and figure replaced; M4 "first" claims narrowed; M5 CC0 corrected to licence unestablished; M6 "SVM wins / best honest model" downgraded to "highest point estimate"; M7 test-selection disclosed as a limitation with the winner's-curse bound; M8 corrected-split results added (§7.7) with macro-F1 leading; M9 P56-2 provenance resolved (§5.2) with one final model (SVM C=10, highest point estimate) and one consistent account; M10 mikedelong downgraded to listing-level citation; M11 CV–test agreement withdrawn as anti-leakage evidence; M12 ceiling / "most likely" / clinical-framing claims withdrawn.

SHOULD-FIX (10): S1 nested group-aware CV + locked holdout, 3 seeds — DONE, executed in the final notebook (§5.7, §7.8); S2 tightened similarity definition — DONE, Hamming ≤ 2 with group-size cap 50 (§5.7; the sibling's embedding gate could not be used — no embedding model available locally — and the Hamming ≤ 2 fallback and its limits are stated); S3 multi-model comparison on the corrected split — DONE (§7.7); S4 deep-learning comparator + uncleaned-random-split re-run — NOT DONE, carried forward as CANNOT-FIX in this phase (no torch / pretrained weights on this machine; §10 item 1); S5 ablation + permutation importance — DONE (§7.7); S6 calibration via `CalibratedClassifierCV` — DONE (§5.8, §7.7); S7 per-class CIs in every results table — DONE (§7.2, §7.7; original-split CIs remain audit-computed and are labelled as such); S8 confusion-matrix count tables + error-direction analysis — DONE (§7.3); S9 figures at 300 dpi with figure numbers/captions — DONE (§5.9, §6.3, §7.3, §7.4, §7.7); S10 full references + small disclosures — DONE as far as implementable from the current files (refs 1–6, 12–16 fully cited; refs 7–11 carry the figures the audit re-found, with full citations flagged to be completed from the sources before submission).

NICE-TO-HAVE (7): none executed in this phase; all listed as limitations or future work in §10 (N1 label review, N2 source-confound probe, N3 per-class calibration breakdown, N4 mikedelong live-browser verification, N5 licence confirmation, N6 sibling-grouping overlap comparison, N7 visual inspection of removed files). The 1,436-vs-6 reconciliation (Phase 2 §7) is stated in §5.6 as the current account.

CANNOT-FIX (6): X1–X6 disclosed in Appendix A with the required wording.

**Strongest defensible contribution sentence (Phase 11 §6, with final-notebook numbers):** On the 9,791-image, six-class Facial Skin Conditions – Real Image Collection, exact enumeration finds 107,885 Hamming ≤ 4 near-duplicate pairs (not 13,867 as first reported); after removing 2,028 files under the corrected enumeration and splitting the remaining 7,763 images by duplicate group, a 27-feature handcrafted colour-and-texture SVM (RBF, C=10) scores macro-F1 0.7801 (n=1,063; 95% CI 0.735–0.818) with 3-fold cross-validation of 0.8527 ± 0.0055, while on the 437 original-test images with no near-duplicate in training it scores macro-F1 0.7981 — the first leakage-measured, multi-model classical baseline reported for this collection, measured against a 0.2702 majority baseline on the original split, for research use only and not for clinical diagnosis.
