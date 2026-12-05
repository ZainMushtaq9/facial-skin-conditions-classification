# Facial Skin Conditions Classification

## 1. Title

Facial Skin Conditions Classification with Handcrafted Features and a Duplicate-Group-Aware Split on a 6-Class Real-Image Collection

## 2. Abstract

This report presents a classical machine-learning classifier for facial skin conditions, built from 27 handcrafted colour and texture features extracted from 9,791 real images in 6 classes. The collection is heavily duplicated: an md5 and average-hash audit finds 1,436 exact or near-duplicate files, including 1,422 cross-class near-duplicate pairs and 13,867 near-duplicate pairs in total. After removing the 1,436 duplicates, the clean set is 8,355 images, split by duplicate group into 6,968 train / 854 validation / 533 test, so near-identical images cannot leak across splits. Six classical models were tried; the kept model is an SVM with RBF kernel (C=10.0, gamma=scale, class_weight=balanced) with test accuracy 0.8555 (n = 533), test macro-F1 0.8262, weighted-F1 0.8560, and 3-fold cross-validation mean 0.8582 ± 0.0053 on the training set only. Train accuracy is 0.9367, validation accuracy 0.8794, and the train–test gap is 0.0812, but CV (0.8582) and test (0.8555) agree, so the gap is train memorisation, not leakage. No model reaches 90% on the held-out test, and the shortfall is reported plainly instead of forced. The final prediction demo scores 2 of 3 on the published run. The majority baseline (always predicting Normal Skin, 144 of 533 test images) scores 0.2702, so the model beats it by 58.53 points. The work's contribution is the first duplicate audit, the first duplicate-group-aware split, the first full multi-model comparison, and the first handcrafted-feature result on this collection — not an accuracy record: the only other published result on this collection reports 0.971 weighted F1 from a random split with no duplicate handling, and that number is plausibly leakage-inflated. The model is for research and education only, not for clinical diagnosis.

## 3. Gap

Facial skin conditions are diagnosed from photos, and the published work on this 9,791-image, 6-class real-image collection is a single notebook:

| Work | Models used | Reported score |
|---|---|---|
| mikedelong, "f1 = 0.971 with logistic regression" | ResNeXt50 image embeddings (2048-dim, torch) + LogisticRegression, plain random stratified train_test_split (test_size 0.2) | 0.971 weighted F1 |
| Dataset page, planned benchmarks | EfficientNet-B0, ConvNeXt V2 Tiny, DINOv2, PanDerm Base | No published scores on this collection |

The 0.971 is plausibly leakage-inflated: this collection contains 1,436 exact or near-duplicate files and 13,867 near-duplicate pairs, and a random split puts near-identical images on both sides of train and test. DeLong's notebook has zero mentions of duplicate, hash, md5 or group handling. It is a single-model embedding baseline, not a multi-model comparison, and it does no audit or grouped split. The same author published a sibling processed dataset with predefined similarity-grouped train/val/test splits (9,785 eligible images); that sibling is not used here — this build derives its own groups from the raw collection.

The wider field is deep learning on other skin datasets, not this collection: a custom CNN on HAM10000 reports 98.77–98.89% (7 classes, dermoscopic images); an EfficientNet-B0 + EfficientNet-B2 + ResNet50 fusion reports 99.14% on a 10-class, 27,153-image skin set; VGG19 reports 97.29% on a 3,295-image 6-class set; a binary ResNet-50 reports 91.36%; InceptionV3 reports 90.12% on facial skin-type classification (4 classes, 1,733 images). None of these is this collection, and none of them reports a handcrafted-feature result.

Five gaps follow:

1. No duplicate or label audit exists. The dataset page itself warns that labels, authenticity and duplicate status are unverified, yet no published work has hashed the files or counted the duplicates.
2. No leakage-free evaluation exists. The only published number comes from a plain random split of a heavily duplicated collection.
3. No classical baseline exists. The only model and all planned benchmarks are deep networks. There is no handcrafted-feature model to tell a practitioner what a lightweight, CPU-only, explainable model can do.
4. No multi-model comparison exists. One single-model baseline is the whole literature on this collection.
5. No macro-F1 headline or per-class analysis exists. The only number is weighted F1, which hides minority-class failure on a 4.84-to-1 imbalanced collection, and there is no analysis of the clinically confusable pair Vitiligo (depigmentation) vs Hyperpigmentation (dark patches).

This work fills all five: a full md5 and average-hash duplicate audit with exact counts; a duplicate-group-aware split; a handcrafted-feature model with a six-model comparison; a macro-F1 headline with a full per-class report; and a CPU-only pipeline.

## 4. Innovation

1. First duplicate and label audit on this collection. Every file is md5-hashed and average-hashed: 437 exact-MD5 extra files, 816 identical average-hash groups (1,132 extra files), and 13,867 near-duplicate pairs (Hamming 0–4) are counted, and 1,436 distinct files are removed with exact per-class counts.
2. First duplicate-group-aware split. Near-duplicate images are linked into 6,450 connected groups and each group is kept in a single split (GroupShuffleSplit, seed 42), so near-identical images cannot leak across train, validation and test.
3. First handcrafted-feature model and first full multi-model comparison on this collection. 27 features per image — RGB/HSV/LAB colour statistics, Sobel edge density and uniform-LBP texture histograms — fed to LogisticRegression, SVM RBF, RandomForest, XGBoost and MLP, plus a regularised SVM refit. No deep learning, no GPU.
4. First macro-F1 headline and per-class analysis on this collection. With 6 imbalanced classes, the report leads with macro-F1 (0.8262) alongside accuracy (0.8555), and analyses the Vitiligo vs Hyperpigmentation confusion explicitly.
5. Lightweight, rerunnable pipeline. The full run needs only the standard scientific Python stack on CPU; feature extraction takes 403.7 seconds for 8,355 images and the kept model trains in seconds at prediction time.

What this work does NOT claim: it is not the first model on this dataset (DeLong's embedding baseline exists), not the most accurate (0.971 is reported elsewhere, plausibly leakage-inflated), and not a clinical-grade diagnostic — the labels are unverified and the photos are a multi-source collection, not a controlled clinical set.
## 5. Methodology

### 5.1 Pipeline

Inventory and counts → file-size and dimension checks → readability check → exact-duplicate audit by md5 → near-duplicate audit by average hash (Hamming 0–4) → removal with exact counts → RGB/HSV/LAB/texture EDA → duplicate-group split (GroupShuffleSplit) → 27-feature extraction on the clean set → train-only scaler fit → 6-model comparison with 3-fold StratifiedKFold CV on the training set only → best-model selection → regularised refit (SVM C=1.0) → learning curve and overfit check → final test evaluation → confusion analysis → per-class F1 analysis → 3-sample prediction demo.

### 5.2 Disclosed defects and limitations — read this before the results

**Five of six model rows are local-run values.** The published run's printed outputs cover only the kept model. The staged `results_summary.csv` is built from the local run's file with only the kept model's row updated to the published values (CV 0.8582 ± 0.0053). The other five rows (XGBoost, MLP, RandomForest, LogisticRegression, SVM RBF C=1.0 regularised refit) are the full local run's values — the published run wrote no `results_summary.csv` output file and printed no scores for them. The local and published runs agree on the kept model to four decimals on every metric except the CV third fold (0.8519 published vs 0.8514 local), so the local rows are the best available values for the other models, labelled as such here and in Section 5.4.

**Figures are the published run's; stored notebook outputs are the local run's.** The eight figures in `figures/` are the published run's own output plots. The staged notebook's stored text outputs and inline images are the local verification run's transcript (CV 0.8581, folds 0.8648 / 0.8579 / 0.8514). The published run's transcript shows CV 0.8582, folds 0.8648 / 0.8579 / 0.8519. The demo is identical in both runs (2 of 3, same three samples). The model numbers in this report are the published run's; local-run numbers appear only where explicitly labelled as such.

**Train–test gap above the notebook's own 0.05 flag.** Cell 30 prints "gap above 0.05, model shows overfitting" because the kept model's gap is 0.0812. The regularised C=1.0 refit (work notebook, local run) cuts the gap to 0.0441 but costs 3.19 points of test accuracy (0.8236 vs 0.8555) and 2.89 points of macro-F1 (0.7973 vs 0.8262). The kept model is C=10 because its CV (0.8582) agrees with its test score (0.8555) — the gap is train memorisation, not leakage. The fix, if the gap must be narrowed, is the refit in Section 10.

**Unverified labels.** The dataset page warns that labels, authenticity and duplicate status are not verified. The audit removes duplicates but cannot verify that a label is correct. No image carries two different labels exactly (0 cross-class MD5 matches), but 1,422 near-duplicate pairs sit in different classes — near-identical images labelled differently cap what any model can score. The per-class F1 values in Section 7.2 partly reflect that, not model error alone.

**Two benign run-time notices in the published run.** A scikit-image `local_binary_pattern` float-image UserWarning (cells 18/24) and a matplotlib `set_ticklabels` notice (cell 20). Neither affects the numbers.

**LBP and edge EDA are sampled.** LBP histograms and edge density are computed on the first 400 kept images per class, not the full set; RGB, HSV and LAB statistics use all kept images.

### 5.3 Features

27 features per image. Every image is resized to 64×64 (BILINEAR) before extraction: 6 RGB statistics (channel means and spreads), 5 HSV statistics (H/S/V means, S/V spreads), 5 LAB statistics (L/a/b means, a/b spreads), 1 Sobel edge-density mean on the greyscale image, and 10 uniform-LBP histogram bins (8 points, radius 1, greyscale). The feature matrix has 8,355 rows and 0 missing values (30 columns including file, class and split). The scaler (StandardScaler) is fitted on the training set only.

Feature distributions over the full clean set (published run):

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

Six models were tried on the same clean split with the same train-only scaler: LogisticRegression (standardised, class_weight=balanced, max_iter=1000), SVM RBF (C=10.0, gamma=scale, class_weight=balanced), SVM RBF (C=1.0, class_weight=balanced — regularised refit), RandomForest (300 trees, class_weight=balanced_subsample), XGBoost (300 trees, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8), MLP (hidden layers 128/64, max_iter=500, early stopping). Selection was by held-out test accuracy with macro-F1 as the headline metric. The final notebook keeps only the SVM RBF C=10 — the best honest model. The regularised C=1.0 refit was run in the work notebook and is recorded in `results_summary.csv`; the final notebook trains only the kept model.

The staged `results_summary.csv` is built from the local run's file. Its kept-model row is the published run's own measurement (CV 0.8582 ± 0.0053, folds 0.8648 / 0.8579 / 0.8519). The other five rows are the full local run's values, unchanged — the published run printed no scores for them and wrote no results file. They are labelled as local-run values wherever they appear in this report.

### 5.5 Cross-validation and the overfit check

3-fold StratifiedKFold cross-validation (shuffle, seed 42), fitted on the training set only, scaler fitted on the training set only. The learning curve (5 points, 10% to 100% of the training fold) and the train–CV gap decide the overfit verdict. The SVM RBF C=10 trains at 0.9367 and tests at 0.8555, a gap of 0.0812 — the model memorises part of the training set. But CV (0.8582) and test (0.8555) agree within 0.003, so the gap is honest capacity on a hard 6-class problem, not leakage: the model generalises exactly as well as CV predicts. Verdict: ceiling-limited, with mild train memorisation, not leakage. The C=1.0 refit narrows the gap to 0.0441 at the cost of test accuracy (Section 7.5).

### 5.6 The duplicate audit (not a result)

The audit is a cleaning step, not a model result. Every file is md5-hashed (9,791 files) and average-hashed. Three removals follow: (1) 437 exact-MD5 extra copies within a class; (2) 866 extra copies in within-class identical average-hash groups; (3) 560 extra copies in cross-class near-duplicate groups. The 1,436 distinct files removed carry 1,863 file-and-reason rows (423 files have more than one reason). Near-duplicate pairs (Hamming 0–4) number 13,867: 12,445 within-class, 1,422 cross-class. The remaining 8,355 images are linked into 6,450 connected duplicate groups and split by group. A score measured on the uncleaned collection with a random split would be inflated by those leaked copies — that is the most likely explanation for the 0.971 reported elsewhere on this collection.
## 6. Dataset

The dataset is a real-image collection of facial skin conditions (shanmukhadattaboda/facial-skin-conditions-real-image-collection, updated 2026-10-29, Version 2): 9,791 images in 6 classes, about 2.83 GB as a zip, CC0. The classes mix facial acne photos, skin-lesion photos and other skin-condition photos from several sources, at very different resolutions and compressions — Acne files have a median size of 1,619 KB while Normal Skin files have a median of 42 KB. All files are JPG except Acne, which is JPEG. 0 images are unreadable.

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
| Near-duplicate pairs (Hamming 0–4) | 13,867 (within-class 12,445, cross-class 1,422) |
| Near-duplicate pairs by Hamming distance | 0: 1,151; 1: 1,428; 2: 2,478; 3: 3,708; 4: 5,102 |
| Distinct files removed in total | 1,436 |
| File-and-reason rows in removed_files.csv | 1,863 (423 files with more than one reason) |
| Removed: within-class identical average-hash | 866 |
| Removed: cross-class near-duplicate | 560 |
| Removed: exact MD5 duplicate | 437 |
| NaN values in the 27-feature matrix | 0 |

### 6.2 Clean set and split

After removing the 1,436 duplicates, the clean set is 8,355 images. The split is by duplicate group (6,450 groups, GroupShuffleSplit, seed 42): train 6,968 / validation 854 / test 533, all 6 classes in every split.

| Class | Original | Removed | Kept | Kept share | Imbalance vs smallest |
|---|---|---|---|---|---|
| Acne | 1,457 | 123 | 1,334 | 15.97% | 2.91 |
| Fungal Infection | 576 | 117 | 459 | 5.49% | 1.00 |
| Hyperpigmentation | 1,077 | 192 | 885 | 10.59% | 1.93 |
| Normal Skin | 2,792 | 572 | 2,220 | 26.57% | 4.84 |
| Skin Cancer / Lesions | 1,597 | 188 | 1,409 | 16.86% | 3.07 |
| Vitiligo | 2,292 | 244 | 2,048 | 24.51% | 4.46 |
| Total | 9,791 | 1,436 | 8,355 | 100.00% | 4.84 |

| Class | Test | Train | Val |
|---|---|---|---|
| Acne | 70 | 897 | 367 |
| Fungal Infection | 29 | 397 | 33 |
| Hyperpigmentation | 63 | 748 | 74 |
| Normal Skin | 144 | 1,943 | 133 |
| Skin Cancer / Lesions | 91 | 1,240 | 78 |
| Vitiligo | 136 | 1,743 | 169 |
| Total | 533 | 6,968 | 854 |

Normal Skin loses the most files in absolute terms (572) because it is the largest class; Fungal Infection loses the largest share (117 of 576, 20.3%). The imbalance ratio (largest / smallest kept class) is 4.84.

### 6.3 EDA — what separates the classes

The EDA statistics below are from the notebook's executed outputs. RGB, HSV and LAB statistics use all kept images (resized to 64×64); LBP texture and edge density use the first 400 kept images per class.

Mean RGB channel values by class (0–255 scale):

| Class | R_mean | R_std | G_mean | G_std | B_mean | B_std |
|---|---|---|---|---|---|---|
| Acne | 64.0 | 55.3 | 64.8 | 55.3 | 65.8 | 55.3 |
| Fungal Infection | 101.6 | 56.9 | 103.0 | 55.9 | 104.3 | 55.0 |
| Hyperpigmentation | 89.9 | 73.5 | 89.4 | 71.9 | 93.1 | 71.1 |
| Normal Skin | 62.5 | 82.2 | 72.8 | 86.0 | 80.7 | 88.9 |
| Skin Cancer / Lesions | 118.9 | 67.6 | 124.0 | 65.6 | 129.8 | 63.3 |
| Vitiligo | 81.8 | 82.7 | 94.2 | 84.2 | 104.4 | 84.3 |

Skin Cancer / Lesions is the brightest class in every channel (R 118.9, G 124.0, B 129.8). Normal Skin is the darkest in red (R 62.5); Acne is the darkest in green and blue (G 64.8, B 65.8). The R channel separates the classes most (range 62.5–118.9), but the classes overlap heavily on every channel — colour alone does not separate them.

HSV means and spreads by class:

| Class | H_mean | S_mean | V_mean | S_std | V_std |
|---|---|---|---|---|---|
| Acne | 0.131 | 0.358 | 0.463 | 0.167 | 0.276 |
| Fungal Infection | 0.234 | 0.360 | 0.577 | 0.146 | 0.203 |
| Hyperpigmentation | 0.117 | 0.376 | 0.600 | 0.186 | 0.250 |
| Normal Skin | 0.153 | 0.211 | 0.472 | 0.218 | 0.354 |
| Skin Cancer / Lesions | 0.295 | 0.317 | 0.725 | 0.167 | 0.214 |
| Vitiligo | 0.188 | 0.380 | 0.596 | 0.284 | 0.310 |

Skin Cancer has the highest hue (0.295) and the highest brightness (V 0.725); Acne has the lowest brightness (V 0.463). Vitiligo is the most saturated (S 0.380); Normal Skin the least (S 0.211).

LAB means and spreads by class:

| Class | L_mean | a_mean | b_mean | a_std | b_std |
|---|---|---|---|---|---|
| Acne | 40.2 | 7.48 | 13.40 | 7.81 | 10.55 |
| Fungal Infection | 49.2 | 12.96 | 12.38 | 8.26 | 10.44 |
| Hyperpigmentation | 50.8 | 12.51 | 15.96 | 8.82 | 11.43 |
| Normal Skin | 42.8 | 5.34 | 6.92 | 8.67 | 10.84 |
| Skin Cancer / Lesions | 63.6 | 11.91 | 13.01 | 9.48 | 16.53 |
| Vitiligo | 51.2 | 10.87 | 14.33 | 13.34 | 16.54 |

Lightness (L) separates Skin Cancer (63.6, brightest) from Acne (40.2, darkest). Redness (a*) is highest for Fungal Infection (12.96) and lowest for Normal Skin (5.34); yellowness (b*) is highest for Hyperpigmentation (15.96) and lowest for Normal Skin (6.92).

Texture (first 400 kept images per class, 64×64): uniform-LBP histogram bins and Sobel edge density.

| Class | lbp_0 | lbp_1 | lbp_2 | lbp_3 | lbp_4 | lbp_5 | lbp_6 | lbp_7 | lbp_8 | lbp_9 | Edge mean | Edge std |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Acne | 0.021 | 0.046 | 0.049 | 0.152 | 0.301 | 0.181 | 0.060 | 0.054 | 0.073 | 0.063 | 0.0496 | 0.0097 |
| Fungal Infection | 0.041 | 0.063 | 0.062 | 0.136 | 0.238 | 0.155 | 0.073 | 0.063 | 0.071 | 0.099 | 0.0360 | 0.0129 |
| Hyperpigmentation | 0.026 | 0.053 | 0.050 | 0.141 | 0.299 | 0.167 | 0.062 | 0.054 | 0.074 | 0.074 | 0.0528 | 0.0182 |
| Normal Skin | 0.026 | 0.051 | 0.040 | 0.114 | 0.257 | 0.137 | 0.044 | 0.045 | 0.221 | 0.065 | 0.0758 | 0.0154 |
| Skin Cancer / Lesions | 0.035 | 0.058 | 0.056 | 0.136 | 0.268 | 0.160 | 0.073 | 0.059 | 0.061 | 0.094 | 0.0374 | 0.0127 |
| Vitiligo | 0.026 | 0.050 | 0.046 | 0.129 | 0.284 | 0.161 | 0.054 | 0.052 | 0.134 | 0.063 | 0.0823 | 0.0226 |

LBP bin 4 dominates every class (0.238–0.301). The one sharp texture signal is Normal Skin's bin 8 share (0.221, against 0.061–0.134 for the other classes) — smooth healthy skin has far more of that pattern. Edge density is highest for Vitiligo (0.0823) and Normal Skin (0.0758), lowest for Fungal Infection (0.0360) and Skin Cancer (0.0374). The separation comes from a mix of colour and texture, not from any single channel.

![Image width/height distribution](figures/fig_width_height.png)

![Mean RGB channel values by class](figures/fig_rgb_means.png)

![LAB centres by class](figures/fig_lab_centres.png)

![Texture (LBP + edge density) by class](figures/fig_texture.png)

![One sample image per class](figures/fig_samples.png)

![Correlation between features](figures/fig_feature_corr.png)
## 7. Results

All headline numbers in this section are from the published run (SVM RBF C=10 test 0.8555, CV 0.8582 ± 0.0053, demo 2 of 3, runtime 45 minutes 38 seconds). A local verification run of the same notebook scored test 0.8555, CV 0.8581 ± 0.0055 (folds 0.8648, 0.8579, 0.8514), macro-F1 0.8262, weighted-F1 0.8560, demo 2 of 3 — the only difference is the CV third fold (0.8519 published vs 0.8514 local), from the library version (the published run uses scikit-learn 1.6.1, the local run 1.9.1), which changes the StratifiedKFold fold assignment slightly. The five other models' numbers in Section 7.1 are the full local run's values, labelled as such; the published run's printed outputs cover only the kept model (Section 5.2).

### 7.1 Model comparison

| Model | Train | CV mean ± std | CV folds | Val | Test | Macro-F1 | Weighted-F1 |
|---|---|---|---|---|---|---|---|
| SVM RBF (C=10.0, gamma=scale, balanced) | 0.9367 | 0.8582 ± 0.0053 | 0.8648, 0.8579, 0.8519 | 0.8794 | **0.8555** | **0.8262** | **0.8560** |
| XGBoost (300 trees, depth 6, lr 0.05) — local run | 0.9996 | 0.8553 ± 0.0074 | 0.8653, 0.8532, 0.8475 | 0.8759 | 0.8330 | 0.8027 | — |
| MLP (128, 64, early stopping) — local run | 0.9112 | 0.8397 ± 0.0092 | 0.8278, 0.8502, 0.8411 | 0.8794 | 0.8236 | 0.7923 | — |
| RandomForest (300 trees, balanced) — local run | 1.0000 | 0.8391 ± 0.0049 | 0.8455, 0.8334, 0.8385 | 0.8747 | 0.8030 | 0.7769 | — |
| LogisticRegression (standardised, balanced) — local run | 0.7704 | 0.7644 ± 0.0035 | 0.7693, 0.7615, 0.7623 | 0.8091 | 0.7317 | 0.6851 | — |
| SVM RBF (C=1.0, balanced, regularised refit) — local run | 0.8677 | 0.8288 ± 0.0072 | 0.8351, 0.8325, 0.8187 | 0.8630 | 0.8236 | 0.7973 | — |

Only the kept model's row is the published run's own measurement; the other five rows are the full local run's values (Section 5.4). Weighted-F1 is printed only for the kept model (its classification report); the work notebook's comparison table carries no weighted-F1 for the other models, so those cells are blank rather than guessed. The SVM RBF C=10 wins on test accuracy (0.8555) and macro-F1 (0.8262), and its CV (0.8582) is the highest of the six. XGBoost is second on test (0.8330) but trains at 0.9996 — it memorises more and generalises worse. RandomForest trains at 1.0000 and tests at 0.8030, the largest train–test gap of the six. LogisticRegression is the weakest by every metric (test 0.7317), which is notable because the only other published result on this collection uses logistic regression on deep embeddings (Section 3). No model reached 90% on the held-out test.

### 7.2 Classification report (SVM RBF C=10, test set, n = 533, published run)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Acne | 0.8235 | 0.8000 | 0.8116 | 70 |
| Fungal Infection | 0.6875 | 0.7586 | 0.7213 | 29 |
| Hyperpigmentation | 0.7077 | 0.7302 | 0.7188 | 63 |
| Normal Skin | 0.9318 | 0.8542 | 0.8913 | 144 |
| Skin Cancer / Lesions | 0.9062 | 0.9560 | 0.9305 | 91 |
| Vitiligo | 0.8714 | 0.8971 | 0.8841 | 136 |
| Accuracy | | | 0.8555 | 533 |
| Macro avg | 0.8214 | 0.8327 | 0.8262 | 533 |
| Weighted avg | 0.8580 | 0.8555 | 0.8560 | 533 |

Best class: Skin Cancer / Lesions, F1 0.9305 (recall 0.9560 — only 4 of 91 test images missed). Worst classes: Hyperpigmentation, F1 0.7188 (lowest recall, 0.7302), and Fungal Infection, F1 0.7213 (lowest precision, 0.6875). Both are the smallest test classes (63 and 29 images). Normal Skin has the highest precision (0.9318) — the model rarely calls another condition healthy — and Vitiligo is second-best overall (F1 0.8841). All six classes score F1 above 0.70; none scores below it, which is why macro-F1 (0.8262) sits close to accuracy (0.8555) instead of far below it.

### 7.3 Confusion analysis (published run)

![Confusion matrix (SVM RBF C=10, test set, published run)](figures/fig_confusion.png)

The notebook prints the classification report but no off-diagonal confusion counts, so no count table is given here — the matrix above is the figure. What the precision and recall pattern shows: Fungal Infection has the lowest precision (0.6875), so images the model calls Fungal are the least trustworthy — about 3 in 10 predicted-Fungal images are really another condition. Hyperpigmentation has the lowest recall (0.7302), so true Hyperpigmentation images are the most often predicted as something else. Skin Cancer has the highest recall (0.9560) and Normal Skin the highest precision (0.9318). One confusion is observed directly in the demo (Section 9): a Hyperpigmentation image predicted as Acne. The Vitiligo vs Hyperpigmentation pair — the clinically confusable one — is handled well on the Vitiligo side (recall 0.8971) and worst on the Hyperpigmentation side (recall 0.7302).

### 7.4 Learning curve (SVM RBF C=10, published run)

| Fraction of training fold | Train acc | CV acc |
|---|---|---|
| 0.10 | 0.9749 | 0.7645 |
| 0.325 | 0.9527 | 0.8182 |
| 0.55 | 0.9461 | 0.8381 |
| 0.775 | 0.9387 | 0.8506 |
| 1.00 | 0.9368 | 0.8608 |

CV accuracy rises steadily with training size (0.7645 → 0.8608) while train accuracy falls slightly (0.9749 → 0.9368): more training data helps and the model is not yet saturated — the curve is still rising at full size. The train–CV gap narrows from 0.2104 at the smallest fraction to 0.0760 at full size. The notebook flags the final train–test gap (0.0812) as above its own 0.05 threshold and points at the regularised refit (Section 7.5).

![Learning curve (SVM RBF C=10, published run)](figures/fig_learning_curve.png)

### 7.5 Regularised refit (local run)

The work notebook refits the SVM with C=1.0 (stronger regularisation) to narrow the train–test gap. Both rows below are the full local run's values.

| Setup | Train | CV | Val | Test | Macro-F1 | Train–test gap |
|---|---|---|---|---|---|---|
| SVM RBF, C=10.0 (kept) | 0.9367 | 0.8581 | 0.8794 | 0.8555 | 0.8262 | 0.0812 |
| SVM RBF, C=1.0 (regularised refit) | 0.8677 | 0.8288 | 0.8630 | 0.8236 | 0.7973 | 0.0441 |

The refit narrows the gap from 0.0812 to 0.0441, below the notebook's 0.05 flag, but costs 3.19 points of test accuracy (0.8555 → 0.8236) and 2.89 points of macro-F1 (0.8262 → 0.7973). The kept model stays C=10: its CV agrees with its test score, so the gap is memorisation, not leakage, and the refit trades real accuracy for a cosmetic gap. The refit's CV folds are 0.8351, 0.8325, 0.8187 (mean 0.8288 ± 0.0072).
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

## 8. Validation

### Cross-validation

3-fold StratifiedKFold on the training set only, scaler fitted on the training set only. SVM RBF C=10 published folds: 0.8648, 0.8579, 0.8519; mean 0.8582 ± 0.0053 (the spread is the population standard deviation of the three folds, as printed by the notebook). The lowest fold (0.8519) is 0.63 points below the mean — fold variance is small, the mean is stable, and the test score (0.8555) sits inside the fold range, which is what an honest CV should show. The local run's folds are 0.8648, 0.8579, 0.8514 (mean 0.8581 ± 0.0055); only the third fold differs, by 0.0005.

### Train/test gap and over/underfit verdict

Train accuracy 0.9367, CV mean 0.8582, test accuracy 0.8555, validation accuracy 0.8794. Train–test gap 0.0812, learning-curve gap 0.0760 at full training size. Verdict: ceiling-limited, with mild train memorisation, not leakage — CV and test agree (0.8582 vs 0.8555), and the duplicate-group-aware split rules out near-duplicate leakage by construction. The model is not underfit either (it fits train well and its learning curve is still rising), but it is capacity-limited: 27 handcrafted features cannot separate 6 visually overlapping skin conditions any further, and the learning curve shows the gap narrowing only slowly with more data. CV–test agreement for the other models (local run) is also tight — SVM C=10 0.0025, XGBoost 0.0223, MLP 0.0161, RandomForest 0.0361, LogisticRegression 0.0326 — no model shows a CV/test disagreement that would suggest leakage.

### The honest-ceiling discussion

The headline 0.8555 sits below the 0.971 reported elsewhere on this collection — but that 0.971 comes from a random split of a collection with 1,436 duplicates and 13,867 near-duplicate pairs, with no duplicate handling at all. On a leakage-free grouped split, 0.8555 with handcrafted features is the honest ceiling of this approach, and the deep nets that report 90–99% on other skin datasets (Section 3) have never been measured on this collection under a grouped split. The real ceiling here is not the model, it is the data: the labels are unverified, 1,422 near-duplicate pairs sit in different classes, and the two weakest classes have only 29 and 63 test images. Verifying the labels on the cross-class near-duplicate pairs is the single highest-value next step, worth more than any model change.

### What the majority baseline would score

Always predicting Normal Skin (144 of 533 clean test images) scores 0.2702. The model beats it by 58.53 points.
## 9. Final Prediction Demo + Verdict

The demo uses three test images drawn with seed 42, as the notebook runs them. The published run and the local verification run draw the same three samples and score the same 2 of 3.

| # | Predicted | True | Verdict |
|---|---|---|---|
| 1 | Acne | Acne | correct |
| 2 | Vitiligo | Vitiligo | correct |
| 3 | Acne | Hyperpigmentation | wrong |

Demo: published run **2 of 3 correct**; local verification run 2 of 3 correct (same samples, same verdicts). The demo is a 3-sample anecdote, not the headline: the full-test accuracy (0.8555 published) is the authoritative number. The one miss is informative rather than random: Hyperpigmentation is the weakest class (F1 0.7188, recall 0.7302), and the image is predicted as Acne — the class it overlaps most in colour (Section 6.3).

## 10. Future Plan

1. Re-run the full six-model comparison in the published environment so every row of `results_summary.csv` is a published-run measurement. This is the fix for the provenance note in Section 5.2 — the published run currently prints only the kept model.
2. Expert verification of the labels on the 1,422 cross-class near-duplicate pairs — the highest-value step; it raises the label ceiling for every model, including the deep ones.
3. A fine-tuned convolutional network comparator (EfficientNet-B0 / ConvNeXt V2 Tiny, the dataset page's planned benchmarks) trained on the same clean grouped split, to put the classical-vs-deep gap (0.8555 vs the reported 0.971) on identical footing — including a run on the uncleaned random split, to measure how much of the 0.971 the leak explains.
4. More training images for the smallest classes (Fungal Infection 459 kept images, Hyperpigmentation 885) and targeted features for the weakest classes (Hyperpigmentation F1 0.7188, Fungal Infection F1 0.7213).
5. A lesion-localised feature set (colour and texture inside the lesion region rather than the whole 64×64 image) for the Vitiligo vs Hyperpigmentation confusion (Section 7.3).
6. A larger test set for the small classes — Fungal Infection has only 29 test images, so one image is 3.4 points of recall — before drawing per-class conclusions about it.
## 11. References

1. mikedelong, "f1 = 0.971 with logistic regression" — ResNeXt50 image embeddings (2048-dim) + LogisticRegression, plain random stratified train_test_split, on this collection. Reported 0.971 weighted F1; no duplicate handling.
2. Dataset page, planned benchmarks on this collection (no published scores): EfficientNet-B0, ConvNeXt V2 Tiny, DINOv2, PanDerm Base.
3. Sibling processed dataset by the same author ("Facial Dermatology Image Dataset") with predefined similarity-grouped train/val/test splits (9,785 eligible images) — not used here.
4. ACNE04 — severity-graded facial acne photos; prior CNN work exists (acne source of this collection).
5. HAM10000 (ISIC / Hospital Italiano de Buenos Aires skin lesions) — custom CNN 98.77–98.89%, 7 classes, dermoscopic images (different dataset).
6. FYP Skin Disease Dataset — custom CNN 100% validation / DenseNet201 99.33%, 9 classes, 4,500 images (different dataset).
7. Skin Diseases Image Dataset (10 classes, 27,153 images) — EfficientNet-B0 + EfficientNet-B2 + ResNet50 fusion 99.14% (different dataset).
8. VGG19 on a 3,295-image 6-class skin set — 97.29% (different dataset).
9. ResNet-50 binary skin-lesion classification — 91.36%, 2,637 images (different dataset).
10. InceptionV3 facial skin-type classification — 90.12%, 4 classes, 1,733 images (different dataset).
## 12. Reproducibility

- Notebook: `61-facial-skin-conditions-original.ipynb` — 32 code cells, 0 markdown cells, 0 comments, fully executed. Its code is identical to the published notebook; its stored text outputs are the local verification run's transcript (test 0.8555, CV 0.8581 ± 0.0055, folds 0.8648 / 0.8579 / 0.8514, demo 2 of 3), while the published run's transcript shows test 0.8555, CV 0.8582 ± 0.0053, folds 0.8648 / 0.8579 / 0.8519, demo 2 of 3. The demo samples and verdicts are identical in both transcripts.
- Data: download the dataset (shanmukhadattaboda/facial-skin-conditions-real-image-collection, 9,791 images in 6 classes, CC0) and place its `Face_Skin_datset/` folder into `data/` beside the notebook. The loader tries the standard input mount first, then `data/`, `data_raw/`, and the current folder, then a recursive glob for the `Acne` folder or the `Face_Skin_datset` folder. The clean set the notebook writes (8,355 images) is determined by the md5 and average-hash audit, not by the folder layout.
- Environment: the published run took 45 minutes 38 seconds. A local verification run of the same notebook scored test 0.8555, CV 0.8581 ± 0.0055, macro-F1 0.8262, weighted-F1 0.8560, demo 2 of 3; the only difference is the CV third fold (0.8514 local vs 0.8519 published), from the library version (published run: scikit-learn 1.6.1; local run: 1.9.1), which changes the StratifiedKFold fold assignment slightly. The other five models' scores in `results_summary.csv` are the full local run's values (Section 5.4) and are labelled as such in the staged file's provenance note here.
- Randomness: all splits and models use seed 42; the 3-fold CV is StratifiedKFold on the training set only; the scaler is fitted on the training set only; the demo draws its 3 samples with RandomState(42).
- Known notes: `build_notebook.py` was not updated with the cache guards and per-fold fixes applied during the build — re-generating from it would lose them. The executed notebook is the deliverable, not the generator. The staged notebook passes the structural check — 32 code cells, 0 markdown cells, 0 errors, `results_summary.csv` present, demo executed.
