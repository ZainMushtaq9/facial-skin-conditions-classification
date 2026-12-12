# Facial Skin Conditions Classification

Classifying facial skin conditions from photos with 27 handcrafted colour and texture features and classical machine learning — no deep learning. 9,791 images in 6 classes from a real-image collection, 8,355 images ready after a duplicate audit, split 6,968 train / 854 val / 533 test.

## Honest result

**SVM RBF (C=10.0, gamma=scale, class_weight=balanced) test accuracy = 0.8555 (n = 533), test macro-F1 0.8262, weighted-F1 0.8560, train accuracy 0.9367, 3-fold CV mean 0.8582 ± 0.0053.** That beats the majority baseline (always predicting Normal Skin, the largest clean test class at 144 of 533, would score 0.2702) by about 59 points — but it is below the 90% bar, and no model tried here reaches it. The train accuracy of 0.9367 against a test accuracy of 0.8555 is a gap of 0.0812; the generalisation evidence is the CV mean (0.8582) and the test score (0.8555), which agree. The headline metric is macro-F1 (0.8262) because accuracy alone hides minority-class failure on 6 imbalanced classes. This model is for research and education only, not for clinical diagnosis.

| Model | Train | CV mean ± std | Val | Test | Macro-F1 | Weighted-F1 |
|---|---|---|---|---|---|---|
| SVM RBF (C=10.0, gamma=scale, class_weight=balanced) | 0.9367 | 0.8582 ± 0.0053 | 0.8794 | **0.8555** | **0.8262** | **0.8560** |

CV is 3-fold StratifiedKFold cross-validation on the training set only. Five other models (XGBoost, MLP, RandomForest, LogisticRegression, and a regularised SVM RBF C=1.0 refit) were tried in the full local run; their scores are in `results_summary.csv`. The final notebook keeps only the SVM RBF C=10, the best honest model. No model reached 90% on the held-out test, so the honest fallback applies: the best model is kept and the shortfall is reported plainly instead of forced.

## Final prediction demo

The best model predicts three test images drawn with seed 42. The published run scored **2 of 3 correct**, and the local verification run scored the same 2 of 3 on the same three samples:

| # | Predicted | True | Verdict |
|---|---|---|---|
| 1 | Acne | Acne | correct |
| 2 | Vitiligo | Vitiligo | correct |
| 3 | Acne | Hyperpigmentation | wrong |

The demo is a 3-sample anecdote, not the headline — the full-test accuracy of 0.8555 is the authoritative number. The one miss is a genuinely confusable pair: a Hyperpigmentation image predicted as Acne.

## Leakage-free by design

The collection is heavily duplicated: 1,436 of 9,791 files are exact or near-duplicates, including 1,422 cross-class near-duplicate pairs and 13,867 near-duplicate pairs in total. A random split would put near-identical images on both sides of train and test. The notebook md5-hashes and average-hashes every file, removes 1,436 distinct files (866 within-class identical average-hash, 560 cross-class near-duplicate, 437 exact MD5 — 1,863 file-and-reason rows, 423 files with more than one reason), and splits by duplicate group (GroupShuffleSplit on 6,450 groups, seed 42), so near-identical images cannot leak across train, validation and test. The clean set is 8,355 images (train 6,968 / val 854 / test 533). Any score measured on the uncleaned collection with a random split would be inflated by those leaked copies — the only other published result on this collection reports 0.971 weighted F1 from a random split with no duplicate handling (see REPORT.md §3).

## Limitation you must know

The labels on this collection are unverified — the dataset page itself warns that labels, authenticity and duplicate status are not verified. The weakest classes are Hyperpigmentation (F1 0.7188) and Fungal Infection (F1 0.7213), both with the smallest test support (63 and 29 images). The notebook's stored outputs are the local verification run's transcript (CV 0.8581, folds 0.8648 / 0.8579 / 0.8514); the headline numbers here are the published run's (CV 0.8582, folds 0.8648 / 0.8579 / 0.8519). The eight figures in `figures/` are the published run's own plots.

## What is in this repo

- `61-facial-skin-conditions-original.ipynb` — the full notebook: 32 code cells, 0 markdown cells, fully executed. Inventory and counts, file-size and dimension checks, readability checks, the md5 and average-hash duplicate audit, colour/texture EDA, the readiness check, 27-feature extraction, duplicate-group-aware splitting, model training with cross-validation, learning curve, confusion analysis, and the final 3-sample prediction demo. Its code is identical to the published notebook; its stored outputs are the local verification run's.
- `results_summary.csv` — all six tried models: train accuracy, CV mean ± std, validation accuracy, test accuracy and macro-F1, with the kept-model flags. The kept model's row is the published run's own measurement (CV 0.8582 ± 0.0053); the other five rows are the full local run's values (see REPORT.md §5.4).
- `REPORT.md` — the full report: gap, innovation, methodology, dataset, results with tables and graphs, validation, prediction demo, future plan, references, reproducibility.
- `figures/` — the eight figures from the published run: image width/height distribution, mean RGB by class, LAB centres by class, texture (LBP + edge density) by class, one sample image per class, feature correlation, confusion matrix, and learning curve.

## Data — not in this repo

The dataset files stay OUT of the repo: about 2.83 GB of images, far over the 25 MB web-upload cap for a single file. Download the dataset (shanmukhadattaboda/facial-skin-conditions-real-image-collection, 9,791 images in 6 classes) and place its `Face_Skin_datset/` folder into `data/` beside the notebook. The staged notebook's loader tries the standard input mount first, then `data/`, `data_raw/`, and the current folder, then a recursive glob — it runs as-is once the files are in `data/`.

## How to run

Open the notebook and run all cells. It needs the dataset in `data/` (see above) and the usual scientific Python stack (numpy, pandas, scikit-learn, matplotlib, Pillow, scikit-image). The published run took 45 minutes 38 seconds, most of it the duplicate hashing and the feature extraction (403.7 seconds for 8,355 images). Expected headline: SVM RBF C=10 test accuracy 0.8555 (n = 533), CV 0.8582 ± 0.0053, macro-F1 0.8262, demo 2 of 3.

---

**Author:** Muhammad Zain Mushtaq — AI/ML Engineer & Data Scientist, Multan, Pakistan

**Portfolio:** [zainmushtaq9.github.io](https://zainmushtaq9.github.io/) · **Project page:** [Facial Skin Conditions Classification](https://zainmushtaq9.github.io/projects/facial-skin-conditions-classification.html) · **LinkedIn:** [Muhammad Zain Mushtaq](https://www.linkedin.com/in/muhammad-zain-mushtaq-ab54871b2)
