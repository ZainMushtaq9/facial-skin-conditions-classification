# Phases 5+6 — Model Selection & Validation — Project 61: Facial Skin Conditions Classification

- **Date:** 8 Dec 2026
- **Worker:** Phases 5+6 worker (parent coordinator 0eb536b7)
- **Scope:** model selection (Phase 5) and training/validation verification (Phase 6), on the
  Phase 2/3/4 record. Originals never modified; no original file was written to.
- **Method:** (a) stored-output audit of the 37-cell work notebook
  `61-facial-skin-conditions-full-5models-executed.ipynb` (exec counts 1–37, 0 errors) and of
  `61-reexecuted.ipynb` / `61-corrected.ipynb`; (b) independent refit of **all six model rows**
  from the cached `features.csv` + `splits.csv` in Phase 3's scratch dirs (`reexec/` = original
  split, `reexec_corr/` = corrected split) with `~/workspace/venv_nb/bin/python`
  (scikit-learn 1.9.1, NumPy 2.5.5, XGBoost 3.4.1 — the same environment as the Phase 3 local
  run), using each notebook's own settings; (c) leakage quantification against the exact true
  pair graph `true_near_pairs.pkl` (107,885 pairs, indices into `inventory_ahash.csv` row order —
  verified: the first 500 Hamming-0 pairs all share an identical hash string); (d) Wilson score
  CIs (z = 1.96), bootstrap macro-F1 CIs (2,000 resamples, seed 42, percentile method), McNemar
  tests (continuity-corrected χ² + exact binomial two-sided); (e) a short audit-computed
  feature-group ablation (SVM C=10 only, same protocol — this phase's own measurement, not
  project output). Machine was idle throughout (load 0.3–0.6, no sibling job running); no
  notebook was re-executed. Analysis script: `/tmp/61_p56_analysis.py`, results
  `/tmp/61_p56_results.json`.
- **Headline verdict: the six model rows are real, exactly reproducible measurements — but the
  selection that crowned the SVM was made on the test set, the SVM's win over XGBoost is not
  statistically significant, the original headline is leakage-inflated by ~2.3 accuracy points,
  and the corrected headline (0.8984) is a composition artefact: macro-F1 is the honest
  headline on both splits (0.8262 original, 0.7801 corrected).**

## 1. All tried models — reproduced and tabulated

Every row below was reproduced **exactly** (all deltas 0.0000 to 4 decimals, including every CV
fold) by the independent refit from cached features. The five non-kept rows are therefore no
longer merely "local-run values" in the unverified sense — they are local-run values now
independently reproduced bit-for-bit. They remain local-environment measurements: the published
Kaggle run printed scores only for the kept model (REPORT §5.2), so the five rows cannot be
presented as published-run results.

### 1.1 Original split (clean set 8,355; train 6,968 / val 854 / test 533)

| Model | Train acc | CV mean ± std (pop.) | CV folds | Val acc | Test acc | Test macro-F1 | Test weighted-F1 | Correct (n=533) |
|---|---|---|---|---|---|---|---|---|
| **SVM RBF (C=10.0, balanced) — kept** | 0.9367 | **0.8581 ± 0.0055** | 0.8648, 0.8579, 0.8514 | 0.8794 | **0.8555** | **0.8262** | 0.8560 | 456 |
| XGBoost (300 trees, depth=6, lr=0.05) | 0.9996 | 0.8553 ± 0.0074 | 0.8653, 0.8532, 0.8475 | 0.8759 | 0.8330 | 0.8027 | 0.8314 | 444 |
| MLP (128, 64, early stopping) | 0.9112 | 0.8397 ± 0.0092 | 0.8278, 0.8502, 0.8411 | 0.8794 | 0.8236 | 0.7923 | 0.8203 | 439 |
| SVM RBF (C=1.0, balanced, regularised refit) | 0.8677 | 0.8288 ± 0.0072 | 0.8351, 0.8325, 0.8187 | 0.8630 | 0.8236 | 0.7973 | 0.8233 | 439 |
| RandomForest (300 trees, balanced_subsample) | 1.0000 | 0.8391 ± 0.0049 | 0.8455, 0.8334, 0.8385 | 0.8747 | 0.8030 | 0.7769 | 0.8003 | 428 |
| LogisticRegression (standardized, balanced) | 0.7704 | 0.7644 ± 0.0035 | 0.7693, 0.7615, 0.7623 | 0.8091 | 0.7317 | 0.6851 | 0.7332 | 390 |

Notes:
- Published-run kept row (REPORT §5.2/§7.1): CV **0.8582 ± 0.0053**, folds 0.8648, 0.8579,
  **0.8519**; every other number identical to the local row above. The single differing fold is
  the known scikit-learn 1.6.1-vs-1.9.1 StratifiedKFold assignment effect (Phase 3 §1).
- Weighted-F1 for the five non-kept rows is new in this phase (computed from the refit
  predictions); the work notebook's comparison table carries no weighted-F1 for them, and REPORT
  §7.1 correctly leaves those cells blank rather than guessing.
- Train–test gaps: SVM C=10 0.0812, XGBoost 0.1665, MLP 0.0875, SVM C=1 0.0441, RandomForest
  0.1970, LogisticRegression 0.0387. CV–test gaps: SVM C=10 0.0025, XGBoost 0.0223, MLP 0.0161,
  SVM C=1 0.0052, RandomForest 0.0361, LogisticRegression 0.0326 (work notebook cell 32 output,
  reproduced).
- Per-class reports exist **only for the kept model** (work notebook cell 31; §3 below). No
  per-class table exists for any other model — the comparison is accuracy/macro-F1 only.
- `results_summary.csv` per-model rows match the stored work-notebook outputs to 4 decimals in
  all six rows. Its `final_*` columns do **not** match the work notebook — see issue P56-2 (§7).

### 1.2 Corrected split (Phase 3 corrected notebook; kept 7,763; train 6,258 / val 442 / test 1,063)

Only the SVM C=10 was run on the corrected split (the corrected notebook trains the kept model
only). Reproduced exactly in this phase.

| Model | Train acc | CV mean ± std (pop.) | CV folds | Val acc | Test acc | Test macro-F1 | Test weighted-F1 | Correct (n=1,063) |
|---|---|---|---|---|---|---|---|---|
| SVM RBF (C=10.0, balanced) | 0.9402 | 0.8527 ± 0.0055 | 0.8547, 0.8452, 0.8581 | 0.8575 | 0.8984 | 0.7801 | 0.9008 | 955 |

- No other model was run on the corrected split. A corrected-split multi-model comparison does
  not exist (Phase 12 item).
- Corrected val macro-F1 (this phase, from refit): **0.8273** (val acc 0.8575). Original-split val
  macro-F1: **0.7991** (val acc 0.8794).
- Quality gate: still **BELOW 90%** on both splits by the honest metric — and the corrected
  accuracy 0.8984 is itself below 0.90.

## 2. Leakage analysis under the TRUE pair graph (C-01 quantified)

Recomputed from `true_near_pairs.pkl` + original `splits.csv`: cross-split true pairs
**11,737** — train–test 6,146, train–val 5,175, val–test 416 — exactly matching Phase 3 §6.

### 2.1 How much of the test set is leaked?

| Quantity | Value |
|---|---|
| Test images with a true near-duplicate (Hamming ≤ 4) in train | **96 / 533 (18.0%)** |
| Test images with an identical-hash (Hamming 0) partner in train | **31 / 533 (5.8%)** |
| Identical-hash survivors in the kept set (share an aHash with another kept file) | **281 files** (train 229, val 20, **test 32**) — matches Phase 3's 220 extra files + 61 groups |
| Cross-class true pairs among kept files | 2,118 (Phase 3) — vs 0 under the stored graph |

### 2.2 Accuracy on leaked vs unleaked test images (SVM C=10, original split)

| Test subset | n | Accuracy |
|---|---|---|
| Has a near-duplicate (H ≤ 4) in train | 96 | **0.9583** (92/96) |
| No near-duplicate in train | 437 | **0.8330** (364/437) |
| Has an identical-hash (H = 0) partner in train | 31 | **1.0000** (31/31) |
| No identical-hash partner in train | 502 | 0.8466 |
| Identical-hash survivors in test | 32 | **1.0000** (32/32) |
| **All test (headline)** | 533 | **0.8555** (456/533) |

Per-class (flagged = has a train near-dup): Acne 23/70 flagged, acc 0.9565 vs 0.7234 unflagged;
Fungal Infection 2/29, 1.0000 vs 0.7407; Hyperpigmentation 7/63, 1.0000 vs 0.6964; Normal Skin
47/144, 0.9787 vs 0.7938; Skin Cancer 13/91, 1.0000 vs 0.9487; Vitiligo 4/136, 0.5000 vs 0.9091
(the Vitiligo reversal is 2/4 — small-n noise, not a real effect).

### 2.3 Inflation estimate — and its limits

- **Leak-free-subset measurement (same model, same split):** on the 437 test images with **no**
  true near-duplicate in train, the SVM scores **accuracy 0.8330, macro-F1 0.7981** (vs headline
  0.8555 / 0.8262). That is a **−2.25-point accuracy** and **−2.81-point macro-F1** gap.
- **Excess-correct accounting:** the 96 flagged images contribute 92 correct; at the unflagged
  rate (0.8330) they would contribute ~80.0 — an excess of **~12.0 correct predictions, i.e.
  ~2.25 points of headline accuracy**. (Same number as the subset gap, as it must be.)
- **Verdict: yes, the original headline is inflated, by about 2.3 accuracy points (≈2.8
  macro-F1 points) on this measurement.** The 0.8555 is not the score of a leakage-free model;
  the leak-free-subset score is 0.8330 / 0.7981.
- **Caveats, stated plainly:** this is an association measurement, not a clean causal
  decontamination. Flagged images are not a random subset — they are disproportionately Normal
  Skin (47/96) and Acne (23/96), the classes whose unflagged accuracy is already middling, and
  near-duplicates are by construction the *easiest* images (a copy of a training image is
  trivially classifiable). The 2.3-point figure is therefore best read as the measured
  leakage-associated uplift, with the true causal inflation plausibly in the same 2–3-point
  range, not as an exact decontaminated score. A truly clean number needs the corrected split —
  which exists, and is analysed in §4. Note also that the flagged subset is itself selected by
  the same coarse hash whose chaining Phase 3 criticises (C-03): some "near-duplicates" are
  merely similar images, so the flagged set over-counts true copies; the Hamming-0 subset
  (31/31 correct) is the cleanest evidence and it is unambiguous.
- For scale: the published literature Phase 4 cites measures 9–21 macro-F1 points of inflation
  from image-level splitting in dermatology. Project 61's measured ~2.8 points is far smaller —
  because the original split *was* group-aware under the (incomplete) stored graph, so only the
  87% of pairs the enumeration missed could leak. The leakage is real but bounded, and it is
  now measured rather than asserted.

## 3. Per-class performance — original vs corrected test sets

### 3.1 Original split, SVM C=10 (n=533; stored report, reproduced exactly)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Acne | 0.8235 | 0.8000 | 0.8116 | 70 |
| Fungal Infection | 0.6875 | 0.7586 | 0.7213 | 29 |
| Hyperpigmentation | 0.7077 | 0.7302 | 0.7188 | 63 |
| Normal Skin | 0.9318 | 0.8542 | 0.8913 | 144 |
| Skin Cancer / Lesions | 0.9062 | 0.9560 | 0.9305 | 91 |
| Vitiligo | 0.8714 | 0.8971 | 0.8841 | 136 |
| **Macro avg** | 0.8214 | 0.8327 | **0.8262** | 533 |
| Weighted avg | 0.8580 | 0.8555 | 0.8560 | 533 |

All six classes score F1 above 0.70 on the original test set — which is why macro-F1 (0.8262)
sits close to accuracy (0.8555).

### 3.2 Corrected split, SVM C=10 (n=1,063; stored report, reproduced exactly)

| Class | Precision | Recall | F1 | Support | ΔF1 vs original |
|---|---|---|---|---|---|
| Acne | 0.6731 | 0.7955 | 0.7292 | 44 | −0.0824 |
| Fungal Infection | 0.7143 | 0.6250 | 0.6667 | 40 | −0.0546 |
| Hyperpigmentation | 0.5789 | 0.6600 | 0.6168 | 50 | −0.1020 |
| Normal Skin | 0.9835 | 0.9383 | 0.9604 | 697 | +0.0691 |
| Skin Cancer / Lesions | 0.8072 | 0.8933 | 0.8481 | 75 | −0.0824 |
| Vitiligo | 0.8246 | 0.8981 | 0.8598 | 157 | −0.0243 |
| **Macro avg** | 0.7636 | 0.8017 | **0.7801** | 1,063 | **−0.0461** |
| Weighted avg | 0.9056 | 0.8984 | 0.9008 | 1,063 | +0.0448 |

Every hard class got worse; only the easiest class (Normal Skin, F1 0.9604) got better — and it
is 65.6% of the corrected test set. The three smallest corrected-test classes (Acne 44, Fungal
40, Hyperpigmentation 50) are also the three worst F1s, and their supports are so small that one
image is 2.0–2.5 points of recall — no strong per-class claim about them is supportable on the
corrected split (same caveat Phase 4 banned-claim #8 states for Fungal Infection on the original
split, now worse).

## 4. Corrected-split validation — is 0.8984 / 0.7801 an honest headline?

**Short answer: the corrected split is leakage-free by construction, but 0.8984 is not an honest
headline number. Macro-F1 0.7801 must lead; 0.8984 must be reported only with its composition.**

- **Leakage:** verified in this phase — **0 true near-duplicate pairs span the corrected splits**
  (recomputed from `true_near_pairs.pkl` + corrected `splits.csv`). The corrected split passes
  the check the original split fails. (It is still group-aware only under the coarse Hamming ≤ 4
  relation — C-03 stands: the grouping itself over-merges distinct images. Leakage-free under
  the stated definition; not a guarantee about patient identity, which is unverifiable.)
- **Composition effect, measured:** corrected test is 65.6% Normal Skin (697/1,063) vs 27.0% on
  the original test (144/533). Applying the corrected per-class recalls to the **original test
  class mix** gives a composition-adjusted accuracy of **0.8517** — essentially identical to the
  original headline 0.8555, and 4.67 points below the 0.8984 headline. The entire accuracy "gain"
  is composition. The majority baseline tells the same story: 0.2702 on the original test,
  **0.6557** on the corrected test — a model scoring 0.8984 there beats majority by only 24.3
  points, vs 58.5 points on the original test.
- **CV vs test:** original split — CV 0.8581, test 0.8555 (agree within 0.003; test inside the
  fold range [0.8514, 0.8648]). Corrected split — CV 0.8527, test 0.8984 (**test 4.57 points
  above CV and outside the fold range [0.8452, 0.8581]**). A test score far above CV is the
  signature of a test set that is easier than the training distribution — here, mechanically
  explained by the 578-image Normal Skin group landing wholly in test. The CV (0.8527) is the
  more trustworthy estimate of generalisation on the corrected split, and it agrees with the
  original CV (0.8581) within noise.
- **Which metric leads:** macro-F1. On the corrected split, accuracy (0.8984) and weighted-F1
  (0.9008) are both dominated by the majority class; macro-F1 (0.7801) is the only headline
  that treats the six classes equally, and it **fell** 4.61 points vs the original split. The
  honest sentence is: "on the leakage-free corrected split the SVM scores macro-F1 0.7801
  (n=1,063); accuracy 0.8984 reflects a test set that is 65.6% Normal Skin and must not be
  compared with 0.8555."
- **Val is not a rescue:** corrected val (n=442) is itself lopsided (Vitiligo 153 = 34.6%,
  Acne 34, Fungal 31) and its macro-F1 (0.8273) sits *above* the corrected test macro-F1
  (0.7801) — the opposite direction from the original split (val 0.7991 vs test 0.8262). With
  cluster-dominated splits, val and test disagree by ±3–5 macro-F1 points depending on which
  mega-group landed where. No selection decision should rest on the corrected val alone
  (issue P56-11).

## 5. Statistical rigour

### 5.1 Confidence intervals

| Model / split | Test acc | Wilson 95% CI (accuracy) | Test macro-F1 | Bootstrap 95% CI (macro-F1, 2,000 resamples) |
|---|---|---|---|---|
| SVM C=10, original (n=533) | 0.8555 | **[0.8231, 0.8828]** | 0.8262 | **[0.7853, 0.8627]** |
| XGBoost, original | 0.8330 | [0.7990, 0.8623] | 0.8027 | [0.7581, 0.8406] |
| MLP, original | 0.8236 | [0.7890, 0.8536] | 0.7923 | [0.7510, 0.8280] |
| SVM C=1, original | 0.8236 | [0.7890, 0.8536] | 0.7973 | [0.7566, 0.8336] |
| RandomForest, original | 0.8030 | [0.7671, 0.8345] | 0.7769 | [0.7311, 0.8180] |
| LogisticRegression, original | 0.7317 | [0.6925, 0.7676] | 0.6851 | [0.6401, 0.7263] |
| SVM C=10, **corrected (n=1,063)** | 0.8984 | **[0.8788, 0.9152]** | 0.7801 | **[0.7354, 0.8178]** |

- The original macro-F1 CI [0.785, 0.863] and the corrected macro-F1 CI [0.735, 0.818] overlap
  substantially: the 4.61-point macro-F1 drop between splits is **not statistically decisive on
  its own** (the test sets also differ, so a paired test across splits is not valid). The
  composition analysis (§4) is the stronger argument that the corrected numbers are worse, not
  the CI overlap.
- The Wilson CI for the original accuracy ([0.823, 0.883]) contains the leak-free-subset accuracy
  (0.8330) and the composition-adjusted corrected accuracy (0.8517) — all three honest
  estimates sit inside it. The headline 0.8555 is at the optimistic end of its own interval.
- Bootstrap means are within 0.002 of the point estimates in every row (no resampling bias).

### 5.2 McNemar — kept model vs next-best (original test, n=533, paired)

| Comparison (SVM C=10 vs …) | SVM-only right | Other-only right | χ² (continuity-corrected) | p | Exact binomial p | Significant? |
|---|---|---|---|---|---|---|
| **XGBoost (next-best)** | 34 | 22 | 2.16 | 0.1416 | 0.1409 | **No** |
| MLP | 34 | 17 | 5.02 | 0.0251 | 0.0241 | Nominal only |
| SVM C=1 (regularised refit) | 29 | 12 | 6.24 | 0.0125 | 0.0115 | Nominal only |
| RandomForest | 49 | 21 | 10.41 | 0.0013 | 0.0011 | **Yes** |
| LogisticRegression | 83 | 17 | 42.25 | <0.0001 | <0.0001 | **Yes** |

- **The SVM's win over the next-best model (XGBoost) is NOT statistically significant**
  (p = 0.14). The test gap is 2.25 points (456 vs 444 correct) and the CV gap is 0.28 points
  (0.8581 vs 0.8553) — both inside noise. "SVM wins" is a point-estimate ranking, not an
  established superiority. After Bonferroni correction for the 5 comparisons (α = 0.01), only
  RandomForest and LogisticRegression differ significantly from the SVM.
- No McNemar is possible on the corrected split: only one model was run there.

### 5.3 Seed stability

- **Not measurable from the project as it stands.** One seed (42) governs the split
  (GroupShuffleSplit), the CV folds (StratifiedKFold shuffle), and every model's randomness. No
  repeated-seed run exists anywhere in the project. The CIs above quantify *sampling* noise of
  a fixed test set, not *split-draw* variance. A 2–3-seed repeated GroupShuffleSplit (Phase 12)
  is the missing measurement; until then, every headline carries an unquantified split-draw
  uncertainty. (Indirect evidence that split-draw variance is large: the original→corrected
  split change moved macro-F1 by 4.6 points and val macro-F1 by 2.8 points in opposite
  directions — but those splits also differ in composition and leakage, so this is an upper
  bound on pure seed noise, not an estimate of it.)

### 5.4 Overfit / underfit verdict

| Model (original split) | Train | CV | Test | Train–test gap | Verdict |
|---|---|---|---|---|---|
| SVM C=10 (kept) | 0.9367 | 0.8581 | 0.8555 | 0.0812 | Mild train memorisation, ceiling-limited; **not** gross overfit (CV ≈ test) |
| XGBoost | 0.9996 | 0.8553 | 0.8330 | 0.1665 | Overfit (near-perfect train memorisation) |
| RandomForest | 1.0000 | 0.8391 | 0.8030 | 0.1970 | Overfit (perfect train memorisation, largest gap) |
| MLP | 0.9112 | 0.8397 | 0.8236 | 0.0875 | Mild overfit |
| SVM C=1 (refit) | 0.8677 | 0.8288 | 0.8236 | 0.0441 | Less memorisation, but costs 3.19 pts test acc / 2.89 pts macro-F1 |
| LogisticRegression | 0.7704 | 0.7644 | 0.7317 | 0.0387 | Underfit / capacity-limited (weakest by every metric) |

- Learning curve (SVM C=10, original; stored, reproduced): train 0.9749 → 0.9368, CV 0.7645 →
  0.8608 across 10%→100% of training data; gap 0.0760 at full size and still narrowing slowly
  — consistent with a capacity ceiling on 27 handcrafted features, not with a model that has
  stopped learning. Corrected-split learning curve: train 0.9800 → 0.9422, CV 0.7440 → 0.8530.
- Corrected split: train 0.9402, CV 0.8527, val 0.8575, test 0.8984. The train–test gap
  (0.0418, inside the notebook's 0.05 flag) is **meaningless as an overfit diagnostic** here
  because the test set is compositionally easier than train — test above CV is the giveaway
  (§4). Do not cite the corrected 0.0418 gap as evidence of "no overfitting".
- REPORT §7.5's verdict ("ceiling-limited, with mild train memorisation, not leakage") was
  written before C-01 was known. It is now wrong in its second clause: the CV–test agreement
  it cites (0.8582 vs 0.8555) coexists with 18% of the test set leaked — CV and test agree
  partly *because* both contain leaked near-duplicates (train–val leakage is also present:
  5,175 pairs). The "not leakage" claim must be withdrawn for the original split.

### 5.5 Test-used-for-selection assessment — FAIL (see check 1, §8)

- Work notebook **cell 30**: `comp.sort_values("test_acc")`, `best_name = comp.iloc[0]["model"]`
  — the model is selected by held-out test accuracy, in code, explicitly
  ("best model by test accuracy: SVM RBF (C=10.0, balanced) test acc: 0.8555").
- Work notebook **cell 33**: the regularised refit is triggered by the **train–test gap**
  (0.0812 > 0.05), i.e. the test set decides whether a second model is trained and which
  hyperparameters replace the winner's.
- Both notebooks' **quality gate** (test ≥ 0.90) is evaluated on the test set.
- REPORT §5.4/§7.1 states this plainly ("Selection was by held-out test accuracy"), so the
  flaw is disclosed, not hidden — but disclosure does not remove the bias: the reported test
  numbers are selection-influenced, and there is **no untouched holdout anywhere in the
  project** for the selected model.
- **Mitigating fact, measured here:** selection by CV would pick the same winner — CV ranking
  (SVM 0.8581 > XGBoost 0.8553 > MLP 0.8397 > RF 0.8391 > LR 0.7644) matches the test ranking
  exactly. The test-selection flaw therefore did not change *which* model was kept; it inflates
  *how good the kept model looks* on test by an unquantified amount, bounded by the small
  spread between the top models (SVM–XGBoost test gap 2.25 pts, CV gap 0.28 pts). The honest
  correction (Phase 12) is a validation split or nested CV, or at minimum leading with the CV
  numbers and labelling the test numbers selection-influenced.
- Note the asymmetry with the corrected notebook: its gap (0.0418) is inside the flag, so no
  refit was triggered and C=10 stayed the selected model on the corrected split too — but the
  corrected notebook inherits the same test-selected C=10 from the original comparison; no
  model selection was ever performed on the corrected split at all.

## 6. Ablation / feature value (audit-computed — no ablation exists in the project)

**No ablation, feature-importance ranking, or feature-group experiment exists in either notebook
or in REPORT.md** (Phase 4 verdict D: Weak). The numbers below are this phase's own measurement
(SVM C=10, same protocol as the notebooks: train-only scaler, 3-fold CV seed 42), run because the
machine was idle. They are audit evidence, not project output, and must be folded into the final
notebook/report in Phase 12 if the paper wants to claim anything about feature value.

Feature groups: colour = 17 (RGB/HSV/LAB means+stds); texture = 11 (10 uniform-LBP bins +
edge_mean); LBP = 10 bins; edge = 1 (Sobel edge density).

| Feature set | Original split: CV | Val | Test acc | Test macro-F1 | Corrected split: CV | Val | Test acc | Test macro-F1 |
|---|---|---|---|---|---|---|---|---|
| **Full (27)** | 0.8581 | 0.8794 | **0.8555** | **0.8262** | 0.8527 | 0.8575 | 0.8984 | 0.7801 |
| Colour only (17) | 0.7796 | 0.8080 | 0.7580 | 0.7320 | 0.7593 | 0.7421 | 0.8457 | 0.6870 |
| Texture only (11) | 0.7280 | 0.7635 | 0.6904 | 0.6400 | 0.7191 | 0.6787 | 0.8015 | 0.5935 |
| LBP only (10) | 0.6695 | 0.7073 | 0.6154 | 0.5711 | — | — | — | — |
| Edge only (1) | 0.4287 | 0.5738 | 0.4221 | 0.3557 | — | — | — | — |
| Colour + LBP (26, no edge) | 0.8406 | 0.8794 | 0.8349 | 0.8007 | 0.8353 | 0.8484 | 0.8975 | 0.7778 |

Reading (original split; the corrected split shows the same ordering):
- **Colour carries the signal:** colour-only reaches 0.7580 test / 0.7320 macro-F1 — 88.6% of the
  full test accuracy.
- **Texture adds ~+9.7 points of test accuracy / +9.4 of macro-F1** on top of colour
  (0.7580 → 0.8555; 0.7320 → 0.8262). Texture-only alone is weak (0.6904 / 0.6400) — the two
  groups are complementary, neither sufficient alone.
- **Edge density is worth ~+2.1 points of test accuracy / +2.6 of macro-F1** (full vs
  colour+LBP: 0.8555 vs 0.8349; 0.8262 vs 0.8007). Small but real, and consistent on the
  corrected split (+0.09 pts acc, +0.23 pts F1 — much smaller there, because the corrected test
  is dominated by Normal Skin, which edge density separates poorly).
- **LBP alone is weak** (0.6154 / 0.5711) and edge alone is near-useless (0.4221 / 0.3557, barely
  above the 0.2702 majority baseline). No single texture feature justifies itself; the value is
  in the combination.
- Caveat: this ablation varies only the SVM C=10. Whether the same ordering holds for XGBoost
  or the MLP was not tested. A per-model ablation is a Phase 10/12 item, not done here.

## 7. Issue list (Phases 5+6)

| # | Severity | Issue | Evidence |
|---|---|---|---|
| P56-1 | **Major** | **Test set used for model selection.** Work notebook cell 30 selects by test accuracy; cell 33 triggers the C=1 refit from the train–test gap; the quality gate is evaluated on test. No untouched holdout exists for the selected model. Mitigated only in that CV ranking picks the same winner (§5.5). | Work notebook cells 30/33/34 source + stored outputs; REPORT §5.4 states it |
| P56-2 | **Major** | **`results_summary.csv` final_* columns contradict the work notebook's own output.** The stored work notebook cell 35 says final model = SVM C=1.0, final test acc 0.8236, macro-F1 0.7973. Both on-disk CSVs say final = SVM C=10, 0.8555 / 0.8262. The CSV was edited after the work run (or regenerated with different final columns) with no recorded step; REPORT §5.2 discloses only the kept-row CV update, not this rewrite. `select_final.py` reads exactly this column to decide the kept model — had it read the unedited file it would have kept C=1.0. The published chain (CSV → final notebook → REPORT) is self-consistent; the work→CSV link is broken. | Work notebook cell 35 stored output vs `results_summary.csv` (top-level + github/) |
| P56-3 | **Major** | **Original headline is leakage-inflated (~2.3 accuracy points).** 96/533 test images (18.0%) have a true near-duplicate in train; their accuracy is 0.9583 vs 0.8330 unleaked; 31/31 identical-hash test images correct; leak-free-subset score 0.8330 / macro-F1 0.7981. The published "near-identical images cannot leak across splits" claim fails (consequence of C-01, quantified here). | §2; `true_near_pairs.pkl` + refit predictions |
| P56-4 | **Major** | **SVM's win over XGBoost is not statistically significant** (McNemar p = 0.14; CV gap 0.28 pts). "Best model" is a point-estimate ranking. After Bonferroni (α = 0.01, 5 comparisons) only RF and LR differ significantly from the SVM. The paper must not claim the SVM "beats" XGBoost. | §5.2 |
| P56-5 | **Major** | **Corrected headline 0.8984 is a composition artefact, not an improvement.** Test is 65.6% Normal Skin; composition-adjusted accuracy at the original mix is 0.8517 (≈ original 0.8555); macro-F1 fell to 0.7801; majority baseline jumped to 0.6557; test sits 4.57 pts above CV, outside the fold range. Accuracy must not lead; macro-F1 must. | §4; §3.2 |
| P56-6 | **Minor** | No ablation or feature-importance analysis in the project (Phase 4 D: Weak). Audit-computed ablation (§6) now exists but is not project output; needs folding into the final notebook/report in Phase 12. | §6; grep over notebooks + REPORT (no matches) |
| P56-7 | **Minor** | No repeated-seed stability: single seed 42 for split, CV, and all models. Split-draw variance unquantified; CIs cover sampling noise only. | §5.3 |
| P56-8 | **Minor** | CV "±" is the population std (NumPy ddof=0): reported ±0.0055 vs sample std 0.0067 (local folds); published ±0.0053 vs 0.0065. Understates fold spread slightly. | §5.4 follow-up computation |
| P56-9 | **Minor** | Pre-CV scaler fit (C-05) — quantified negligible in this phase: in-fold-scaler CV 0.8582 vs 0.8581 (original), 0.8530 vs 0.8527 (corrected). Real but immaterial. | Follow-up computation |
| P56-10 | **Minor** | Per-class reports exist only for the kept model; the other five models have no per-class table and no weighted-F1 in the work notebook. The comparison is accuracy/macro-F1 only. | §1.1; work notebook cell 31 |
| P56-11 | **Minor** | Corrected val too small/lopsided for selection (n=442; Acne 34, Fungal 31; Vitiligo 34.6%); val macro-F1 0.8273 vs test 0.7801 — val/test disagree in the opposite direction from the original split. | §4 |
| P56-12 | **Info** | Demo (2/3 original, 3/3 corrected) is a 3-sample anecdote, not evidence; correctly not headlined. | Stored outputs |
| P56-13 | **Info** | No deep-learning comparator on either split (Phase 4 open item 3 stands); classical-vs-deep gap on identical footing still unknown. | Phase 4 §7 |

**Counts: Critical 0, Major 5 (P56-1–P56-5), Minor 6 (P56-6–P56-11), Info 2 (P56-12–P56-13).**

## 8. Eight-check tally (same checks as Project 60 Phases 5+6, computed honestly for 61)

| # | Check | Verdict | Evidence |
|---|---|---|---|
| 1 | Test never used for tuning | **FAIL** | Selection by test accuracy (cell 30), refit triggered by train–test gap (cell 33), quality gate on test (§5.5). The test set is a *selection* set, not an untouched holdout; headline test numbers carry an optimistic selection bias of unquantified size (bounded by the small spread between the top models). The honest correction is a validation split or nested CV in Phase 12 — or, at minimum, leading with the CV numbers and labelling the test numbers selection-influenced. |
| 2 | Feature selection uses no test info | **PASS** | No feature selection was performed: all 27 features are used, for all models. This phase's ablation (§6) was computed *after* the fact and does not feed back into any reported model. Nothing to leak. |
| 3 | Scaling / imputation fit on train only | **PASS, with a minor caveat** | Scaler `StandardScaler().fit(X_train)` — train only, verified by code read and by exact refit. Imputation: none needed (0 NaN in `features.csv`, verified Phase 2 and in this pass). Caveat (minor, P56-9): CV runs on the pre-scaled training matrix, so scaler statistics include the validation folds. Quantified in this phase by re-running CV with the scaler inside each fold: 0.8582 vs 0.8581 (original), 0.8530 vs 0.8527 (corrected) — delta +0.0001/+0.0003, negligible. |
| 4 | CV correctly implemented | **PASS, with a reporting note** | 3-fold StratifiedKFold (shuffle, seed 42) on train only; folds reproduce exactly in the independent refit (original [0.8648, 0.8579, 0.8514]; corrected [0.8547, 0.8452, 0.8581]). Original test (0.8555) sits inside the fold range, as an honest CV should show. Two notes: (a) the reported "±" is the **population** std — sample std is 0.0067 local / 0.0065 published, so the ± understates fold spread slightly (P56-8); (b) the corrected test (0.8984) sits **outside** its fold range — a composition effect (§4), not a CV error, but it means CV and test disagree on the corrected split and the CV is the more trustworthy estimate. |
| 5 | Validation independent where required | **PARTIAL** | CV itself is independent of the test set (train only) — that part is clean. But because model selection consumed the test set (check 1), there is no independent validation of the *selected* model anywhere in the project. The CV numbers validate the *procedure* (SVM C=10 at fixed settings generalises as CV predicts: 0.8581 vs 0.8555 original), not the *selection*. Same root cause as check 1, counted once (P56-1). |
| 6 | Duplicates cannot leak between splits | **PARTIAL — original fails, corrected passes** | Original split: **fails**. 11,737 true pairs span splits; 96/533 test images (18.0%) have a near-duplicate in train; measured inflation ~2.3 accuracy points (§2). Corrected split: **passes** — 0 true pairs span splits, verified in this phase. The "leakage-free" description is therefore true only of the corrected split, and only under the coarse Hamming ≤ 4 relation (C-03: patient independence still unverifiable, no patient IDs). |
| 7 | Results come from actual predictions | **PASS** | Independent refits from cached `features.csv` reproduce every reported number exactly: all six original-split rows (deltas 0.0000, §1.1), the corrected SVM (test 0.8984, CV 0.8527 ± 0.0055, macro-F1 0.7801, per-class table identical, §1.2/§3.2), and the learning-curve endpoints. Nothing is a typed-in number in the *results*. (The one provenance break is in `results_summary.csv`'s final_* columns — P56-2 — which is a record-keeping defect, not a fabricated metric: both candidate values, 0.8555 and 0.8236, are genuine measurements of real models.) |
| 8 | Reported performance reproducible | **PASS for the local run; qualified for the published run** | Local run: bit-exact on refit (see check 7). Published run (0.8555 / 0.8582 ± 0.0053): differs from local only in the CV third fold (0.8519 vs 0.8514) — inside noise and explained by the library version (scikit-learn 1.6.1 vs 1.9.1 changing fold assignment). Both runs are honest measurements of the same pipeline. Qualifications: (a) the five non-kept rows are local-run values, labelled as such in REPORT (now independently reproduced — §1.1); (b) the published run's *per-class* values for non-kept models do not exist (P56-10); (c) `results_summary.csv` final_* columns contradict the work notebook's cell 35 (P56-2). |

**Check tally: 4 PASS (2, 3, 4, 7 — with minor caveats on 3 and 4), 1 qualified PASS (8), 2 PARTIAL (5, 6), 1 FAIL (1).**

## 9. Which headline numbers the final paper may use

**May use (with the stated qualifications):**
- Original split, SVM C=10: test accuracy **0.8555** (n=533; Wilson 95% CI 0.823–0.883),
  macro-F1 **0.8262** (bootstrap 95% CI 0.785–0.863), CV **0.8582 ± 0.0053** (published) /
  0.8581 ± 0.0055 (local) — **labelled as measured on a split now known to leak**, with the
  leak-free-subset figures (accuracy 0.8330, macro-F1 0.7981 on the 437 unleaked test images)
  reported alongside, and the ~2.3-point inflation stated.
- Corrected split, SVM C=10: macro-F1 **0.7801** (n=1,063; bootstrap 95% CI 0.735–0.818) as the
  **leading** number; CV **0.8527 ± 0.0055**; accuracy 0.8984 (Wilson 0.879–0.915) only with the
  65.6%-Normal-Skin composition and the composition-adjusted 0.8517 stated in the same sentence.
- All six model rows (§1.1) as a comparison table — now independently reproduced; the five
  non-kept rows remain local-run values and must stay labelled as such.
- The ablation ordering (§6) as audit evidence, clearly attributed as such until folded into the
  final notebook in Phase 12.
- The C=1 refit trade-off: gap 0.0812 → 0.0441 at the cost of 3.19 pts test accuracy and 2.89
  pts macro-F1.

**Must NOT use:**
- 0.8555 as a "leakage-free" score, or any sentence claiming near-identical images cannot leak
  across the original split (disproved; C-01 + §2).
- 0.8984 as an improvement over 0.8555, or as the headline without its composition (P56-5).
- "SVM beats XGBoost" or any superiority claim over the next-best model (McNemar p = 0.14;
  P56-4). "Highest point estimate among the six models" is the strongest supportable wording.
- The work notebook's "final model" (SVM C=1.0, 0.8236) and the CSV's "final model" (SVM C=10,
  0.8555) interchangeably — the discrepancy (P56-2) must be resolved in Phase 12 first, and the
  paper must name one final model with one consistent provenance.
- Any accuracy ≥ 90%, "state-of-the-art", or clinical-readiness claim (quality gate still BELOW
  90% on both splits; Phase 4 banned claims stand).

## 10. Open items for later phases

1. Resolve P56-2: establish the true provenance of `results_summary.csv` final_* columns and
   record which model is final, with one consistent account across work notebook, CSV, final
   notebook, and REPORT (Phase 12).
2. Re-run model selection on a validation split (or nested CV) so a genuinely untouched holdout
   exists for the selected model (Phase 12; fixes P56-1 / check 1).
3. Multi-model comparison on the corrected split — XGBoost, MLP, RF, LR at minimum — so the
   corrected split has a comparison table, not a single model (Phase 12).
4. Repeated-seed GroupShuffleSplit (2–3 seeds) to measure split-draw variance (Phase 10/12;
   fixes P56-7).
5. Fold the §6 ablation into the final notebook/report, and add a per-model ablation or
   permutation importance if the paper claims feature value (Phase 12).
6. Tighten the similarity definition (C-03) or adopt the sibling's pHash+embedding gate before
   any "leakage-free" claim is re-made; the corrected split is leak-free only under Hamming ≤ 4.
7. Correct REPORT §7.5's "not leakage" verdict for the original split, and §5.2's incomplete
   account of the `results_summary.csv` construction (Phase 12 / Phase 22).

---
*Phases 5+6 complete. All refit numbers above are computed from the cached features/splits in
Phase 3's scratch dirs with the Phase 3 environment; stored notebook outputs were used as the
comparison target, never as the source of a claimed number. No original file was modified.*
