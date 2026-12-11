# Phases 9+10 — Domain Review & Statistical Robustness — Project 61: Facial Skin Conditions Classification

- **Date:** 8 Dec 2026
- **Worker:** Phases 9+10 worker (parent coordinator 0eb536b7)
- **Scope:** Phase 9 domain-expert review (what the numbers mean for sorting uploader-labelled
  facial photos into 6 groups, and what they do not mean) and Phase 10 robustness/sensitivity
  (error analysis, near-duplicate sensitivity with a worst-case bound, per-class CIs, calibration,
  test-selection effect, validation design, open items, verbatim overreaching sentences in REPORT.md).
- **Sources read first:** `audit_logs/audit_log_61.md` (Phases 1–6); `working/61/phase2_dataset_audit.md`;
  `working/61/phase3_code_audit.md`; `working/61/phase4_novelty.md`;
  `working/61/phase5_6_model_validation.md` (§§1–10); `kaggle-original/61-facial-skin-conditions/github/REPORT.md`
  (full text); `github/README.md`; `results_summary.csv` (both copies).
- **Machine discipline:** load 0.34 at start of analysis; no sibling heavy job was running. All new numbers
  below come from light refits on Phase 3's cached `features.csv`/`splits.csv` (`reexec/` original split,
  `reexec_corr/` corrected split) with `~/workspace/venv_nb/bin/python` (scikit-learn 1.9.1, NumPy 2.5.5,
  XGBoost 3.4.1 — the Phase 3/5+6 environment). **No notebook was re-executed; no original file was modified.**
  Analysis scripts: `/tmp/61_p910_analysis.py`, `/tmp/61_p910_resid.py`, `/tmp/61_p910_resid2.py`;
  results: `/tmp/61_p910_results.json`, `/tmp/61_p910_resid.json`; predictions: `/tmp/61_p910_preds.npz`.
- **Headline verdict: the model is a competent sorter of uploader-labelled facial photos
  (leak-free-subset macro-F1 0.7981 original, 0.7801 corrected), not a diagnostic tool in any sense;
  its errors concentrate exactly where a clinician would care most — the hard, small classes and
  the disease→"Normal Skin" direction — and every headline number carries a selection or
  composition caveat that the report as written does not state.**

## 0. Settled facts used as the starting point (Phases 2–6, not re-litigated here)

- 9,791 images, 6 classes; clean set 8,355 (original) / 7,763 (corrected); research only, NOT clinical
  diagnosis; labels are uploader folder labels — no biopsy, no dermatologist ground truth, no patient IDs.
- Original split: SVM C=10 test accuracy **0.8555** (n=533), macro-F1 **0.8262**, CV 0.8581 ± 0.0055 local /
  0.8582 ± 0.0053 published. Corrected split: test **0.8984** (n=1,063), macro-F1 **0.7801**, CV 0.8527 ± 0.0055.
  Quality gate below 90% on both splits.
- Leakage (original): 96/533 test images (18.0%) have a true near-duplicate in train; leak-free-subset
  0.8330 / 0.7981; inflation ~2.3 accuracy points (~2.8 macro-F1). Corrected split: 0 true pairs span splits,
  but test is 65.6% Normal Skin; composition-adjusted accuracy 0.8517.
- McNemar SVM vs XGBoost p=0.14 (not significant). Test used for selection; no untouched holdout.
- Ablation (audit-computed, Phase 5+6 §6): colour-only 0.7580, texture-only 0.6904, full 0.8555.
- Novelty: Strong E + H, Moderate C + F, Weak A/D/G/I/J-practical, None B + J-clinical; "first" claims need
  narrowing; licence "CC0" NOT verified.

---

# PART A — PHASE 9: DOMAIN REVIEW

## 1. Domain verdict (one sentence)

**On uploader-labelled facial photos, the SVM sorts six conditions with leak-free macro-F1 ≈ 0.78–0.80 —
good enough to be a usable research baseline and triage-sorter for a photo collection, and not evidence
about any patient's diagnosis, because the labels were never verified against any clinical ground truth.**

## 2. What 0.8555 / 0.8262 (and 0.7801 corrected) actually mean

### 2.1 What they mean — as a sorting task

- The task the numbers describe is: *given a 64×64 downscale of a facial photo that an uploader placed in
  one of six folders, predict the folder*. The model does this at 85.6% accuracy on the original test set,
  83.3% on the 437 test images with no near-duplicate in train, and macro-F1 0.7801 on the corrected split.
  The three honest estimates (0.8330, 0.8517 composition-adjusted, and the Wilson interval [0.823, 0.883])
  all sit in the same place: **a mid-0.80s sorter, not a 0.90s classifier**.
- The ordering of difficulty is stable across both splits and across the leak-free subset: Skin Cancer and
  Vitiligo and Normal Skin are separable by colour/texture at 64×64; Acne, Fungal Infection and
  Hyperpigmentation overlap each other and are the hard core of the task (see §3). That stability across
  two different splits is the most robust finding in the project — it survives leakage correction, while
  the headline accuracy does not.
- The ablation (Phase 5+6 §6) gives the mechanism: colour alone reaches 0.7580; texture adds ~+9.7 points.
  The model is, in domain terms, mostly a **colour sorter with a texture correction** — which is exactly
  what the EDA shows (Skin Cancer brightest in every channel, Normal Skin least saturated, Vitiligo highest
  edge density). Any claim about the model "understanding lesions" is unsupported; it separates colour
  distributions of photo collections that happen to be labelled by condition.
- The corrected-split macro-F1 (0.7801) is the better headline for the *method*, and the leak-free-subset
  macro-F1 (0.7981) is the better headline for the *original split*. They agree within their CIs
  ([0.735, 0.818] vs the original macro-F1 CI [0.785, 0.863] — overlapping, §5.1 of Phase 5+6). The honest
  summary of the model's ability is therefore **macro-F1 0.78–0.80**, not 0.8555 and not 0.8984.

### 2.2 What they do NOT mean

1. **No clinical diagnosis claim is supportable.** There is no reference standard anywhere in the project:
   no biopsy, no dermatologist adjudication, no dermoscopy, no lesion segmentation, no follow-up. The
   dataset page itself warns labels are "not verified", "not a clinically validated diagnostic dataset",
   and "not intended for medical diagnosis". A model trained on unverified folder labels cannot be
   "dermatologist-level", "clinical-grade", a "screening tool", or "diagnostic" — and REPORT.md correctly
   disclaims this in its abstract while undermining it elsewhere (see §9, O-17/O-19).
2. **No claim about patients.** There are no patient IDs, no lesion IDs, no acquisition metadata. The same
   person could appear in train and test under different photos, and the audit cannot detect it (Phase 2 §2:
   "Patient identifiers are unavailable"; Phase 4 verdict I: Weak). "Generalises to unseen patients" is
   unmeasured; the grouped split measures generalisation to unseen *images* only.
3. **No claim about skin tone, age, sex, or acquisition setting.** No demographic or skin-tone metadata
   exists (Phase 2 §8). No subgroup or fairness analysis is possible from the data as supplied, and none
   was attempted. Performance on darker skin tones, older patients, or phone photos in the wild is unknown.
4. **No external validity.** Single collection, single (seed-42) split, no second dataset, no cross-source
   test, no independent replication. The 0.8555 is a within-collection number.
5. **No lesion-level claim.** Features are computed on the whole 64×64 image, not inside a lesion region
   (REPORT §10 item 5 admits this as future work). The model cannot localise, cannot say *where* a
   condition is, and its "Skin Cancer" class is really "photos from a lesion-photo source folder" — the
   class mixes ISIC dermoscopic-style lesion photos with clinical photos, at resolutions from 162 px to
   4,128 px wide.
6. **No claim that the classes are clinically coherent categories.** "Skin Cancer / Lesions" is not a
   diagnosis (the page: "Not every skin lesion is malignant"); "Normal Skin" is drawn from a skin-*type*
   dataset, so "absence of disease" is not established for those images (Phase 2 §2/§8). The six folders
   are a photo-sorting taxonomy, not a differential-diagnosis list.
7. **No per-class conclusion about Fungal Infection or Hyperpigmentation beyond "weakest, small-n".**
   Fungal: n=29 original / n=40 corrected; one image is 3.4 / 2.5 points of recall. Hyperpigmentation:
   n=63 / n=50. Their F1 CIs span ~0.27–0.30 points (§6 below). Any sentence that explains *why* these
   classes fail, beyond colour/texture overlap, is speculation.

## 3. Per-class clinical relevance — which confusions matter

Confusion matrices below are this phase's refits from cached features; they reproduce the stored
per-class reports exactly (original: accuracy 0.8555, macro-F1 0.8262; corrected: 0.8984 / 0.7801).
Rows = true class, columns = predicted, order Acne, Fungal, Hyperpigmentation, Normal Skin,
Skin Cancer/Lesions, Vitiligo.

### 3.1 Original test (n=533; 77 errors, 14.5%)

| True \ Pred | Acne | Fungal | Hyper | Normal | Cancer | Vitiligo | Errors |
|---|---|---|---|---|---|---|---|
| Acne (70) | **56** | 2 | 7 | 3 | 1 | 1 | 14 |
| Fungal (29) | 2 | **22** | 2 | 0 | 3 | 0 | 7 |
| Hyperpigmentation (63) | 2 | 6 | **46** | 1 | 4 | 4 | 17 |
| Normal Skin (144) | 5 | 0 | 3 | **123** | 0 | 13 | 21 |
| Skin Cancer (91) | 0 | 2 | 2 | 0 | **87** | 0 | 4 |
| Vitiligo (136) | 3 | 0 | 5 | 5 | 1 | **122** | 14 |

Largest single off-diagonal cells: **Normal Skin → Vitiligo 13**; Acne → Hyperpigmentation 7;
Hyperpigmentation → Fungal Infection 6; Vitiligo → Normal Skin 5; Vitiligo → Hyperpigmentation 5;
Normal Skin → Acne 5. Error absorption (predicted − support): Normal Skin −12 (under-predicted),
Acne −2, while Cancer +5, Vitiligo +4, Fungal +3, Hyperpigmentation +2 absorb the errors — the model
over-calls disease classes and under-calls "Normal".

**Clinically, ranked by consequence (as a sorting task, not a diagnostic one):**

1. **Disease called "Normal Skin" — the false-reassurance direction: 9 of 389 diseased test images
   (2.3%).** Acne 3, Hyperpigmentation 1, Vitiligo 5, Fungal 0, Skin Cancer 0. The reassuring fact is
   that **no Skin Cancer image was called Normal** (0/91) and no Fungal image was either. The concerning
   fact is Vitiligo → Normal (5): depigmented patches read as healthy skin at 64×64 — the exact failure
   a screening use-case could least afford, and it is the second-largest Vitiligo error.
2. **Skin Cancer misses: 4 of 91 (recall 0.9560).** 2 called Fungal Infection, 2 called Hyperpigmentation.
   No Cancer image was called Normal or Acne. Conversely 9 non-Cancer images were called Cancer
   (Fungal 3, Hyperpigmentation 4, Acne 1, Vitiligo 1) — precision 0.9062. On this test set the model is
   *sensitive* to Cancer and pays for it with false alarms, which is the safer direction for a sorter —
   but with n=91 the recall CI is [0.892, 0.983] (§6): "only 4 missed" could be as many as ~10 in a
   fresh sample of the same size.
3. **The Vitiligo ↔ Hyperpigmentation pair (REPORT §3/§7.3's "clinically confusable" pair): 9 images
   cross between them** (Vitiligo → Hyper 5, Hyper → Vitiligo 4). This is a real, symmetric confusion —
   depigmentation vs dark patches at 64×64 colour statistics — but it is *not* the largest confusion in
   the matrix, and calling it "handled well" (REPORT §7.3) overstates it: Hyperpigmentation recall is the
   worst in the table (0.7302) and its errors scatter to *every* other class (Fungal 6, Cancer 4,
   Vitiligo 4, Acne 2, Normal 1).
4. **Hyperpigmentation is the least trustworthy class overall** (F1 0.7188, lowest recall, errors to all
   five other classes). Fungal Infection has the least trustworthy *predictions* (precision 0.6875: about
   3 in 10 predicted-Fungal images are really another condition — Acne 2, Hyperpigmentation 6, Cancer 2).
5. **Normal Skin → Vitiligo (13) is the single largest error cell and the least clinically alarming one:**
   healthy skin called depigmented — a false alarm in the benign direction, plausibly driven by lighting /
   pale-skin photos in the Normal class (which comes from a skin-type dataset, not a disease-free cohort).

### 3.2 Corrected test (n=1,063; 108 errors, 10.2%)

| True \ Pred | Acne | Fungal | Hyper | Normal | Cancer | Vitiligo | Errors |
|---|---|---|---|---|---|---|---|
| Acne (44) | **35** | 4 | 1 | 1 | 2 | 1 | 9 |
| Fungal (40) | 2 | **25** | 4 | 0 | 9 | 0 | 15 |
| Hyperpigmentation (50) | 4 | 4 | **33** | 5 | 3 | 1 | 17 |
| Normal Skin (697) | 7 | 0 | 9 | **654** | 0 | 27 | 43 |
| Skin Cancer (75) | 1 | 2 | 3 | 1 | **67** | 1 | 8 |
| Vitiligo (157) | 3 | 0 | 7 | 4 | 2 | **141** | 16 |

Largest cells: **Normal Skin → Vitiligo 27**; **Fungal Infection → Skin Cancer 9**; Normal → Hyper 9;
Vitiligo → Hyper 7; Normal → Acne 7. Disease → Normal: **11 of 366 (3.0%)** — worse than the original
split's 2.3%, and now including **1 Skin Cancer image called Normal** (vs 0/91 originally).
Skin Cancer misses: 8/75 (recall 0.8933, CI [0.803, 0.945]); Cancer false alarms: 16 (Fungal 9,
Hyper 3, Acne 2, Vitiligo 2; precision 0.8072, CI [0.710, 0.878]). The Fungal → Cancer cell (9/40 =
22.5% of Fungal test images) is the single most consequential hard-class error on the corrected split:
a fungal infection sorted into the malignancy bucket. It did not exist at this scale originally
(3/29). Every hard class got worse on the corrected split (Phase 5+6 §3.2); the confusion matrix shows
*where*: Fungal collapses into Cancer, Hyperpigmentation scatters, and Normal Skin's 27 Vitiligo errors
dominate the error count only because Normal Skin is 65.6% of the test set.

### 3.3 Leak-free-subset confusion (original test, n=437; 73 errors)

| True \ Pred | Acne | Fungal | Hyper | Normal | Cancer | Vitiligo |
|---|---|---|---|---|---|---|
| Acne (47) | **34** | 2 | 7 | 2 | 1 | 1 |
| Fungal (27) | 2 | **20** | 2 | 0 | 3 | 0 |
| Hyperpigmentation (56) | 2 | 6 | **39** | 1 | 4 | 4 |
| Normal Skin (97) | 5 | 0 | 3 | **77** | 0 | 12 |
| Skin Cancer (78) | 0 | 2 | 2 | 0 | **74** | 0 |
| Vitiligo (132) | 2 | 0 | 4 | 5 | 1 | **120** |

Per-class F1 on the leak-free subset: Acne 0.7391, Fungal 0.7018, Hyperpigmentation 0.6903,
Normal Skin 0.8462, Skin Cancer 0.9193, Vitiligo 0.8922 (vs headline 0.8116 / 0.7213 / 0.7188 /
0.8913 / 0.9305 / 0.8841). The error *pattern* is unchanged by decontamination — same largest cells
(Normal → Vitiligo 12, Acne → Hyper 7, Hyper → Fungal 6) — only the level drops. Leakage inflated the
score; it did not manufacture the confusion structure. That is a genuine robustness finding: the
per-class story in REPORT §7.2/§7.3 survives leakage correction in shape, not in level.

## 4. Which metric should lead, and why

**Macro-F1 must lead; accuracy must never lead alone.**

1. **Accuracy is composition-sensitive and the composition changed.** On the corrected split accuracy
   (0.8984) is 4.67 points above the composition-adjusted 0.8517 and 4.57 points above CV — it measures
   the test set's Normal-Skin share (65.6%) more than the model. On the original split accuracy and
   macro-F1 happen to agree (0.8555 vs 0.8262) only because all six classes score F1 > 0.70 there; that
   agreement is a property of that test set, not of the metric.
2. **The classes are not equally easy, and the clinical cost of error is not equal across classes.**
   Accuracy weights a Normal-Skin image and a Skin-Cancer image equally *in proportion to their
   frequency* — i.e. it weights the easiest, largest class most. Macro-F1 weights the six conditions
   equally, which matches the task ("sort into 6 groups") and matches the report's own stated headline
   policy (REPORT §5.4: "macro-F1 as the headline metric").
3. **Macro-F1 is the only headline that got *worse* on the corrected split (0.8262 → 0.7801) while
   accuracy got *better* (0.8555 → 0.8984).** A metric that improves when the model gets worse on every
   hard class is disqualified as the lead metric. Weighted-F1 (0.9008 corrected) is worse still — it is
   accuracy in disguise on this split.
4. **Per-class F1 with CIs (§6) should accompany macro-F1 in every table**, because macro-F1 hides that
   the 0.78 is an average of 0.96 (Normal) and 0.62 (Hyperpigmentation). The honest headline format is:
   "macro-F1 0.7801 (n=1,063; 95% CI 0.735–0.818); per-class F1 0.62–0.96".
5. Accuracy retains one legitimate role: the majority-baseline comparison (0.2702 original, 0.6557
   corrected) and the quality gate — but the gate itself should be restated in macro-F1 terms, since a
   90% accuracy gate is trivially passable on a 65.6%-majority test set by a model that is mediocre on
   every minority class.

## 5. TRIPOD+AI / CLAIM-style standards check

This is a model-development report on a public image collection, not a clinical prediction model — so
TRIPOD+AI (2024) and CLAIM (2024) apply by analogy, and the clinical-validity half of both checklists is
largely *not applicable* rather than merely unmet. The distinction matters: the project should not be
failed for lacking a reader study it never claimed, but it must not borrow clinical credibility from
checklist items it cannot satisfy. Assessed against the Phase 2–6 record:

### 5.1 Reproducibility half — mostly met, with the defects already recorded

| Item (TRIPOD+AI / CLAIM) | Verdict | Evidence |
|---|---|---|
| Title/abstract identify model development, data, setting | Met | REPORT §1/§2; dataset, classes, split, metrics all stated |
| Data source, eligibility, dates | Met | Kaggle collection, Version 2, 2026-10-29; 9,791 images; per-class counts reproduced exactly (Phase 2 §1) |
| Outcome definition | **Not met in substance** | "Outcome" = uploader folder label; no adjudication, no reference standard (see §5.2) |
| Predictors defined, timing, measurement | Met | 27 features fully listed (REPORT §5.3); 64×64 resize; extraction code in notebook |
| Sample size / flow | Met | Full flow 9,791 → 8,355 → 6,968/854/533 (original); corrected flow 7,763 → 6,258/442/1,063 |
| Missing data | Met | 0 NaN in features.csv; 0 unreadable images (Phase 2) |
| Model development: algorithms, hyperparameters, tuning | Partial | All 6 models + hyperparameters stated; but tuning/selection was by test accuracy (P56-1) — the procedure is disclosed, the flaw is not fixed |
| Internal validation | Partial | 3-fold CV on train only (correct); but no untouched holdout; single seed 42; no repeated-seed stability |
| Performance measures + uncertainty | Partial | Accuracy/macro-F1/per-class reported; **no CIs in the project** (audit adds them: Phase 5+6 §5.1, §6 here); calibration absent from the project (audit-computed §7) |
| Code / data availability | Partial | Notebook + cached CSVs present; no model file; data via Kaggle (public); `build_notebook.py` not updated with builder fixes (REPORT §12) |
| Limitations disclosed | Partial | REPORT §5.2 discloses 5 defects honestly — but two of its verdicts ("not leakage", "cannot leak") are now known wrong (§9), and the licence is stated as CC0 without verification |

### 5.2 Clinical-validity half — not met, and mostly not applicable to this design

| Item | Verdict | Evidence |
|---|---|---|
| Reference standard / ground truth | **Absent** | No biopsy, no dermatologist label, no adjudication; folder labels only (Phase 2 §2) |
| Patient/lesion identity, de-duplication at patient level | **Not verifiable** | No patient/lesion IDs; image-level grouping only; same-person leakage unmeasurable |
| External validation | Absent | No second dataset, no held-out clinic, no independent replication (Phase 4 verdict I: Weak) |
| Subgroup / fairness analysis (skin tone, age, sex) | **Impossible from the data** | No demographic metadata exists; dataset page: demographic coverage unestablished |
| Decision thresholds / clinical utility / net benefit | Absent | No threshold analysis, no decision-curve, no intended-use workflow; correctly, no clinical use is claimed in the abstract |
| Failure / error analysis | Partial in project; now complete in audit | REPORT §7.3 gives the confusion *figure* but no off-diagonal counts and no error-direction analysis; this phase supplies the counts (§3) |
| Explainability | Weak | Handcrafted features are interpretable in principle; no feature importance, no ablation, no SHAP/permutation analysis in the project (Phase 4 G: Weak; audit ablation Phase 5+6 §6) |
| Intended use, target population, care setting | Not stated as clinical | Correctly research-only; the paper must keep it that way and not drift into screening language |

**Net assessment:** as a *reproducible benchmarking report* the work is above the field's median (exact
counts, disclosed defects, grouped split, CV discipline); as a *clinical prediction model* it scores
near zero on the validity half — which is fine, because it is not one, provided the final paper says so
in the same breath as its numbers. The standards failure in the current REPORT.md is not the absence of
clinical validation; it is that §§7.5/8 borrow clinical-adjacent language ("honest ceiling",
"clinically confusable … handled well", "not leakage") while the validity half is empty.

## 6. Honest scope sentence (for the final paper)

> On the 9,791-image, six-class Facial Skin Conditions – Real Image Collection, after removing
> duplicate files and splitting by duplicate group, a 27-feature handcrafted colour-and-texture SVM
> (RBF, C=10) sorts uploader-labelled facial photos with macro-F1 0.8262 on the original grouped split
> (n=533; 95% CI 0.785–0.863) and 0.7801 on the leakage-free corrected split (n=1,063; 95% CI
> 0.735–0.818); on the 437 original-test images with no near-duplicate in training it scores macro-F1
> 0.7981, so the original headline was inflated by ~2.8 macro-F1 points; the labels are unverified
> folder labels with no clinical ground truth, no patient identifiers and no external validation, and
> the model is a research baseline for sorting photos, not a diagnostic tool.

---

# PART B — PHASE 10: ROBUSTNESS / SENSITIVITY

## 7. Error analysis — summary (detail in §3)

- **Errors are concentrated, not diffuse.** Original test: 77 errors; the top 3 cells (Normal → Vitiligo 13,
  Acne → Hyper 7, Hyper → Fungal 6) are 34% of all errors. Corrected test: 108 errors; the top 3 cells
  (Normal → Vitiligo 27, Fungal → Cancer 9, Normal → Hyper 9) are 42% of all errors.
- **Errors flow downhill in difficulty:** the hard classes (Fungal, Hyperpigmentation) lose images to each
  other and to Cancer; the easy class (Normal Skin) donates errors to Vitiligo; Cancer almost never loses
  images to Normal (0 orig, 1 corr) but absorbs Fungal/Hyperpigmentation errors.
- **The error structure is leakage-independent** (§3.3): the leak-free subset shows the same confusion
  pattern at a lower level. The model's weaknesses are properties of the features and the labels, not
  artefacts of leaked test images.
- **What the project never did:** no error review of individual images, no sampled manual review of the
  1,422 cross-class near-duplicate pairs (the label-noise ceiling), no analysis of whether errors track
  image resolution/source (Acne photos are 3,112×3,456 median; Normal Skin uniformly 640×640 — a
  source-confound signal noted in Phase 2 §8, never measured). The 27-feature model could be partly
  learning "which source collection this photo came from" rather than "which condition" — unmeasured,
  recorded as open item OI-9 below.

## 8. Near-duplicate sensitivity and the worst-case bound

### 8.1 The measured effect (original split; Phase 5+6 §2, recomputed exactly here)

| Quantity | Value |
|---|---|
| Test images with a true near-duplicate (H ≤ 4) in train | 96 / 533 (18.0%) |
| …with an identical-hash (H = 0) partner in train | 31 / 533 (5.8%) |
| Accuracy on flagged images | 0.9583 (92/96) |
| Accuracy on unflagged images | 0.8330 (364/437) |
| Identical-hash test images correct | 31/31 (1.0000) |
| Leak-free-subset score | **accuracy 0.8330, macro-F1 0.7981** (n=437) |
| Headline − leak-free | −2.25 accuracy points, −2.81 macro-F1 points |

**Excess-correct arithmetic (stated plainly, as in Project 60's Phase 10):** the 96 flagged images
contribute 92 correct predictions. At the unflagged rate (0.8330) they would contribute 96 × 0.8330 =
80.0 correct. The excess is 92 − 80.0 = **12.0 correct predictions**, i.e. 12.0 / 533 = **2.25 points of
headline accuracy**. The same arithmetic in macro-F1 terms is 0.8262 − 0.7981 = 2.81 points. This is the
*measured* leakage-associated uplift. It is an association measurement, not a causal decontamination:
flagged images are disproportionately Normal Skin (47/96) and Acne (23/96), and near-duplicates are by
construction the easiest images. The cleanest causal evidence is the Hamming-0 subset: 31/31 correct,
which cannot be explained by class mix.

### 8.2 Worst-case bound (original split) — extreme, not plausible

Assume the most hostile reading: **every one of the 92 correct predictions on flagged images was caused
solely by leakage and would have been wrong without it.** Flip all 92 to a wrong label (Acne, or Normal
Skin where Acne was already predicted):

- Accuracy floor: (456 − 92) / 533 = 364 / 533 = **0.6829**.
- Macro-F1 floor (same flip): **0.6710**.

So the coherent worst case is: *if all leakage benefit were pure artefact, the true accuracy could be as
low as 0.683 and the true macro-F1 as low as 0.671.* The plausible range is far narrower — the
leak-free-subset measurement (0.8330 / 0.7981) already removes the flagged images entirely, and the
corrected split (0.7801 macro-F1, leakage-free by construction) corroborates it. The worst-case bound's
job is to show the *maximum* damage leakage could have done, not the likely damage: the headline 0.8555
cannot be defended below 0.683 without the leak-free measurement, and with it, the defensible figure is
0.8330 / 0.7981. Note also that the bound is one-sided in the other direction too: flagged images are
the *easiest* images, so removing them makes the remaining set harder than a fresh random test set would
be — the leak-free-subset score is, if anything, a slightly pessimistic estimate of the model's ability
on uncontaminated images.

### 8.3 Residual sensitivity — the corrected split and the Hamming 5–8 probe

The corrected split is leak-free under the stated Hamming ≤ 4 rule (0 cross-split true pairs, re-verified
here: 0 of 1,063 test images has an H ≤ 4 partner in train). But the threshold is arbitrary, so this
phase probed one step beyond it — exact enumeration of Hamming 5–8 pairs among the 7,763 corrected kept
files:

| Hamming distance | Cross-split pairs (corrected) | Within-split pairs |
|---|---|---|
| 5 | 559 | 17,473 |
| 6 | 1,328 | 24,348 |
| 7 | 3,074 | 32,375 |
| 8 | 6,199 | 40,890 |
| **5–8 total** | **11,160** | 115,086 |

Per test image: **882 / 1,063 (83.0%)** of corrected test images have a Hamming ≤ 8 partner in train;
264 / 1,063 (24.8%) have a Hamming-5 partner (one bit beyond the threshold). On the original split the
corresponding figures are 362 / 533 (67.9%) at H ≤ 8 and 169 / 533 at H = 5.

**Does that residual similarity inflate the corrected score? The probe says no:**

| Corrected-test subset | n | Accuracy | Macro-F1 |
|---|---|---|---|
| Full corrected test | 1,063 | 0.8984 | 0.7801 |
| No H = 5 partner in train | 799 | 0.8924 | 0.7668 |
| No H ≤ 8 partner in train | 181 | 0.8508 | **0.8123** |
| Original test, no H ≤ 8 partner in train | 171 | 0.8187 | 0.7439 |
| Original test, no H = 5 partner in train | 364 | 0.8269 | 0.7930 |

Removing every test image with even a Hamming-8 lookalike in train does *not* lower the corrected
macro-F1 — it raises it (0.7801 → 0.8123, though on only n=181 with a different class mix: Vitiligo
70/181 = 38.7%, Normal Skin only 39/181). There is no residual-inflation signal at Hamming 5–8. Two
cautions: (a) Hamming 5–8 on an 8×8 average hash is weak similarity — at H=8 half the bits differ, so
most of these "partners" are merely similar-looking photos, not near-copies; the probe tests the
threshold's fragility, not a leak. (b) The H ≤ 8-free subset is small and composition-shifted, so its
0.8123 is a sensitivity check, not a new headline.

**What cannot be bounded at all: same-person leakage.** No patient or lesion identifiers exist, so no
enumeration — at any Hamming distance — can rule out the same person appearing in train and test. The
worst case there is unquantifiable: if a substantial share of test images depicted training patients,
the corrected 0.7801 would itself be inflated by an unknown amount. The final paper must state this as
an unmeasurable residual risk, not as a zero. (The sibling dataset's page says the same about its own
grouping: visual-similarity grouping "may occasionally merge distinct individuals" and "some duplicate
variants may remain undetected".)

### 8.4 Sensitivity summary table

| Sensitivity | Measurement | Effect on headline |
|---|---|---|
| Leakage, original split (H ≤ 4) | 96/533 flagged; 0.9583 vs 0.8330 | −2.25 acc pts, −2.81 macro-F1 pts (measured); worst-case floor 0.6829 / 0.6710 |
| Residual similarity, corrected split (H 5–8) | 882/1,063 test images have H ≤ 8 partner in train | No inflation signal: H ≤ 8-free subset 0.8508 / 0.8123 |
| Same-person leakage | Unverifiable, no IDs | Unbounded; must be stated as a limitation |
| Test composition, corrected split | 65.6% Normal Skin | Accuracy +4.67 pts vs composition-adjusted; macro-F1 unaffected in construction but fell 4.61 pts |
| Test-selection (see §10) | Bootstrap winner's curse mean +0.14 acc pts | Small on average; p95 +2.63 pts |

## 9. Per-class confidence intervals (this phase; bootstrap 2,000 resamples, seed 42; Wilson z=1.96)

### 9.1 Original test (n=533)

| Class | Support | Recall [95% CI] | Precision [95% CI] | F1 [bootstrap 95% CI] |
|---|---|---|---|---|
| Acne | 70 | 0.8000 [0.692, 0.877] | 0.8235 [0.716, 0.896] | 0.8116 [0.730, 0.877] |
| Fungal Infection | 29 | 0.7586 [0.579, 0.878] | 0.6875 [0.514, 0.821] | 0.7213 [0.567, 0.841] |
| Hyperpigmentation | 63 | 0.7302 [0.610, 0.824] | 0.7077 [0.588, 0.804] | 0.7188 [0.629, 0.798] |
| Normal Skin | 144 | 0.8542 [0.787, 0.903] | 0.9318 [0.876, 0.964] | 0.8913 [0.852, 0.926] |
| Skin Cancer / Lesions | 91 | 0.9560 [0.892, 0.983] | 0.9062 [0.831, 0.950] | 0.9305 [0.890, 0.965] |
| Vitiligo | 136 | 0.8971 [0.835, 0.938] | 0.8714 [0.806, 0.917] | 0.8841 [0.841, 0.922] |

Reading: only Skin Cancer's F1 CI stays above 0.89; Fungal Infection's spans 0.567–0.841 (0.27 wide) —
its point estimate 0.7213 is compatible with anything from "worst class by far" to "mid-table". No
ranking between Fungal (0.7213) and Hyperpigmentation (0.7188) is supportable: their CIs overlap almost
completely.

### 9.2 Corrected test (n=1,063)

| Class | Support | Recall [95% CI] | Precision [95% CI] | F1 [bootstrap 95% CI] |
|---|---|---|---|---|
| Acne | 44 | 0.7955 [0.655, 0.889] | 0.6731 [0.538, 0.785] | 0.7292 [0.625, 0.824] |
| Fungal Infection | 40 | 0.6250 [0.470, 0.758] | 0.7143 [0.549, 0.837] | 0.6667 [0.525, 0.777] |
| Hyperpigmentation | 50 | 0.6600 [0.522, 0.776] | 0.5789 [0.450, 0.698] | 0.6168 [0.500, 0.721] |
| Normal Skin | 697 | 0.9383 [0.918, 0.954] | 0.9835 [0.971, 0.991] | 0.9604 [0.950, 0.970] |
| Skin Cancer / Lesions | 75 | 0.8933 [0.803, 0.945] | 0.8072 [0.710, 0.878] | 0.8481 [0.783, 0.903] |
| Vitiligo | 157 | 0.8981 [0.841, 0.936] | 0.8246 [0.761, 0.874] | 0.8598 [0.816, 0.899] |

Reading: the three hard classes have F1 CIs 0.20–0.25 wide even at n=40–50; Hyperpigmentation's CI
[0.500, 0.721] does not overlap Normal Skin's [0.950, 0.970] — the easy/hard gap is real — but the
corrected-vs-original per-class drops (e.g. Hyperpigmentation 0.7188 → 0.6168) are *not* individually
significant: the CIs overlap ([0.629, 0.798] vs [0.500, 0.721]). The aggregate macro-F1 drop is the
story, not any single class's drop.

### 9.3 Subgroup analysis

No demographic, skin-tone, age, sex, source, or acquisition subgroup exists in the data (Phase 2 §8), so
no subgroup analysis beyond per-class is possible. The per-class tables above *are* the subgroup analysis
the data supports. A source-subgroup analysis (ISIC vs SCIN vs ACNE04 vs skin-type photos) is impossible
without per-image source attribution, which the download does not contain — open item OI-9.

## 10. Calibration (audit-computed — NOT project output)

**Status in the project: missing.** The notebooks use `SVC(probability=False)` (default); no predicted
probabilities are stored anywhere in the project, no Brier score, log-loss, ECE, or reliability diagram
exists in either notebook or in REPORT.md. The numbers below are this phase's audit computation: the SVM
C=10 refit with `SVC(probability=True)` (Platt scaling, internal 5-fold CV on train only), evaluated on
the test sets. Hard predictions are unchanged by the probability refit (accuracy 0.8555 / 0.8984 and
macro-F1 0.8262 / 0.7801 reproduce exactly), so the calibration numbers describe the same classifier.

| Metric | Original test (n=533) | Corrected test (n=1,063) |
|---|---|---|
| Brier score (multiclass, mean sum of squared errors) | 0.2079 | 0.1533 |
| Log-loss | 0.4159 | 0.3106 |
| Expected Calibration Error (10 equal-width bins) | 0.0297 | 0.0351 |
| Mean max confidence | 0.8416 | 0.8702 |

Reliability detail (original): the top confidence bin [0.9, 1.0] holds 282/533 test images (52.9%) at mean
confidence 0.9706 vs accuracy 0.9752 — essentially calibrated, very slightly under-confident. The middle
bins are noisier ([0.4, 0.5]: n=33, conf 0.4581 vs acc 0.5152; [0.6, 0.7]: n=38, conf 0.6462 vs acc
0.6053). Corrected: top bin holds 669/1,063 (62.9%) at conf 0.9695 vs acc 0.9821 — again slightly
under-confident at the top; the [0.5, 0.6] bin (n=55) is the worst-calibrated (conf 0.5477 vs acc 0.5091).

**Interpretation:** ECE ≈ 0.03 on both splits is *good* calibration for a Platt-scaled SVM — the model's
confidence means roughly what it says. But three caveats: (1) these are audit-computed Platt probabilities,
not the project's outputs — the project as published has no calibrated probabilities and must not claim
any; (2) calibration was measured on the same test sets used for model selection, so it shares the
selection caveat (§11); (3) the corrected-split Brier/log-loss look better (0.1533/0.3106) largely because
the test set is 65.6% Normal Skin, the class the model is most confident and most accurate on — the
numbers are composition-flattered exactly like the accuracy. Per-class calibration (especially Fungal and
Hyperpigmentation, where the model is least accurate) was not computed — the top-bin analysis dominates
because 53–63% of test images sit in it. A per-class reliability breakdown is open item OI-10. The final
paper may report these audit numbers only if it attributes them as audit-computed and folds a probability
calibration step into the final notebook (Phase 12).

## 11. Test-selection effect — quantified

### 11.1 What happened

Work notebook cell 30 selects by test accuracy; cell 33 triggers the C=1 refit from the train–test gap;
the quality gate is evaluated on test. There is no untouched holdout (Phase 5+6 §5.5, P56-1). The
mitigating fact is that CV ranking picks the same winner (SVM 0.8581 > XGBoost 0.8553 > MLP 0.8397 >
RF 0.8391 > LR 0.7644), so selection did not change *which* model was kept — only *how good it looks*.

### 11.2 Bootstrap estimate of the winner's curse (this phase)

Method: refit all six models on the original split from cached features (reproduces Phase 5+6 §1.1 to
within one image on RandomForest — see note below); 2,000 bootstrap resamples of the test set (seed 7);
in each resample, select the best model by bootstrap test accuracy (and separately by bootstrap
macro-F1); measure that model's accuracy on the *original* test set; the gap is the selection optimism.

| Selection criterion | Mean optimism | 95th percentile | Max over 2,000 resamples |
|---|---|---|---|
| Test accuracy | **+0.14 points** | +2.63 points | +4.88 points |
| Test macro-F1 | **+0.34 points** | +3.37 points | +6.99 points |

Reading: on average, picking the winner on this test set inflates its reported score by only ~0.1–0.3
points — small, because the six models' test predictions are highly correlated (they mostly agree) and
the winner's margin over XGBoost is only 2.25 points. But the *tail* matters: in 5% of bootstrap worlds
the winner's-curse inflation exceeds 2.6 points of accuracy (3.4 of macro-F1). The test-selection flaw
is therefore a small *expected* bias with a non-trivial *possible* bias — and it is unquantifiable in the
one world that actually happened, because the selection and the evaluation used the same 533 images.
Two further bounds: (a) the SVM–XGBoost test gap (2.25 pts) vs CV gap (0.28 pts) implies the
test-selection step added ~1.97 points to the *margin*, if the CV gap is the unbiased margin; (b) the
CV estimate itself (0.8581) is selection-free for the fixed C=10 settings and agrees with the test score
(0.8555) — so the headline is not wildly inflated by selection, it is inflated by leakage (§8) and
flattered by composition on the corrected split (§4).

Note on the refit: this phase's RandomForest refit scored test 0.8049 (429/533) vs Phase 5+6's 0.8030
(428/533) — a one-image difference, likely from parallel-execution RNG ordering (`n_jobs=2` here). All
other five models reproduce Phase 5+6 exactly. The bootstrap estimate is unaffected at the precision
reported (0.1 points).

### 11.3 What the flaw costs the paper

The paper cannot present 0.8555 / 0.8262 as unbiased estimates of the selected model's performance. The
honest presentation is: "selected by test accuracy among six models; CV (0.8581) is the selection-free
estimate for the fixed settings; bootstrap winner's-curse mean +0.14 points, 95th percentile +2.63
points." The fix is the design in §12.

## 12. Validation-split / nested-CV design (NOT executed — design only)

A design that would fix the test-selection flaw (P56-1) and the corrected-split composition flaw
(P56-5) together. Nothing below was run; it is specified here for Phase 12.

**Precondition (must happen first): tighten the similarity definition (C-03).** The Hamming ≤ 4 +
transitive-closure grouping produces mega-groups (2,451 images in the true graph; 578-image Normal Skin
group in the corrected split) that make any group-aware split composition-unstable. Adopt the sibling's
gate — 64-bit pHash Hamming ≤ 5 *plus* ResNet-50 embedding cosine ≥ 0.90 — or, if no embedding model is
available, Hamming ≤ 2 on the 8×8 aHash with no transitive chaining beyond size 50 (split mega-groups by
visual inspection or cap group size). Re-derive groups, re-run removal, and verify the largest group is
< 2% of the clean set before splitting. Until this is done, any new split risks repeating the corrected
split's 65.6%-Normal test set.

**Design — nested group-aware CV with a locked holdout:**

1. **Outer split (once, seed 42):** group-aware split of the clean set into development (80%) and locked
   holdout (20%), stratified by class *within* the group constraint (use iterative group-stratified
   assignment; report the per-class shares and reject the draw if any class's holdout share differs from
   its overall share by > 3 points — this is the check the corrected split failed).
2. **Inner loop (model selection, development set only):** 3-fold group-aware CV (same grouping) over the
   development set; all six models plus the C grid {0.1, 1, 10} for the SVM; select by inner-CV macro-F1
   (primary) with accuracy as secondary. The scaler goes inside a `Pipeline` in every fold (fixes C-05).
3. **Outer evaluation:** refit the selected model on the full development set; evaluate *once* on the
   locked holdout. Report macro-F1 (primary), accuracy, per-class F1 with bootstrap CIs, and the
   audit-computed calibration (Brier/log-loss/ECE from a `CalibratedClassifierCV` wrapper, not
   `SVC(probability=True)` — the latter is deprecated in scikit-learn 1.9).
4. **Stability:** repeat steps 1–3 with seeds 43 and 44 (three outer draws total); report the mean and
   range of holdout macro-F1 across seeds — this measures the split-draw variance (P56-7) that no current
   number captures. Expected cost: ~3× the current compute (feature extraction is cached; model training
   is seconds).
5. **Reporting rule:** the holdout numbers are reported once, with their seed; the inner-CV numbers are
   the selection evidence; the two are never mixed. The quality gate (macro-F1 ≥ 0.90, restated from the
   current accuracy gate) is evaluated on the holdout only.
6. **Corrected-split comparison:** run all six models (not just the SVM) on the corrected split as an
   interim step, so the corrected split has a comparison table (Phase 5+6 open item 3) — but do not treat
   the corrected split as the final design, because its composition is broken.

**What this design does not fix:** same-person leakage (no IDs — unfixable from this data); label noise
(needs the sampled manual review of cross-class pairs, REPORT §10 item 2); the missing deep-learning
comparator (needs a separate experiment, Phase 4 open item 3).

## 13. Open items (Phases 9+10; P910-* are new, others carried)

| # | Item | Owner phase |
|---|---|---|
| P910-1 | **Major — REPORT.md §§2/4/5.5/7.5/8 "not leakage" / "cannot leak" / "leakage-free" sentences must be withdrawn or rewritten** (see §14, O-1/O-2/O-9/O-10/O-12/O-19/O-21). The original split leaks; the corrected split is leak-free only under Hamming ≤ 4. | Phase 12 / 22 |
| P910-2 | **Major — "first duplicate audit / first duplicate-group-aware split" must be narrowed** per Phase 4 §3 (sibling dataset published grouped splits first); use "first model benchmark evaluated on a duplicate-group-aware split derived independently from the raw collection". | Phase 12 / 22 |
| P910-3 | **Major — licence "CC0" must be corrected or confirmed** from Kaggle dataset metadata (Phase 2 P2-1; REPORT §6/§12). | Phase 12 / 22 |
| P910-4 | **Major — test-selection flaw needs the §12 design** (nested group-aware CV + locked holdout, 3 seeds) before any headline is presented as unbiased. | Phase 12 |
| P910-5 | **Major — similarity definition must be tightened (C-03)** before any new split; otherwise the next split repeats the corrected split's composition failure. | Phase 12 |
| P910-6 | Minor — per-class CIs (§9) and audit calibration (§10) should be folded into the final notebook/report, attributed as audit-computed until the notebook produces them itself. | Phase 12 |
| P910-7 | Minor — "SVM wins / best honest model" wording must become "highest point estimate; difference vs XGBoost not significant (McNemar p=0.14)". | Phase 12 / 22 |
| P910-8 | Minor — quality gate should be restated in macro-F1 terms; a 90% accuracy gate is passable by composition on a majority-heavy test set. | Phase 12 |
| OI-9 | Unmeasured source-confound: test whether errors / accuracy track image resolution or source collection (Acne median 3,112×3,456 vs Normal Skin uniformly 640×640). Needs per-image source attribution, which the download lacks. | Phase 12 |
| OI-10 | Per-class calibration breakdown (reliability per class, esp. Fungal/Hyperpigmentation) not computed; top-bin analysis dominates the current ECE. | Phase 12 |
| OI-11 | Same-person leakage is unquantifiable (no IDs) — must be stated as a limitation in the final paper, not left implicit. | Phase 22 |
| OI-12 | Carried: sampled manual review of the 1,422 cross-class near-duplicate pairs (label-noise ceiling); deep-learning comparator on the grouped split; uncleaned-random-split re-run; mikedelong notebook live-browser verification (Phase 4 open item 1); 5-of-6 model rows now reproduced (Phase 5+6) but still local-run values; P56-2 `results_summary.csv` final_* provenance break. | Phase 12 |

## 14. Overreaching sentences in REPORT.md — quoted verbatim with section numbers

Method: every sentence below was read in the on-disk `github/REPORT.md` and is quoted exactly; the
"why it overreaches" column cites the phase record that disproves or qualifies it. README.md repeats two
of these (heading "Leakage-free by design" and its "so near-identical images cannot leak across train,
validation and test" sentence, README lines 27–29) — those are noted, not double-counted. **23 sentences.**

| # | REPORT.md location | Verbatim sentence | Why it overreaches |
|---|---|---|---|
| O-1 | §2 Abstract | "so near-identical images cannot leak across splits." | False for the original split: 11,737 true near-duplicate pairs span splits; 96/533 test images (18.0%) have a near-duplicate in train (Phase 3 C-01; Phase 5+6 §2). |
| O-2 | §2 Abstract | "but CV (0.8582) and test (0.8555) agree, so the gap is train memorisation, not leakage." | The second clause is wrong: CV–test agreement coexists with 18% test leakage, partly *because* train–val leakage (5,175 pairs) inflates CV too (Phase 5+6 §5.4). |
| O-3 | §2 Abstract | "The work's contribution is the first duplicate audit, the first duplicate-group-aware split, the first full multi-model comparison, and the first handcrafted-feature result on this collection" | "First duplicate audit" and "first duplicate-group-aware split" are unqualified and contradicted by the sibling dataset, which published similarity-grouped splits first (Phase 4 §3). The last two clauses stand. |
| O-4 | §3 Gap 1 | "No duplicate or label audit exists." | False: the curator's sibling dataset audited with SHA-256, pHash and ResNet-50 embeddings and quarantined 6 conflicting images (Phase 4 §3). |
| O-5 | §3 Gap 2 | "No leakage-free evaluation exists." | Overstated: the sibling dataset published group-aware train/val/test splits with a leakage audit finding no cross-split overlap — no *model* was benchmarked on them, but a leakage-free *evaluation design* existed (Phase 4 §3). |
| O-6 | §3 (after the five gaps) | "This work fills all five: a full md5 and average-hash duplicate audit with exact counts; a duplicate-group-aware split; a handcrafted-feature model with a six-model comparison; a macro-F1 headline with a full per-class report; and a CPU-only pipeline." | "Fills all five" + "exact counts": the audit's pair count (13,867) is 7.8× under the true count (107,885) and the split leaks (Phase 3 C-01). Gaps 1–2 are not filled as claimed. |
| O-7 | §3 | "DeLong's notebook has zero mentions of duplicate, hash, md5 or group handling." | Stated as fact; not independently verified in this audit — the notebook's contents could not be re-verified (Phase 4 §2.1, open item 1). Must be cited as REPORT.md's account pending a live-browser read. (Same for §11 ref. 1's protocol details: ResNeXt50 embeddings, random stratified split, 0.971 weighted F1.) |
| O-8 | §4 Innovation 1 | "First duplicate and label audit on this collection." | Contradicted by the sibling audit (Phase 4 §3). Narrow to "first published duplicate audit with exact per-class counts and a full removal record on the raw collection". |
| O-9 | §4 Innovation 2 | "First duplicate-group-aware split. Near-duplicate images are linked into 6,450 connected groups and each group is kept in a single split (GroupShuffleSplit, seed 42), so near-identical images cannot leak across train, validation and test." | Both halves fail: the sibling published grouped splits first, and the split leaks under the true pair graph (11,737 cross-split pairs). |
| O-10 | §5.2 Disclosed defects | "The kept model is C=10 because its CV (0.8582) agrees with its test score (0.8555) — the gap is train memorisation, not leakage." | "Not leakage" is wrong for the original split (see O-2). |
| O-11 | §5.4 Models and selection | "The final notebook keeps only the SVM RBF C=10 — the best honest model." | "Best" implies established superiority; the win over XGBoost is not significant (McNemar p=0.14; Phase 5+6 §5.2). Strongest supportable wording: "highest point estimate among the six models". |
| O-12 | §5.5 Cross-validation | "so the gap is honest capacity on a hard 6-class problem, not leakage: the model generalises exactly as well as CV predicts. Verdict: ceiling-limited, with mild train memorisation, not leakage." | "Not leakage" (twice) is wrong; CV is itself leakage-affected (train–val 5,175 pairs). The "ceiling-limited" verdict rests on the same CV–test agreement. |
| O-13 | §5.6 Duplicate audit | "A score measured on the uncleaned collection with a random split would be inflated by those leaked copies — that is the most likely explanation for the 0.971 reported elsewhere on this collection." | States an unmeasured counterfactual as near-fact ("would be inflated", "most likely explanation"). Phase 4 allows "plausibly leakage-inflated" as inference; the measurement that would justify "most likely" (re-running both pipelines on both splits, REPORT §10 item 3) was never done. |
| O-14 | §6 Dataset | "The dataset is a real-image collection of facial skin conditions (shanmukhadattaboda/facial-skin-conditions-real-image-collection, updated 2026-10-29, Version 2): 9,791 images in 6 classes, about 2.83 GB as a zip, CC0." | "CC0" is unverified and, as a blanket claim over a multi-source merge, contradicted by the Kaggle page's own text (original providers' terms apply; Phase 2 §6, P2-1). |
| O-15 | §2 Abstract; §6.1 | "an md5 and average-hash audit finds 1,436 exact or near-duplicate files, including 1,422 cross-class near-duplicate pairs and 13,867 near-duplicate pairs in total." | The 13,867 figure is the *stored-method* count, not the true count (107,885); "1,436 exact or near-duplicate files" overstates true duplication because aHash chaining merges distinct images into giant groups (Phase 2 P2-2; Phase 3 C-01/C-03). |
| O-16 | §7.1 Model comparison | "The SVM RBF C=10 wins on test accuracy (0.8555) and macro-F1 (0.8262), and its CV (0.8582) is the highest of the six." | "Wins" overstates a point-estimate ranking that is not significant vs XGBoost (p=0.14). The CV claim is true but the sentence presents the ranking as a victory. |
| O-17 | §7.3 Confusion analysis | "The Vitiligo vs Hyperpigmentation pair — the clinically confusable one — is handled well on the Vitiligo side (recall 0.8971) and worst on the Hyperpigmentation side (recall 0.7302)." | "Clinically confusable" + "handled well" borrows clinical framing for a folder-label sorting result with no clinical ground truth; the pair's 9 cross-errors are not even the largest confusion in the matrix (Normal → Vitiligo, 13). |
| O-18 | §7.5 Regularised refit | "The kept model stays C=10: its CV agrees with its test score, so the gap is memorisation, not leakage, and the refit trades real accuracy for a cosmetic gap." | "Not leakage" is wrong (see O-2); "cosmetic gap" dismisses the notebook's own 0.05 flag criterion — the gap was the author's stated overfitting signal, not a cosmetic concern. |
| O-19 | §8 Validation | "On a leakage-free grouped split, 0.8555 with handcrafted features is the honest ceiling of this approach" | "Leakage-free" is false for the split 0.8555 was measured on; "honest ceiling" is unsupported (single seed, no deep comparator, no ablation in the project, no CIs). |
| O-20 | §8 Validation | "The real ceiling here is not the model, it is the data: the labels are unverified, 1,422 near-duplicate pairs sit in different classes, and the two weakest classes have only 29 and 63 test images." | Asserts a causal ceiling ("not the model, it is the data") without the experiments that could separate the two — no label-verification review, no deep comparator, no feature ablation in the project. The three cited facts are true; the causal attribution is not established. (Also: the true cross-class pair count is 5,926, not 1,422.) |
| O-21 | §8 Validation | "the duplicate-group-aware split rules out near-duplicate leakage by construction." | False under the true pair graph: 11,737 true pairs span the splits the construction was supposed to protect (Phase 3 C-01; Phase 5+6 §2). |
| O-22 | §12 Reproducibility | "download the dataset (shanmukhadattaboda/facial-skin-conditions-real-image-collection, 9,791 images in 6 classes, CC0)" | Repeats the unverified "CC0" (see O-14). |
| O-23 | §6.2 / §2 | "After removing the 1,436 duplicates, the clean set is 8,355 images." | "The 1,436 duplicates" presents the removal count as a count of true duplicates; the true-rule removal deletes 2,028 files, and a substantial share of the 1,436 are distinct images caught by coarse-hash chaining, not duplicates (Phase 2 §5/§7; Phase 3 §6). |

**Count: 23 overreaching sentences quoted verbatim.** Of these, 9 are leakage sentences (O-1, O-2, O-6, O-9,
O-10, O-12, O-18, O-19, O-21 — the leakage cluster is the largest), 4 are "first"
sentences (O-3, O-4, O-5, O-8), 2 are licence (O-14, O-22), 2 are superiority wording (O-11, O-16),
and the rest are count/ceiling/clinical-framing overstatements. The abstract alone contains 4 (O-1, O-2,
O-3, O-15). Every one needs rewriting in Phase 12/22 — none is fixable by deleting a single word, because
several (O-2, O-12, O-19, O-21) state the paper's central validation verdict.

## 15. Phase 9+10 issue list (new in this phase)

| # | Severity | Issue |
|---|---|---|
| P910-1 | Major | REPORT.md's "not leakage" / "cannot leak" / "leakage-free" verdicts are wrong for the original split (O-1/O-2/O-9/O-10/O-12/O-18/O-19/O-21). |
| P910-2 | Major | "First duplicate audit / first duplicate-group-aware split" unqualified; sibling dataset published grouped splits first. |
| P910-3 | Major | Licence "CC0" stated as fact in REPORT §§6/12; unverified, contradicted by the Kaggle page text. |
| P910-4 | Major | No untouched holdout; test-selection bias quantified (bootstrap mean +0.14 acc pts, p95 +2.63) but only fixable by the §12 design. |
| P910-5 | Major | Corrected split is leak-free only under Hamming ≤ 4; same-person leakage unbounded and unmeasurable. |
| P910-6 | Minor | No calibration in the project; audit-computed ECE 0.0297/0.0351 (Platt SVC) is good but not project output. |
| P910-7 | Minor | No per-class CIs in the project; audit adds them (§9) — Fungal/Hyperpigmentation CIs span 0.27–0.30 points. |
| P910-8 | Minor | Error analysis in the project is figure-only (no off-diagonal counts); audit supplies counts (§3). Clinically the most consequential error direction (disease → Normal, 2.3% orig / 3.0% corr; Fungal → Cancer 9/40 corr) was never discussed. |
| P910-9 | Minor | "SVM wins / best honest model" wording overstates a non-significant ranking (McNemar p=0.14). |
| P910-10 | Info | RF refit one-image discrepancy in this phase (0.8049 vs Phase 5+6 0.8030) — immaterial, likely parallel RNG ordering; recorded for traceability. |

**Counts: Critical 0, Major 5 (P910-1–P910-5), Minor 4 (P910-6–P910-9), Info 1 (P910-10).**

---
*Phases 9+10 complete. Every new number above traces to `/tmp/61_p910_results.json` /
`/tmp/61_p910_resid.json` (scripts `/tmp/61_p910_analysis.py`, `/tmp/61_p910_resid.py`,
`/tmp/61_p910_resid2.py`) or to the cited phase record. No notebook was re-executed; no original file
was modified.*
