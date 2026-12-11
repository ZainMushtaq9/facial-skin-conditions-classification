# Phase 11 — Three Independent Journal Reviewers (Simulated) — Project 61: Facial Skin Conditions Classification

- **Date:** 8 Dec 2026
- **Worker:** Phase 11 worker (parent coordinator 0eb536b7)
- **Scope:** three simulated independent peer reviews (Technical; Statistical & Methodological; Domain Expert & Journal Editor) of the manuscript as represented by `github/REPORT.md` + `github/README.md` + the executed notebooks, followed by a consolidated revision plan, venue recommendation, and the strongest defensible contribution sentence.
- **Sources read first (full record, before writing any review):** `audit_logs/audit_log_61.md` (Phases 1–10); `working/61/phase2_dataset_audit.md`; `working/61/phase3_code_audit.md`; `working/61/phase4_novelty.md`; `working/61/phase5_6_model_validation.md`; `working/61/phase7_8_graphs_consistency.md`; `working/61/phase9_10_domain_robustness.md`; `kaggle-original/61-facial-skin-conditions/github/REPORT.md` (full text); `kaggle-original/61-facial-skin-conditions/github/README.md` (full text).
- **Method:** each review argues only from the cited audit record. No number in this document is invented: every figure traces to a phase document cited in-line. Where the audit itself computed a number (ablation, CIs, calibration, winner's curse), it is labelled "audit-computed, not project output". No notebook was executed; no original file was modified.
- **Evidence preservation (done at the start of this phase, before any review work):** the Phases 9+10 worker's analysis outputs lived only in `/tmp` and `/tmp` does not survive restarts. All six files were copied to `working/61/evidence_p910/` and verified by md5sum (source and copy identical for every file): `61_p910_results.json`, `61_p910_resid.json`, `61_p910_preds.npz`, `61_p910_analysis.py`, `61_p910_resid.py`, `61_p910_resid2.py`. The Phases 5+6 worker's `/tmp/61_p56_analysis.py` and `/tmp/61_p56_results.json` were still present and were copied to the same directory, also md5-verified. Eight files preserved in total.

## 0. Settled facts every reviewer uses (not re-litigated)

- Original split: SVM RBF C=10 test accuracy **0.8555** (n=533), macro-F1 **0.8262**, CV 0.8581 ± 0.0055 local / 0.8582 ± 0.0053 published. Corrected split: test **0.8984** (n=1,063), macro-F1 **0.7801**, CV 0.8527 ± 0.0055. Quality gate **BELOW 90% on both splits**.
- Leakage: original split leaks — **11,737** true near-duplicate pairs span splits; **96/533** test images (18.0%) have a near-duplicate in train; measured inflation **~2.3 accuracy points (~2.8 macro-F1)**; leak-free subset **0.8330 / macro-F1 0.7981**; coherent worst-case floor **0.6829 / 0.6710**. Corrected split: **0** true pairs span splits, but test is **65.6% Normal Skin**; composition-adjusted accuracy **0.8517**; macro-F1 must lead. Same-person leakage unbounded/unmeasurable (no patient IDs).
- C-01: near-duplicate enumeration misses 94,018/107,885 true pairs (87%). C-02: RGB EDA table/figure wrong (true R means 117–183 vs reported 62–119). C-03: Hamming ≤ 4 + chaining too coarse (2,451-image component). P56-2: `results_summary.csv` final_* columns contradict the work notebook's cell-35 output (C=1.0/0.8236 vs CSV C=10/0.8555) — provenance break.
- McNemar: SVM vs XGBoost **NOT significant (p=0.14)**. Test used for selection (no untouched holdout; bootstrap winner's curse mean +0.14 acc pts, p95 +2.63). Ablation (audit-computed): colour-only 0.7580, texture-only 0.6904, full 0.8555.
- Calibration: **MISSING** from the project (SVC probability=False, no probabilities stored); audit-computed Platt ECE 0.0297 original / 0.0351 corrected — good but not project output.
- Figures: **7 PASS / 1 FAIL** (`fig_rgb_means.png`). Consistency: **3 Critical, 7 Major, 11 Minor** — worst is the "leakage-free / not leakage" verdict stated 8 times.
- Novelty (Phase 4): Strong E + H, Moderate C + F, Weak A/D/G/I/J-practical, None B + J-clinical; "first" claims need narrowing; mikedelong protocol listing-level only; licence "CC0" NOT verified.
- Domain verdict: a competent sorter of uploader-labelled facial photos (leak-free macro-F1 ≈ 0.78–0.80), not a diagnostic tool; errors concentrate where a clinician would care most (disease→Normal 2.3% orig / 3.0% corr; Fungal→Cancer 9/40 corrected); per-class F1 CIs span 0.27–0.30 points for Fungal/Hyperpigmentation.
- Overreaching sentences: **23 verbatim** (Phase 9+10 §14, O-1–O-23) — largest cluster leakage (9), then "first" (4), CC0 (2), superiority wording (2).

## 0.1 What "simulated" means — limits of this phase (read first)

These are simulated reviews: three personas arguing from the same audit record, not three independent human experts and not a real submission. They are a stress test of the manuscript against the audit's own findings, designed to surface what real reviewers would attack. **This simulation does not guarantee acceptance at any venue, and it does not predict any journal's decision.** A real review would also judge writing quality at line level, check the revised notebook, and could raise objections no audit phase anticipated (for example, a reviewer who considers handcrafted-feature SVM work on this collection below a venue's novelty bar even after revision). The venue recommendation in §5 is a fit assessment verified by web search on 8 Dec 2026, not a submission, and no manuscript has been submitted anywhere.

---

# REVIEWER 1 — Technical Reviewer (algorithm selection, implementation, reproducibility, performance comparison)

## R1 Verdict: MAJOR REVISION

The work is technically competent and unusually reproducible for a Kaggle-origin manuscript — the original notebook re-executes cleanly with bit-exact outputs, the six-model comparison reproduces exactly on independent refit, and the corrected notebook already exists and runs. But the manuscript as submitted contains two wrong-number defects (C-01, C-02), a broken provenance link in its results file, and a comparison that cannot support its headline claim. I would not accept it as written. With the MUST-FIX corrections (§4, M1–M12) and the corrected-split multi-model comparison (S3), it becomes a defensible methods/benchmark paper. The deep-learning comparator (S4) is the one addition that would change my assessment from "acceptable benchmark" to "strong paper"; without it I would still recommend acceptance after major revision, provided the claims are cut down to what the numbers support.

## R1.1 Major concerns

**R1-M1 — The duplicate enumeration is wrong by 7.8×, and the central claim built on it is false (C-01; Phase 3 §6; Phase 8 P78-C1/C3).**
The notebook's bucket-skip (`if len(idxs) > 200: continue`, cell 9) silently discards 94,018 of 107,885 true Hamming ≤ 4 pairs (87.1%). The stored count of 13,867 pairs, the 1,436 removed files, the 6,450 groups and the 1,422 cross-class pairs are all incomplete-enumeration values, stated as exact audit results in the Abstract, §3, §5.6, §6.1, §6.2 and README. Worse, 11,737 true pairs span the splits, so "near-identical images cannot leak across splits" (REPORT §2, §4, README "Leakage-free by design") is disproved by the project's own definition of near-duplicate. This is not a minor erratum: it is the paper's headline methodological contribution, and it is wrong in the submitted version. The corrected notebook fixes the enumeration (107,885 pairs; 2,028 removed; 7,763 kept), but the manuscript reports none of the corrected numbers. *Required: M2 + M1 (exact wording in §4).*

**R1-M2 — The RGB EDA table and figure are wrong by construction (C-02; Phase 3 §5; Phase 7 §2; Phase 8 P78-C2).**
Cell 12 indexes a 4-D stack as `stack[:,:,k]` — image columns, not channels. True R means are 117.4–184.9; the report prints 62.5–118.9 (R under-reported by 44.8–67.1 points per class), and `fig_rgb_means.png` (the only FAIL of 8 figures) reproduces the wrong values. The identical Acne stds (55.3/55.3/55.3) are the bug's fingerprint, visible in the printed table. One narrative sub-claim is also false: "Normal Skin is the darkest in red" — Acne (117.4) is darker than Normal Skin (119.1). The model features are unaffected (cell 23 indexes correctly), which the authors should say plainly, but a wrong EDA table in a paper whose EDA is a selling point is a major defect. The corrected figure already exists in `reexec_corr/`; it must replace the published one. *Required: M3.*

**R1-M3 — The results file contradicts the work notebook about which model is final (P56-2; Phase 5+6 §7; Phase 8 P78-M7).**
The work notebook's cell-35 stored output says the final model is SVM C=1.0 (test 0.8236, macro-F1 0.7973). Both on-disk `results_summary.csv` copies say final = SVM C=10 (0.8555 / 0.8262). The CSV was edited or regenerated with different final columns and no recorded step, and `select_final.py` reads exactly that column — had it read the unedited file it would have kept C=1.0. REPORT §5.2 discloses only the kept-row CV update, not this rewrite, and its account is false for the top-level CSV (kept row still local values). A reviewer who finds the paper's own results file contradicting its own notebook on the identity of the final model will distrust every other number in the paper, however fairly earned. *Required: M9 — establish the true provenance, name one final model, correct §5.2/§5.4.*

**R1-M4 — The "SVM wins" claim is not statistically supported (Phase 5+6 §5.2; Phase 8 P78-M3).**
SVM vs XGBoost: McNemar p=0.14 (34 vs 22 discordant), CV gap 0.28 points (0.8581 vs 0.8553). After Bonferroni correction for the 5 comparisons (α=0.01) only RandomForest and LogisticRegression differ significantly from the SVM. "The SVM RBF C=10 wins on test accuracy (0.8555) and macro-F1 (0.8262)" (§7.1) and "the best honest model" (§5.4, README) overstate a point-estimate ranking. The supportable wording is "highest point estimate among the six models". This is a small fix with a large credibility payoff. *Required: M6.*

**R1-M5 — No deep-learning comparator, and no ablation, in the project (Phase 4 open items 3–4; Phase 5+6 §6, P56-6/P56-13; Phase 4 verdicts B/D).**
The paper's own §10 lists a fine-tuned CNN comparator (EfficientNet-B0 / ConvNeXt V2 Tiny — the dataset page's planned benchmarks) as future work, and the literature the paper cites is dominated by deep nets scoring 90–99% on other collections. Without any deep model run on the grouped split, the classical-vs-deep gap on identical footing is unknown, and the "0.971 is plausibly leakage-inflated" inference stays unmeasured (the uncleaned-random-split re-run, REPORT §10 item 3, was also never done). Likewise no ablation or feature-importance analysis exists in either notebook; the audit-computed ablation (colour-only 0.7580, texture-only 0.6904, full 0.8555; edge +2.1 points) is audit evidence, not project output. A technical reviewer expects at least one of these two before recommending acceptance; both would be better. *Required for a strong paper: S4 + S5. Minimum for acceptance: S5 (ablation folded into the final notebook) plus an honest statement that no deep comparator was run.*

**R1-M6 — The corrected split has a comparison table of one model (Phase 5+6 §1.2, open item 3).**
Only the SVM C=10 was run on the corrected split. There is no corrected-split XGBoost, MLP, RF or LR row, so the paper cannot say whether the SVM is even the highest point estimate on the split it now calls leakage-free, nor whether the macro-F1 drop (0.8262 → 0.7801) is SVM-specific or general. This is a cheap experiment (training takes seconds on cached features) and its absence looks like the authors stopped when the headline got worse. *Required: S3.*

## R1.2 Minor concerns

- **R1-m1 — Pre-CV scaler fit (C-05; P56-9).** The scaler is fitted on the full training set before CV, so fold statistics include the held-out fold. The audit quantified the effect as negligible (+0.0001 original / +0.0003 corrected), so this is a disclosure item, not a re-run item — but the report's "fitted on the training set only" (§5.4/§5.5/§8) needs the caveat, and the fix (a `Pipeline` inside CV) belongs in the final notebook (Phase 9+10 §12 step 2).
- **R1-m2 — CV "±" is a population std (P56-8; P78-m1).** Reported ±0.0055 local / ±0.0053 published; sample std is 0.0067 / 0.0065. REPORT §8 does disclose the population-std definition, so this is transparent — still, state both or switch to sample std.
- **R1-m3 — Figures are 100 dpi with no `dpi=`, no figure numbers/captions, no `n` on any figure, export step undocumented, top-level (local-run) figure set unlabelled (Phase 7 cross-figure findings; P78-m4/m5).** Screen-legible but not print-ready; a journal will ask for 300 dpi. Cheap to fix, and the corrected RGB figure should be re-exported at the same time (S9).
- **R1-m4 — LBP/edge EDA uses the first 400 sorted files per class (C-06).** Sorted order correlates with source/series, so the subsample may not represent the class; the `n_sampled` column does disclose the 400. Either stratify the sample or state the limitation (S10/N7 area).
- **R1-m5 — Cache guards are inconsistent (C-07).** Stale caches are silently trusted; this is exactly what would have masked Fix C-02 on a re-run. Strengthen guards or delete stale caches before any re-run (Phase 12 item).
- **R1-m6 — Per-class reports exist only for the kept model (P56-10).** The other five models have no per-class table and no weighted-F1 in the work notebook; the comparison is accuracy/macro-F1 only. Add per-class tables or state their absence.
- **R1-m7 — Demo is a 3-sample anecdote (P56-12).** Correctly not headlined; keep it that way and do not let the corrected 3/3 demo be quoted as evidence.
- **R1-m8 — References 4–10 under-specified (P78-m3).** No authors, years (some), venues, DOIs or URLs; ref 4 ("ACNE04 — prior CNN work exists") is the vaguest, and Phase 4's ACNE04 source is handcrafted-feature models, not CNN work. Fix in revision (S10).
- **R1-m9 — One-image RandomForest refit discrepancy (P910-10).** This phase's refit scored 0.8049 vs Phase 5+6's 0.8030 (428 vs 429/533), likely parallel-execution RNG ordering. Immaterial; recorded for traceability only.

## R1.3 Missing experiments (technical)

1. Multi-model comparison on the corrected split (S3) — all six models, same protocol.
2. Deep-learning comparator on the grouped split (EfficientNet-B0 and/or ConvNeXt V2 Tiny) plus the SVM re-run on the uncleaned random split, to measure how much of the 0.971 the leak explains (S4; Phase 4 open items 3–4; REPORT §10 item 3).
3. Ablation / permutation importance in the final notebook, not only as audit evidence (S5).
4. Calibration folded into the notebook (`CalibratedClassifierCV`, not `SVC(probability=True)` — deprecated in scikit-learn 1.9; Phase 9+10 §12 step 3) so the audit-computed ECE 0.0297/0.0351 can be reported as project output (S6).
5. Repeated-seed GroupShuffleSplit (2–3 seeds) to measure split-draw variance (P56-7; Phase 9+10 §12 step 4).

## R1.4 Weak arguments (technical)

- **"CV–test agreement proves no leakage" (§5.5, §7.5, §8; P78-C1/M6).** CV and test agree (0.8582 vs 0.8555) while 18% of the test set is leaked — because the CV folds are contaminated by the same missed pairs (5,175 train–val pairs). Agreement between two contaminated estimates proves nothing. Withdraw entirely.
- **"The refit trades real accuracy for a cosmetic gap" (§7.5; O-18).** The 0.05 gap flag was the authors' own stated overfitting signal; calling it "cosmetic" after the fact dismisses their own criterion. Either keep the flag and the refit discussion, or remove the flag — not both.
- **"Highest CV of the six" as a selection argument (§7.1).** True as a number, but the CV gap to XGBoost is 0.28 points on 3 folds with overlapping intervals; it does not establish superiority.
- **The 45m38s / 403.7s runtime framing.** Verified (Phase 8 §4), but runtime is not a technical contribution; do not let it substitute for the missing comparator.

## R1.5 Potential rejection reasons (technical)

1. Wrong numbers in a headline table and figure (C-02) — a desk-reject risk at any venue that checks figures against data.
2. A results file that contradicts the notebook on the final model (P56-2) — a reproducibility rejection.
3. No deep comparator in a 2026 image-classification paper — a scope/novelty rejection at imaging venues, mitigated only by an explicit benchmarking framing and the leakage-measurement contribution.
4. "Best model" claimed without significance testing — a methods rejection if uncorrected.

## R1.6 Required corrections (technical) — summary

M1, M2, M3, M6, M9 (exact wording in §4); S3, S5, S9, S10. The corrected notebook (`61-corrected.ipynb`, 0 errors, 32 cells) already exists and must become the basis of the revised manuscript's numbers; the original notebook's bit-exact reproduction is a strength to keep and to state.

---

# REVIEWER 2 — Statistical & Methodological Reviewer (design, leakage, validation strategy, statistical tests, generalisation, interpretation)

## R2 Verdict: REJECT (with invitation to resubmit after a validation redesign)

This is the hardest review of the three, and I do not give it lightly: the audit record shows the authors did much of the hard work honestly (exact counts, disclosed defects, CV discipline), and the corrected split is a genuine asset. But a manuscript whose headline number is measured on a split now known to leak, whose model was selected on the test set, and whose "corrected" headline is a composition artefact cannot be accepted in any form that keeps those numbers as headlines. The flaws are not cosmetic and cannot be fixed by rewording alone: they require a new validation design (Phase 9+10 §12 — nested group-aware CV with a locked holdout, after tightening the similarity definition). I recommend reject with encouragement to resubmit the redesigned study as a new manuscript. If the editor prefers major revision, the conditions in §4 (M1, M7, M8, M12) plus S1 and S2 are non-negotiable — without them my verdict stands.

## R2.1 Major concerns

**R2-M1 — The original split leaks, and the leakage is measured, not hypothetical (C-01; Phase 5+6 §2; Phase 9+10 §8).**
11,737 true near-duplicate pairs span the original splits (train–test 6,146; train–val 5,175; val–test 416). 96/533 test images (18.0%) have a true near-duplicate in train; their accuracy is 0.9583 vs 0.8330 unleaked; 31/31 identical-hash test images are correct. The leak-free-subset score is 0.8330 / macro-F1 0.7981 — the headline 0.8555 / 0.8262 is inflated by ~2.3 accuracy points (~2.8 macro-F1). The coherent worst-case floor is 0.6829 / 0.6710. Every "cannot leak" / "not leakage" / "leakage-free" sentence (9 of the 23 overreaching sentences: O-1, O-2, O-6, O-9, O-10, O-12, O-18, O-19, O-21, plus the README heading) must be withdrawn, and the overfit verdict in §7.5/§8 — which rests on CV–test agreement — must be re-derived, because CV is itself leakage-affected. *Required: M1.*

**R2-M2 — Test set used for selection; no untouched holdout exists (P56-1; Phase 5+6 §5.5, check 1 FAIL; Phase 9+10 §11).**
Work notebook cell 30 selects by test accuracy (`comp.sort_values("test_acc")`); cell 33 triggers the C=1 refit from the train–test gap; the quality gate is evaluated on test. REPORT §5.4 discloses selection by test accuracy in one sentence, but §5.2 — the section that claims to list the defects — never mentions it, and README omits it entirely (P78-M4). The audit's bootstrap winner's-curse estimate (2,000 resamples) puts the expected bias small (mean +0.14 acc pts, +0.34 macro-F1) but the 95th percentile at +2.63 acc pts (+3.37 macro-F1) — a small expected bias with a non-trivial possible bias, unquantifiable in the one world that actually happened. The mitigating fact (CV ranking picks the same winner) limits the damage to *how good the model looks*, not *which model was kept*, but it does not cure the design: the reported test numbers are selection-influenced and cannot be presented as unbiased estimates. *Required: M7 (disclosure + reframing now) and S1 (nested CV + locked holdout, 3 seeds) before any resubmission.*

**R2-M3 — The corrected split is leak-free but lopsided, and its headline accuracy is a composition artefact (P56-5; Phase 5+6 §4; Phase 9+10 §4).**
Corrected test is 65.6% Normal Skin (697/1,063); composition-adjusted accuracy at the original mix is 0.8517 — essentially the original 0.8555 — and the majority baseline jumps from 0.2702 to 0.6557. Test sits 4.57 points above CV and outside the fold range [0.8452, 0.8581], the signature of a test set easier than the training distribution. Macro-F1 fell 4.61 points (0.8262 → 0.7801) while accuracy "rose" — a metric that improves when the model gets worse on every hard class is disqualified as the lead metric. Accuracy 0.8984 must never lead and must never be compared with 0.8555 as an improvement. The honest sentence is the one Phase 5+6 §4 gives: macro-F1 0.7801 leads; 0.8984 is reported only with its composition and the 0.8517 adjusted figure in the same sentence. *Required: M8.*

**R2-M4 — The similarity definition itself is too coarse to support a "leakage-free" claim (C-03; Phase 3; Phase 9+10 §8.3, P910-5).**
Even with exact enumeration, Hamming ≤ 4 + transitive closure produces a 2,451-image component spanning all 6 classes and all 3 splits in the true graph; in the corrected run the largest group is still 847 Acne images (all forced into train) and a 578-image Normal Skin group landed wholly in test — which is *why* the corrected test is 65.6% Normal Skin. The corrected split is leak-free only under the stated Hamming ≤ 4 rule. The residual H5–8 probe is reassuring (882/1,063 corrected test images have an H ≤ 8 partner in train, yet the H ≤ 8-free subset scores 0.8508 / 0.8123, n=181 — no inflation signal), but it does not repair the definition. Any new split must tighten the definition first (sibling's pHash + ResNet-50 embedding gate, or Hamming ≤ 2 with a group-size cap) — Phase 9+10 §12 precondition. *Required: S2 before S1.*

**R2-M5 — Same-person leakage is unbounded and unmeasurable (Phase 9+10 §8.3; Phase 4 verdict I: Weak; P910-5).**
No patient or lesion IDs exist, so no enumeration at any Hamming distance can rule out the same person appearing in train and test. If a substantial share of test images depicted training patients, the corrected 0.7801 would itself be inflated by an unknown amount. The final paper must state this as an unmeasurable residual risk, not as a zero — and must never again write "leakage-free" without the qualifier "under the stated Hamming ≤ 4 image-similarity definition; patient independence unverifiable". *Required: M1 wording + X1 (CANNOT-FIX, disclose).*

**R2-M6 — No confidence intervals, no repeated seeds, in the project as submitted (P56-7; Phase 4 open item 5; Phase 9+10 §9, P910-7).**
The audit adds what the project lacks: original accuracy Wilson [0.823, 0.883], macro-F1 bootstrap [0.785, 0.863]; corrected accuracy Wilson [0.879, 0.915], macro-F1 bootstrap [0.735, 0.818]. The original and corrected macro-F1 CIs overlap substantially, so the 4.61-point macro-F1 drop is not statistically decisive on its own (the composition analysis is the stronger argument). Per-class F1 CIs are wide where it matters: Fungal original [0.567, 0.841] (0.27 wide), Hyperpigmentation corrected [0.500, 0.721]; no ranking between Fungal (0.7213) and Hyperpigmentation (0.7188) is supportable. A single seed (42) governs split, CV and every model; split-draw variance is unquantified. *Required: S7 (CIs in every table) + S1 step 4 (3 seeds).*

**R2-M7 — "SVM wins" is not significant, and the selection margin itself is selection-inflated (Phase 5+6 §5.2; Phase 9+10 §11.2).**
McNemar SVM vs XGBoost p=0.14; CV gap 0.28 points. The SVM–XGBoost test gap (2.25 pts) vs CV gap (0.28 pts) implies the test-selection step added ~1.97 points to the *margin* if the CV gap is the unbiased margin. "Best model" is a point-estimate ranking. *Required: M6.*

**R2-M8 — Calibration is absent from the project (Phase 9+10 §10, P910-6).**
SVC probability=False; no probabilities stored; no Brier, log-loss, ECE or reliability diagram anywhere. The audit-computed Platt numbers (ECE 0.0297 original / 0.0351 corrected; Brier 0.2079 / 0.1533; log-loss 0.4159 / 0.3106) are good calibration — but they are audit output, and the corrected-split Brier/log-loss look better largely because the test set is 65.6% Normal Skin. A paper that reports a classifier without any statement about whether its confidence means what it says is incomplete by current standards (TRIPOD+AI/CLAIM performance-measures item: Partial). *Required: S6.*

## R2.2 Minor concerns

- **R2-m1 — Pre-CV scaler fit (C-05; P56-9).** Quantified negligible (+0.0001/+0.0003); disclose, fix with a `Pipeline` in the redesign.
- **R2-m2 — Corrected val is too small/lopsided for selection (P56-11).** n=442; Acne 34, Fungal 31; Vitiligo 34.6%; val macro-F1 0.8273 vs test 0.7801 — val/test disagree in the opposite direction from the original split. No selection decision should rest on the corrected val alone.
- **R2-m3 — Quality gate should be restated in macro-F1 terms (P910-8).** A 90% accuracy gate is trivially passable on a 65.6%-majority test set by a model mediocre on every minority class. The gate is BELOW 90% on both splits by the honest metric either way.
- **R2-m4 — The leak-free-subset score is slightly pessimistic (Phase 9+10 §8.2).** Flagged images are the easiest images, so removing them makes the remaining set harder than a fresh random test set would be. State this when reporting 0.8330 / 0.7981; it strengthens, not weakens, the honesty of the figure.
- **R2-m5 — The H ≤ 8-free subset (0.8508 / 0.8123, n=181) is a sensitivity check, not a new headline.** Small and composition-shifted (Vitiligo 38.7%, Normal Skin only 39/181). Report it as such.

## R2.3 Missing experiments (methodological)

1. Nested group-aware CV with a locked holdout, 3 outer seeds, selection by inner-CV macro-F1, scaler inside a `Pipeline`, quality gate on the holdout only (Phase 9+10 §12 — the full design; S1).
2. Tightened similarity definition before any new split (S2).
3. Multi-model comparison on the corrected split (S3) — needed to know whether any corrected-split ranking exists at all.
4. Repeated-seed GroupShuffleSplit to measure split-draw variance (part of S1).
5. Per-class calibration breakdown, especially Fungal/Hyperpigmentation (OI-10; N3).
6. Source-confound probe: do errors track image resolution or source collection (Acne median 3,112×3,456 vs Normal Skin uniformly 640×640)? Needs per-image source attribution the download lacks (OI-9; N2).

## R2.4 Weak arguments (methodological)

- **CV–test agreement as anti-leakage evidence (§8; P78-M6).** Invalid: both estimates are contaminated (5,175 train–val pairs). Withdraw.
- **"The real ceiling here is not the model, it is the data" (§8; O-20).** A causal attribution asserted without the experiments that could separate the two — no label-verification review, no deep comparator, no ablation in the project. The three cited facts are true; the causal claim is not established. Withdraw or soften to "the data impose a ceiling that this study cannot separate from the model's ceiling" (M12).
- **"That is the most likely explanation for the 0.971" (§5.6; O-13; P78-m8).** An unmeasured counterfactual stated as near-fact. Phase 4 allows "plausibly leakage-inflated" as inference; "most likely" requires the re-run that was never done (M12).
- **"On a leakage-free grouped split, 0.8555 … is the honest ceiling of this approach" (§8; O-19).** False premise ("leakage-free") plus an unsupported superlative ("honest ceiling": single seed, no deep comparator, no ablation in the project, no CIs). Withdraw (M12).
- **"Ceiling-limited, with mild train memorisation, not leakage" (§5.5, §7.5, §8).** The verdict's second clause is wrong and its first clause rests on the same CV–test agreement. Re-derive on the corrected split after S1/S2.

## R2.5 Potential rejection reasons (methodological)

1. Headline measured on a leaking split, with the leak quantified by the authors' own audit — the single most likely cause of rejection at any venue.
2. Test-set selection with no untouched holdout — a design rejection, not a wording rejection.
3. Corrected headline presented as an improvement (0.8984 vs 0.8555) when it is a composition artefact — a reviewer who recomputes the composition-adjusted 0.8517 will reject on trust.
4. No CIs, no repeated seeds, no calibration — a standards rejection under TRIPOD+AI/CLAIM (reproducibility half Partial; clinical-validity half near-empty — see R3).
5. Same-person leakage unaddressed — a reviewer in dermatology ML will ask this first.

## R2.6 Required corrections (methodological) — summary

M1, M6, M7, M8, M12 (exact wording in §4); S1, S2, S6, S7 mandatory before resubmission. Text fixes alone do not satisfy this reviewer: the §12 redesign must be executed, not merely promised.

---

# REVIEWER 3 — Domain Expert & Journal Editor (contribution, novelty, literature, domain relevance, significance, limitations, writing, journal suitability)

## R3 Verdict: REJECT AS A CLINICAL/DIAGNOSTIC PAPER; MAJOR REVISION AS A BENCHMARKING-METHODS PAPER

In its current framing this manuscript fails as a clinical contribution and over-claims as a methodological one. It is not publishable as submitted. But there is a real paper inside it — the first leakage-measured classical benchmark on a heavily duplicated facial-photo collection, with an exact duplicate audit at true scale (107,885 pairs) — and if the authors reframe it explicitly as a dataset-benchmarking and validation-methodology paper, cut every clinical-adjacent sentence, and complete the MUST-FIX corrections, I would send the revision back out for review. My verdict is therefore conditional: reject the manuscript in its present framing; major revision of the reframed manuscript. The editor's consolidated decision (§4.5) follows this conditional verdict.

## R3.1 Major concerns

**R3-M1 — The contribution as written is false in its two headline clauses (Phase 4 §3; Phase 8 P78-M1; Phase 9+10 P910-2).**
"First duplicate audit" and "first duplicate-group-aware split" (REPORT §2, §4 items 1–2; O-3, O-8, O-9) are contradicted by the curator's sibling dataset ("Facial Dermatology Image Dataset", same 9,791 images), which published similarity-grouped train/val/test splits first (SHA-256 + 64-bit pHash Hamming ≤ 5, 4 orientations + ResNet-50 embedding cosine ≥ 0.90, Union-Find, 7,428 groups, 6 quarantined, leakage audit). "No duplicate or label audit exists" (§3 gap 1; O-4) and "No leakage-free evaluation exists" (§3 gap 2; O-5) are likewise false as stated. What survives is narrower and still real: the first *model benchmark* evaluated on a duplicate-group-aware split derived independently from the raw collection, and the first published duplicate audit *with exact per-class counts and a full removal record* on the raw collection. "First full multi-model comparison" and "first handcrafted-feature result" stand as written (Phase 4 §3). The paper must also reconcile the 1,436-vs-6 removal discrepancy (delete-vs-confine philosophy + wider hash net + no embedding gate; Phase 2 §7) instead of presenting 1,436 as a count of true duplicates. *Required: M4.*

**R3-M2 — No clinical validity, and the manuscript borrows clinical language it has not earned (Phase 9+10 §§2.2, 5.2; Phase 4 verdict J: None clinical).**
There is no reference standard anywhere: no biopsy, no dermatologist adjudication, no dermoscopy, no lesion segmentation, no follow-up. Labels are uploader folder labels the dataset page itself calls unverified; "Skin Cancer / Lesions" is not a diagnosis ("Not every skin lesion is malignant"); "Normal Skin" comes from a skin-*type* dataset, so absence of disease is not established. No patient IDs, no external validation, no skin-tone/age/sex subgroup analysis (impossible from the data), no decision thresholds, no intended-use workflow. Against that background, "the clinically confusable one — is handled well" (§7.3; O-17) and the §3 gap-5 framing ("clinically confusable pair") borrow clinical credibility for a folder-label sorting result — and the pair's 9 cross-errors are not even the largest confusion in the matrix (Normal Skin → Vitiligo, 13). The abstract's "research and education only, not for clinical diagnosis" disclaimer is correct and must be repeated wherever numbers appear, not confined to the abstract. *Required: M12 (clinical-framing sentences) + the honest scope sentence (Phase 9+10 §6) in the abstract.*

**R3-M3 — The domain finding that matters most was never discussed in the manuscript (Phase 9+10 §3).**
Errors concentrate where a clinician would care most: disease→"Normal Skin" 9/389 (2.3%) original and 11/366 (3.0%) corrected, now including 1 Skin Cancer image called Normal (vs 0/91 originally); Fungal Infection → Skin Cancer 9/40 (22.5% of Fungal test images) on the corrected split — a fungal infection sorted into the malignancy bucket, 3/29 originally. The manuscript's confusion analysis (§7.3) is figure-only with no off-diagonal count table (P78-m10) and no error-direction analysis. A domain reviewer will ask first about false reassurance (disease called Normal) and about the Fungal→Cancer direction; the manuscript answers neither. The leak-free-subset confusion pattern is unchanged by decontamination (§3.3) — a genuine robustness finding the paper should claim instead. *Required: S8.*

**R3-M4 — Novelty is dataset-specific and methodological, not algorithmic, architectural or clinical — and the manuscript must say so (Phase 4 §4).**
Novelty: Strong E (dataset-specific) + H (validation methodology); Moderate C + F; Weak A, D, G, I, J-practical; None B + J-clinical. The SVM is a standard off-the-shelf classifier; the 27 features are a standard handcrafted set (same family as Phase 4 sources 13, 14, 20); no new algorithm, loss, architecture or feature is proposed. The defensible novelty is a leakage-free classical baseline and audit for one heavily duplicated collection. The manuscript's §4 "Innovation" list must be rewritten to that scope, and the comparison table (Phase 4 §1, 20 sources) must be carried into the paper: the five headline figures it cites (HAM10000 98.77–98.89%, fusion 99.14%, VGG19 97.29%, ResNet-50 91.36%, InceptionV3 90.12%, FYP 100%/99.33%) were all measured on different datasets under random splits with no duplicate audit, and cannot be used as targets. *Required: M4 + S10 (references).*

**R3-M5 — The mikedelong comparison is cited as verified fact; it is verified at listing level only (Phase 4 §2.1; Phase 8 P78-M2; O-7).**
The dataset Code tab lists exactly one notebook, "f1 = 0.971 with logistic regression". Its contents as described in REPORT §3/§11 — ResNeXt50 2,048-dim embeddings, random stratified split (test_size 0.2), 0.971 weighted F1, zero mentions of duplicate/hash/md5/group handling — could not be re-verified (notebook not search-indexed; no live browser). The author name "mikedelong" likewise comes from REPORT.md, not from a retrieved page. The final paper must cite it as a Kaggle notebook (title + platform + access date), flag the protocol details as pending a live-browser verification read, and keep "plausibly leakage-inflated" as inference, not proof (Phase 4 banned-claim #11). *Required: M10.*

**R3-M6 — Licence "CC0" stated as fact, twice (Phase 2 §6, P2-1; Phase 8 P78-M5; O-14, O-22).**
No licence on disk, in the zip, or in the fetched Kaggle page text (no licence field at all); the page says original creators retain their applicable rights and redistribution rights must be checked before any public release. Upstream sources (ISIC, SCIN, ACNE04, Figshare/Mendeley, Roboflow) carry differing licences, not all CC0. A journal's legal check will flag this immediately. Correct statement: licence unestablished; research/educational use only; redistribution requires per-source checks — or confirm from Kaggle metadata (N5). *Required: M5.*

**R3-M7 — TRIPOD+AI / CLAIM: reproducibility half mostly met, clinical-validity half near-empty (Phase 9+10 §5).**
As a reproducible benchmarking report the work is above the field's median (exact counts, disclosed defects, grouped split, CV discipline). As a clinical prediction model it scores near zero on the validity half — which is fine, because it is not one, provided the final paper says so in the same breath as its numbers. The standards failure in the current REPORT.md is not the absence of clinical validation; it is that §§7.5/8 borrow clinical-adjacent language ("honest ceiling", "clinically confusable … handled well", "not leakage") while the validity half is empty. The paper must also add what the checklists require for a benchmarking paper: CIs (absent from the project; audit adds them), calibration (absent; audit-computed ECE 0.0297/0.0351), and an explicit limitations section that includes test-selection, same-person leakage, and the licence. *Required: M7, M8, S6, S7.*

## R3.2 Minor concerns

- **R3-m1 — Per-class claims about Fungal Infection and Hyperpigmentation exceed what the data support (Phase 4 banned-claim #8; Phase 9+10 §9).** Fungal n=29 original / n=40 corrected (one image = 3.4 / 2.5 points of recall); F1 CIs span 0.27–0.30 points. No sentence explaining *why* these classes fail, beyond colour/texture overlap, is supportable. Keep to "weakest, small-n".
- **R3-m2 — "Most likely explanation" for the 0.971 (P78-m8; O-13).** Downgrade to "plausibly leakage-inflated" (M12). The literature range (9–21 macro-F1 points, Phase 4 sources 4 and 6) supports plausibility; the measurement that would justify "most likely" was never done.
- **R3-m3 — §5.1 pipeline lists the regularised refit inline (P78-m6).** The refit exists only in the work notebook; the final notebook trains only the kept model. Clarify.
- **R3-m4 — §3 gap 2 ambiguous given the sibling splits (P78-m7).** Defensible only under the narrow reading "no *model evaluation* on a leakage-free split". State the narrow reading.
- **R3-m5 — §7.3 declines to tabulate confusion counts (P78-m10).** The figure is the only record of the off-diagonal counts. Tabulate (S8).
- **R3-m6 — README "How to run" states published CV as the expected headline (P78-m9).** A fresh re-run yields local values (CV 0.8581 ± 0.0055, third fold 0.8514). State both at the expectation itself.
- **R3-m7 — References 4–10 under-specified (P78-m3).** A journal will return the manuscript for this alone. Full citations required (S10).
- **R3-m8 — The sibling dataset is mentioned (§3) but its grouping is never compared with Project 61's (Phase 2 open item 5).** A direct overlap comparison is a concrete Phase 12 task (N6).

## R3.3 Missing experiments / analyses (domain)

1. Deep-learning comparator on the grouped split (S4) — without it, the paper cannot say whether handcrafted features are competitive or merely the only thing tried.
2. Sampled manual review of the cross-class near-duplicate pairs (1,422 stored / 5,926 true) — the label-noise ceiling and the highest-value next step by the report's own §8 (N1).
3. Visual inspection of a sample of removed files and giant-group members — how many of the 1,436 (true-rule 2,028) are true copies vs distinct images caught by chaining (Phase 2 open item 2; N7).
4. Per-class calibration breakdown (OI-10; N3) and the source-confound probe (OI-9; N2).
5. Live-browser verification of the mikedelong notebook (N4) and licence confirmation from Kaggle metadata (N5).

## R3.4 Weak arguments (domain)

- **"First model on this dataset" (implied; Phase 4 banned-claim #1).** False; the mikedelong notebook exists. The manuscript does disclaim this in §4's final paragraph ("not the first model") — keep that disclaimer and make it consistent with §2.
- **"Duplicate-free dataset" / "leakage-free" as absolutes (Phase 4 banned-claim #7).** Only *detected* duplicates were removed; patient independence cannot be verified. Say "duplicate-group-aware split" and "no detected cross-split duplicate overlap", not "leakage-free" without qualification.
- **"The Vitiligo vs Hyperpigmentation pair … is handled well" (§7.3; O-17).** Clinical framing plus an overstatement: Hyperpigmentation recall is the worst in the table (0.7302) and its errors scatter to every other class.
- **"On a leakage-free grouped split, 0.8555 … is the honest ceiling" (§8; O-19) and "the real ceiling … is the data" (§8; O-20).** See R2.4. Both withdraw (M12).
- **The 90–99% literature figures as implicit targets (§3).** Every one was measured under a random split with no duplicate audit on a different dataset. The paper should present them as the comparability problem, not the bar (Phase 4 §1 caveat).

## R3.5 Potential rejection reasons (domain/editorial)

1. Clinical journals: no reference standard, no external validation, no patient-level design — desk reject. Do not submit to a clinical dermatology journal (see §5.4).
2. Methods/imaging journals: "first" claims contradicted by the sibling dataset — a reviewer who knows the Kaggle collection will reject on trust.
3. Any journal: licence stated as CC0 without verification — a legal/production rejection.
4. Any journal: 23 overreaching sentences, 4 of them in the abstract — an editor who reads the abstract against the audit will lose confidence before reaching the methods.
5. Significance: a classical SVM below 90% with no deep comparator and no clinical validity is a hard sell at generalist high-impact venues — the paper's home is a methods/imaging venue that values benchmarking and audit, not a venue that values accuracy records (see §5).

## R3.6 Required corrections (domain/editorial) — summary

M4, M5, M10, M12 (exact wording in §4); S4, S8, S10. Reframe the title and abstract around benchmarking/audit (proposed title in §4.5): the current title is acceptable only if the abstract carries the honest scope sentence.

## R3.7 Journal suitability (editor's view)

- **Suitable (after revision):** imaging/methods venues that publish ML benchmarking and validation methodology on medical images — Journal of Imaging, Applied Sciences (see §5). Both have published skin-lesion classification work and, in Applied Sciences' case, the 2026 ISIC leakage paper itself.
- **Not suitable:** clinical dermatology journals (no clinical validity); generalist high-impact journals (no algorithmic novelty, no deep comparator, no external validation); data journals as a primary venue (the paper is a benchmark + audit, not a data descriptor — Scientific Data would want the dataset, not the model).
- **Fit risk to state plainly:** even after revision, the paper's contribution is methodological and dataset-specific. A reviewer at any venue may judge that below the bar. The venue recommendation in §5 is the best fit found, not a promise.

---

# 4. CONSOLIDATED REVISION PLAN

## 4.1 Cross-reviewer agreement

| Point | R1 (Technical) | R2 (Statistical) | R3 (Domain/Editor) | Consolidated |
|---|---|---|---|---|
| Leakage sentences must be withdrawn | Major | Major (core) | Major | **MUST-FIX M1** |
| Duplicate counts wrong (13,867 → 107,885) | Major | Major | Major | **MUST-FIX M2** |
| RGB table/figure wrong | Major | — | — | **MUST-FIX M3** |
| "First" claims need narrowing | — | — | Major (core) | **MUST-FIX M4** |
| CC0 unverified | — | — | Major | **MUST-FIX M5** |
| "SVM wins" not significant (p=0.14) | Major | Major | Minor | **MUST-FIX M6** |
| Test-selection undisclosed as limitation | — | Major (core) | Major | **MUST-FIX M7** |
| Corrected 0.8984 is a composition artefact | — | Major (core) | — | **MUST-FIX M8** |
| P56-2 provenance break | Major | — | — | **MUST-FIX M9** |
| mikedelong protocol listing-level only | — | — | Major | **MUST-FIX M10** |
| CV–test agreement as anti-leakage evidence | Minor | Major | — | **MUST-FIX M11** |
| Ceiling / "most likely" causal claims | Minor | Major | Major | **MUST-FIX M12** |
| Nested CV + locked holdout redesign | — | Required before resubmission | — | **SHOULD-FIX S1** (R2 condition) |
| Tighten similarity definition first | — | Required before S1 | — | **SHOULD-FIX S2** (R2 condition) |
| Deep-learning comparator | Strong paper needs it | — | Needs it | **SHOULD-FIX S4** |
| No reviewer recommends acceptance as submitted | Agree | Agree | Agree | **Unanimous: not acceptable as submitted** |

**Consolidated editorial decision: MAJOR REVISION / REVISE AND RESUBMIT — the manuscript is not acceptable as submitted.** R2's verdict is Reject; R1 and R3 are Major Revision (R3 conditional on reframing). The consolidated decision adopts Major Revision only on the condition that all 12 MUST-FIX items are completed and the S1+S2 redesign is executed (not merely promised); if the authors submit a text-only revision without the redesign, R2's Reject stands and the editor should reject. The simulation does not guarantee acceptance after revision.

## 4.2 Plan counts

| Category | Count | Meaning |
|---|---|---|
| **MUST-FIX** | **12** | Blocking: false statements, wrong numbers, or missing validity disclosures. No submission before these are done. |
| **SHOULD-FIX** | **10** | Required for credibility at the target venue; S1+S2 are R2's conditions for withdrawing Reject. |
| **NICE-TO-HAVE** | **7** | Strengthen the paper; can be listed as limitations/future work if not done. |
| **CANNOT-FIX** | **6** | Unfixable from this data; must be disclosed as limitations, never claimed away. |
| **Total items** | **35** | |

## 4.3 MUST-FIX (12) — exact proposed disclosure/correction wording

Each item gives the current wording (verbatim where quoted in the audit), the proposed replacement, and the audit trace. Replace in REPORT.md and README.md everywhere the wording appears; the abstract is the priority (it contains 4 overreaching sentences: O-1, O-2, O-3, O-15).

**M1 — Withdraw all 9 leakage sentences + README heading (P78-C1; P910-1; O-1, O-2, O-6, O-9, O-10, O-12, O-18, O-19, O-21).**
- Current (REPORT §2): "so near-identical images cannot leak across splits." / "but CV (0.8582) and test (0.8555) agree, so the gap is train memorisation, not leakage."
- Proposed replacement (§2): "The split was designed to be duplicate-group-aware, but exact re-enumeration shows the original split leaks: 11,737 true near-duplicate pairs span the splits, and 96 of 533 test images (18.0%) have a near-duplicate in training. On the 437 test images with no near-duplicate in training the SVM scores accuracy 0.8330 and macro-F1 0.7981, so the headline 0.8555 / 0.8262 is inflated by about 2.3 accuracy points (about 2.8 macro-F1 points). The corrected split (see §6.2) has 0 true pairs spanning splits under the same Hamming ≤ 4 definition. CV–test agreement does not certify absence of leakage, because the CV folds contain leaked near-duplicates too."
- Also: delete README heading "Leakage-free by design" and its "so near-identical images cannot leak across train, validation and test" sentence; replace with heading "Duplicate-group-aware split — with a measured leak" and the §2 replacement above. In §§4, 5.2, 5.5, 7.5, 8, replace every "not leakage" / "cannot leak" / "leakage-free" with the qualified form: "leakage-free under the Hamming ≤ 4 image-similarity definition on the corrected split only; patient independence unverifiable (no patient IDs)".

**M2 — Replace all duplicate-audit counts with the true-rule counts (P78-C3; C-01; Phase 3 §6).**
- Current (§2/§3/§5.6/§6.1/README): "1,436 exact or near-duplicate files, including 1,422 cross-class near-duplicate pairs and 13,867 near-duplicate pairs in total"; "After removing the 1,436 duplicates, the clean set is 8,355 images"; per-Hamming 0: 1,151; 1: 1,428; 2: 2,478; 3: 3,708; 4: 5,102; removal reasons 866 / 560 / 437.
- Proposed replacement: "Exact enumeration finds 107,885 near-duplicate pairs (Hamming 0–4): within-class 101,959, cross-class 5,926; by Hamming distance 0: 8,272; 1: 12,443; 2: 20,098; 3: 28,089; 4: 38,983. The earlier reported count of 13,867 pairs was incomplete: the enumeration skipped hash buckets with more than 200 members and missed 94,018 pairs (87%). Under the corrected enumeration the removal rule deletes 2,028 files (identical average-hash 1,132; cross-class near-duplicate 1,014; exact MD5 437) and the clean set is 7,763 images in 5,449 groups, split 6,258 / 442 / 1,063. The original split's stored counts (1,436 removed; 8,355 kept; 6,450 groups) are retained in the text only as the values the incomplete enumeration produced, labelled as such."
- Note: the MD5 counts (437 groups / 437 extra files, 0 cross-class) are correct and stay unchanged.

**M3 — Replace the §6.3 RGB table, its narrative, and `fig_rgb_means.png` (P78-C2; C-02; Phase 3 §4).**
- Current table (§6.3): Acne 64.0/64.8/65.8; Fungal 101.6/103.0/104.3; Hyperpigmentation 89.9/89.4/93.1; Normal Skin 62.5/72.8/80.7; Skin Cancer 118.9/124.0/129.8; Vitiligo 81.8/94.2/104.4. Narrative: "Normal Skin is the darkest in red (R 62.5); Acne is the darkest in green and blue (G 64.8, B 65.8). The R channel separates the classes most (range 62.5–118.9)."
- Proposed replacement table (R/G/B means, corrected run): Acne 117.4/92.7/75.6; Fungal Infection 146.5/109.9/97.9; Hyperpigmentation 152.7/115.0/96.5; Normal Skin 119.1/102.5/94.2; Skin Cancer / Lesions 184.9/148.3/135.0; Vitiligo 148.8/117.7/101.4. Proposed narrative: "Skin Cancer / Lesions is the brightest class in every channel (R 184.9, G 148.3, B 135.0). Acne is the darkest in red (R 117.4) and in green and blue (G 92.7, B 75.6). The R channel separates the classes most (range 117.4–184.9), but the classes overlap heavily on every channel — colour alone does not separate them. The values previously reported in this table were computed with wrong array indexing (image columns instead of channels) and have been corrected; the model features were unaffected because they use correct per-image indexing."
- Replace `fig_rgb_means.png` with the corrected-run figure (`working/61/reexec_corr/fig_rgb_means.png`, md5 `35e8571df11d21089b91f0ed31c975ed`), re-exported at 300 dpi (see S9).

**M4 — Narrow the "first" claims (P78-M1; P910-2; O-3, O-4, O-5, O-8, O-9; Phase 4 §3).**
- Current (§2): "The work's contribution is the first duplicate audit, the first duplicate-group-aware split, the first full multi-model comparison, and the first handcrafted-feature result on this collection."
- Proposed replacement: "The work's contribution is the first model benchmark evaluated on a duplicate-group-aware split derived independently from the raw collection, the first published duplicate audit with exact per-class counts and a full removal record on the raw collection, the first full multi-model comparison, and the first handcrafted-feature result on this collection. The curator's sibling dataset published similarity-grouped train/val/test splits on the same images first, with no model ever benchmarked on them."
- Current (§3 gap 1): "No duplicate or label audit exists."
- Proposed: "No published duplicate audit with exact per-class counts and a removal record exists on the raw collection; the curator's sibling dataset audited the same images with SHA-256, pHash and ResNet-50 embeddings and quarantined 6 conflicting-label images."
- Current (§3 gap 2): "No leakage-free evaluation exists."
- Proposed: "No model evaluation on a leakage-free split exists; the sibling dataset published group-aware splits with a leakage audit, but no model was benchmarked on them."
- Current (§4 items 1–2): "First duplicate and label audit on this collection." / "First duplicate-group-aware split. … so near-identical images cannot leak across train, validation and test."
- Proposed: "First published duplicate audit with exact per-class counts and a full removal record on the raw collection (see §5.6 for the corrected counts)." / "First model benchmark evaluated on a duplicate-group-aware split derived independently from the raw collection. The original split built from the incomplete enumeration leaks (see M1); only the corrected split has 0 true pairs spanning splits under the Hamming ≤ 4 definition."

**M5 — Correct the CC0 licence claim (P78-M5; P910-3; O-14, O-22; Phase 2 §6).**
- Current (§6, §12): "9,791 images in 6 classes, about 2.83 GB as a zip, CC0." / "download the dataset (…, 9,791 images in 6 classes, CC0)".
- Proposed replacement (both places): "9,791 images in 6 classes, about 2.83 GB as a zip. Licence unestablished: no licence is stated on disk, in the archive, or in the retrieved Kaggle dataset page text, and the dataset page states that original creators retain their applicable rights and that redistribution rights must be checked before any public release. Research and educational use only; redistribution requires per-source checks against the original providers' terms (ISIC, SCIN, ACNE04, Figshare/Mendeley, Roboflow). Not for clinical use."

**M6 — Downgrade "SVM wins / best honest model" (P78-M3; P910-9; O-11, O-16; Phase 5+6 §5.2).**
- Current (§5.4, §7.1, README): "The final notebook keeps only the SVM RBF C=10 — the best honest model." / "The SVM RBF C=10 wins on test accuracy (0.8555) and macro-F1 (0.8262), and its CV (0.8582) is the highest of the six."
- Proposed replacement: "The final notebook keeps only the SVM RBF C=10 — the highest point estimate among the six models. The SVM's advantage over the next-best model (XGBoost, test 0.8330, macro-F1 0.8027) is not statistically significant (McNemar p=0.14; CV gap 0.28 points). After Bonferroni correction for the 5 comparisons (α=0.01) only RandomForest and LogisticRegression differ significantly from the SVM. 'Highest point estimate' is the strongest supportable wording."

**M7 — Disclose test-used-for-selection as a limitation and reframe the headlines (P56-1; P78-M4; P910-4).**
- Add to §5.2 (Disclosed defects and limitations), as a new first item: "Test set used for selection. The model was selected by held-out test accuracy (work notebook cell 30), the regularised refit was triggered by the train–test gap (cell 33), and the quality gate was evaluated on test. There is no untouched holdout for the selected model anywhere in this study. The reported test numbers are therefore selection-influenced. The mitigating fact is that selection by cross-validation would pick the same winner (CV ranking SVM 0.8581 > XGBoost 0.8553 > MLP 0.8397 > RandomForest 0.8391 > LogisticRegression 0.7644), so selection did not change which model was kept; it inflates how good the kept model looks. A bootstrap winner's-curse estimate (audit-computed, 2,000 resamples) puts the expected inflation at +0.14 accuracy points (95th percentile +2.63) and +0.34 macro-F1 points (95th percentile +3.37). The selection-free estimate for the fixed C=10 settings is the CV mean (0.8582 published / 0.8581 local), which leads the results presentation. A nested group-aware cross-validation with a locked holdout is the required fix (see §10)."
- Add the same disclosure, in one sentence, to README ("Limitation you must know") and to the abstract: "Model selection used the test set; no untouched holdout exists, so the test numbers are selection-influenced and the cross-validation mean is the selection-free estimate."

**M8 — Add the corrected-split results, macro-F1 leading, composition stated (P56-5; Phase 5+6 §4).**
- Add a new §7.7 (and a README paragraph): "On the leakage-free corrected split (7,763 images; train 6,258 / val 442 / test 1,063) the SVM scores macro-F1 0.7801 (n=1,063; bootstrap 95% CI 0.735–0.818) and CV 0.8527 ± 0.0055. Accuracy is 0.8984 (Wilson 95% CI 0.879–0.915), but the corrected test set is 65.6% Normal Skin (697/1,063), the easiest class (F1 0.9604); applying the corrected per-class recalls to the original test class mix gives a composition-adjusted accuracy of 0.8517, essentially identical to the original headline 0.8555, and the majority baseline on the corrected test is 0.6557. The entire accuracy 'gain' is composition. Accuracy 0.8984 must not be compared with 0.8555 as an improvement, and macro-F1 is the headline on this split. Per-class F1 on the corrected split: Acne 0.7292 (n=44), Fungal Infection 0.6667 (n=40), Hyperpigmentation 0.6168 (n=50), Normal Skin 0.9604 (n=697), Skin Cancer / Lesions 0.8481 (n=75), Vitiligo 0.8598 (n=157). The corrected-split demo is 3 of 3 (a 3-sample anecdote, not evidence)."
- Restate the quality gate in the same section: "The quality gate is restated in macro-F1 terms: no model reaches macro-F1 0.90 on either split."

**M9 — Resolve the P56-2 provenance break; name one final model (Phase 5+6 §7; Phase 8 P78-M7).**
- Proposed disclosure to replace REPORT §5.2's `results_summary.csv` paragraph and §5.4's CSV paragraph: "The work notebook's cell-35 stored output records the final model as SVM C=1.0 (test 0.8236, macro-F1 0.7973), while both on-disk copies of `results_summary.csv` record the final model as SVM C=10 (test 0.8555, macro-F1 0.8262). The CSV's final_* columns were edited/regenerated after the work run with no recorded step; the provenance of that edit is [state the established provenance here once Phase 12 determines it — do not submit with this bracket unresolved]. The final model for this paper is SVM RBF C=10, chosen because [state the single stated reason: highest test point estimate / highest CV — pick one and use it consistently]. The top-level `results_summary.csv` kept row carries the local-run CV (0.8581 ± 0.0055); the staged `github/results_summary.csv` kept row carries the published-run CV (0.8582 ± 0.0053); the two files differ in that row only."
- Do not submit until the bracket is resolved and one consistent account holds across work notebook, CSV, final notebook and REPORT.

**M10 — Downgrade the mikedelong protocol to listing-level citation (P78-M2; O-7; Phase 4 §2.1).**
- Current (§3 table, §3 text, §11 ref 1): "ResNeXt50 image embeddings (2048-dim, torch) + LogisticRegression, plain random stratified train_test_split (test_size 0.2) | 0.971 weighted F1" / "DeLong's notebook has zero mentions of duplicate, hash, md5 or group handling."
- Proposed replacement: "mikedelong, 'f1 = 0.971 with logistic regression' (Kaggle notebook on this dataset; dataset Code tab lists exactly one notebook with this title, accessed 8 Dec 2026). Reported 0.971 weighted F1. The protocol details (ResNeXt50 embeddings, random stratified split, absence of duplicate handling) are as described in the dataset's literature and have not been independently verified from the notebook's contents; they are cited as the notebook's reported account pending a live-browser verification read. The 0.971 is plausibly leakage-inflated (see M12), which is an inference from the leakage measured here and the 9–21 macro-F1-point inflation range reported in the dermatology leakage literature — not a measurement."

**M11 — Remove CV–test agreement as anti-leakage evidence (P78-M6; P78-C1).**
- Current (§8): "CV–test agreement for the other models (local run) is also tight — SVM C=10 0.0025, XGBoost 0.0223, MLP 0.0161, RandomForest 0.0361, LogisticRegression 0.0326 — no model shows a CV/test disagreement that would suggest leakage."
- Proposed replacement: "CV–test agreement for the other models (local run) is tight — SVM C=10 0.0025, XGBoost 0.0223, MLP 0.0161, RandomForest 0.0361, LogisticRegression 0.0326 (numbers verified) — but agreement between two estimates cannot certify absence of leakage: the CV folds are computed on the training set, and 5,175 true near-duplicate pairs span train–val, so the CV estimate is itself inflated by leaked near-duplicates. No leakage conclusion is drawn from CV–test agreement anywhere in this report."

**M12 — Withdraw the ceiling / "most likely" causal claims and the clinical framing (O-13, O-17, O-19, O-20; P78-m8; Phase 9+10 §2.2).**
- Current (§5.6): "that is the most likely explanation for the 0.971 reported elsewhere on this collection."
- Proposed: "that is a plausible explanation for the 0.971 reported elsewhere on this collection; it is an inference, not a measurement — the experiment that would test it (re-running both pipelines on both splits) has not been done."
- Current (§7.3): "The Vitiligo vs Hyperpigmentation pair — the clinically confusable one — is handled well on the Vitiligo side (recall 0.8971) and worst on the Hyperpigmentation side (recall 0.7302)."
- Proposed: "Vitiligo vs Hyperpigmentation is the most visually confusable pair in this collection (9 images cross between them: Vitiligo → Hyperpigmentation 5, Hyperpigmentation → Vitiligo 4). Vitiligo recall is 0.8971; Hyperpigmentation recall is the worst in the table (0.7302) and its errors scatter to every other class. This is a photo-sorting observation about uploader-labelled images, not a clinical finding."
- Current (§7.5): "The kept model stays C=10: its CV agrees with its test score, so the gap is memorisation, not leakage, and the refit trades real accuracy for a cosmetic gap."
- Proposed: "The kept model stays C=10: its CV agrees with its test score, so the gap is consistent with train memorisation, but CV–test agreement does not rule out leakage (see M11). The refit trades 3.19 points of test accuracy and 2.89 points of macro-F1 for a gap below the notebook's 0.05 flag."
- Current (§8): "On a leakage-free grouped split, 0.8555 with handcrafted features is the honest ceiling of this approach" / "The real ceiling here is not the model, it is the data: the labels are unverified, 1,422 near-duplicate pairs sit in different classes, and the two weakest classes have only 29 and 63 test images."
- Proposed: "On the original grouped split the SVM scores 0.8555 (leak-free-subset 0.8330) and on the corrected split macro-F1 0.7801; no ceiling claim is made from a single seed with no deep comparator and no ablation in the project. The data impose limits that this study cannot separate from the model's limits: the labels are unverified, 5,926 true near-duplicate pairs sit in different classes, and the two weakest classes have only 29 and 63 test images on the original split (40 and 50 on the corrected split). Verifying the labels on the cross-class near-duplicate pairs is the single highest-value next step, worth more than any model change."

## 4.4 SHOULD-FIX (10)

| # | Item | Audit trace | Acceptance test |
|---|---|---|---|
| S1 | **Nested group-aware CV + locked holdout, 3 seeds** (Phase 9+10 §12 design, steps 1–6): outer 80/20 group-aware split with class-share check (reject draw if any class's holdout share differs > 3 pts); inner 3-fold group-aware CV over development only, six models + SVM C grid {0.1, 1, 10}, selection by inner-CV macro-F1; scaler inside a `Pipeline`; refit on development, evaluate once on locked holdout; repeat seeds 43, 44; report holdout macro-F1 mean + range; quality gate (macro-F1 ≥ 0.90) on holdout only. | P56-1, P910-4, R2-M2 | R2 withdraws Reject only when this is executed and reported. |
| S2 | **Tighten the similarity definition before any new split** (Phase 9+10 §12 precondition): sibling's gate (64-bit pHash Hamming ≤ 5 *plus* ResNet-50 embedding cosine ≥ 0.90) or Hamming ≤ 2 on 8×8 aHash with group-size cap (no chaining beyond size 50); verify largest group < 2% of clean set before splitting. | C-03, P910-5, R2-M4 | No new split repeats the corrected split's 65.6%-Normal test set. |
| S3 | **Multi-model comparison on the corrected split** — all six models, same protocol; per-class tables for each. | Phase 5+6 open item 3, R1-M6 | Corrected-split comparison table exists; ranking (if any) stated with McNemar. |
| S4 | **Deep-learning comparator on the grouped split** (EfficientNet-B0 / ConvNeXt V2 Tiny, dataset page's planned benchmarks) **plus SVM re-run on the uncleaned random split** — to measure how much of the 0.971 the leak explains. | Phase 4 open items 3–4, REPORT §10 item 3, R1-M5/R3-M4 | Classical-vs-deep gap stated on identical footing; 0.971 inference becomes a measurement or is dropped. |
| S5 | **Fold the audit ablation into the final notebook** (colour-only 0.7580, texture-only 0.6904, full 0.8555; edge +2.1 pts) + permutation importance; state it is audit-computed until the notebook produces it. | P56-6, Phase 4 D: Weak | Feature-value claims in the paper trace to notebook output. |
| S6 | **Add calibration to the final notebook** (`CalibratedClassifierCV`, not `SVC(probability=True)`); report Brier / log-loss / ECE per split; per-class reliability for Fungal/Hyperpigmentation. Audit-computed Platt ECE 0.0297 / 0.0351 is cited as audit-computed until then. | P910-6, Phase 9+10 §10 | Calibration section exists in the paper with project-produced numbers. |
| S7 | **Per-class CIs in every results table** (bootstrap 2,000 / Wilson, as audit-computed in Phase 5+6 §5.1 and Phase 9+10 §9); macro-F1 CIs on both splits; no per-class ranking claimed where CIs overlap. | P910-7, P56-7 | Every headline carries a CI; Fungal/Hyperpigmentation claims carry the "small-n" caveat. |
| S8 | **Tabulate confusion-matrix counts + error-direction analysis** (§7.3): full 6×6 count tables for both splits and the leak-free subset; disease→Normal (2.3% orig / 3.0% corr, incl. 1 Cancer corr) and Fungal→Cancer (9/40 corr) discussed; leak-free-subset pattern-unchanged finding stated. | P78-m10, P910-8, Phase 9+10 §3 | §7.3 no longer says "no count table is given here". |
| S9 | **Figures at 300 dpi** with `dpi=` recorded, figure numbers + captions stating `n`, data source and run; label the top-level (local-run) figure set; export step documented. | P78-m4/m5, Phase 7 | All 8 figures print-ready; corrected RGB figure included. |
| S10 | **Full references + small disclosures**: authors/years/venues/DOIs/URLs for refs 4–10 (fix ref 4's "prior CNN work" — Phase 4's ACNE04 source is handcrafted-feature models); pre-CV scaler caveat; population-vs-sample std; §5.1 refit clarified as work-notebook-only; README "How to run" states local CV at the expectation. | P78-m3/m2/m1/m6/m9 | Reference list verifiable without the audit record. |

## 4.5 NICE-TO-HAVE (7)

| # | Item | Audit trace | If not done |
|---|---|---|---|
| N1 | Sampled manual review of the cross-class near-duplicate pairs (label-noise ceiling; 1,422 stored / 5,926 true). | Phase 4 open item 9; Phase 2 open item 3 | List as the highest-value future work (§10 item 2). |
| N2 | Source-confound probe: errors/accuracy vs image resolution or source collection. | OI-9 | List as limitation (per-image source attribution unavailable). |
| N3 | Per-class calibration breakdown (reliability per class). | OI-10 | List as future work. |
| N4 | Live-browser verification of the mikedelong notebook contents. | Phase 4 open item 1 | Keep M10's pending-verification citation. |
| N5 | Licence confirmation from Kaggle dataset metadata/API. | Phase 2 open item 1 | Keep M5's "licence unestablished" wording. |
| N6 | Direct overlap comparison of Project 61's grouping vs the sibling dataset's grouping. | Phase 2 open item 5 | State the 1,436-vs-6 reconciliation (Phase 2 §7) as the current account. |
| N7 | Visual inspection of a sample of removed files and giant-group members (how many of the 1,436 / 2,028 are true copies vs distinct images). | Phase 2 open item 2 | State the chaining caveat wherever removal counts appear. |

## 4.6 CANNOT-FIX (6) — disclose, never claim away

| # | Item | Audit trace | Required disclosure wording |
|---|---|---|---|
| X1 | Same-person leakage (no patient/lesion IDs). | Phase 9+10 §8.3; P910-5 | "Patient independence cannot be verified: no patient or lesion identifiers exist, so the same person could appear in train and test. The leakage figures in this paper cover image similarity only; same-person leakage is unbounded and unmeasurable from this data." |
| X2 | Label ground truth (no biopsy / dermatologist adjudication). | Phase 2 §2; Phase 9+10 §2.2 | "Labels are unverified uploader folder labels with no clinical ground truth. The model sorts photos; it does not diagnose." |
| X3 | External validation / subgroup analysis (no second dataset; no skin-tone, age, sex or acquisition metadata). | Phase 4 I: Weak; Phase 9+10 §9.3 | "Single collection, single split lineage, no external validation, no subgroup or fairness analysis possible from the data as supplied. Performance on other populations, skin tones and acquisition settings is unknown." |
| X4 | The sibling dataset published grouped splits first — the unqualified "first split" claim is permanently unrecoverable. | Phase 4 §3 | Use only the narrowed wording in M4, permanently. |
| X5 | Test-selection bias in the already-published 0.8555 / 0.8262 can be disclosed and bounded, but those numbers can never become unbiased estimates of the selected model. | P56-1; Phase 9+10 §11 | M7 wording, permanently attached to those numbers wherever they appear. |
| X6 | The 90% quality gate was not reached on either split (0.8555 orig; 0.8984 corr accuracy but macro-F1 0.7801). | Phase 1; Phase 5+6 §1.2 | "No model reaches the 90% quality gate on either split; the shortfall is reported plainly instead of forced." (Already in the report — keep it.) |

## 4.7 Proposed title and abstract scope sentence (for the reframed manuscript)

- **Proposed title (unchanged in substance, narrowed in claim):** "Facial Skin Conditions Classification with Handcrafted Features and a Duplicate-Group-Aware Split on a 6-Class Real-Image Collection: A Leakage-Measured Classical Benchmark". If the journal prefers shorter titles, drop the subtitle after the colon — do not drop the "leakage-measured" framing from the abstract.
- **Honest scope sentence (abstract, replacing the current contribution paragraph; built from Phase 9+10 §6):** "On the 9,791-image, six-class Facial Skin Conditions – Real Image Collection, after removing duplicate files and splitting by duplicate group, a 27-feature handcrafted colour-and-texture SVM (RBF, C=10) sorts uploader-labelled facial photos with macro-F1 0.8262 on the original grouped split (n=533; 95% CI 0.785–0.863) and 0.7801 on the leakage-free corrected split (n=1,063; 95% CI 0.735–0.818); on the 437 original-test images with no near-duplicate in training it scores macro-F1 0.7981, so the original headline was inflated by ~2.8 macro-F1 points; the labels are unverified folder labels with no clinical ground truth, no patient identifiers and no external validation, and the model is a research baseline for sorting photos, not a diagnostic tool."

---

# 5. VENUE RECOMMENDATION (verified by web search, 8 Dec 2026)

Each venue below was checked by web search on 8 Dec 2026 for actual publication of this kind of work (skin-image classification / ML benchmarking / leakage methodology). Search evidence is cited per venue. APC figures below are as reported in the search results and must be re-confirmed at submission; the audit does not verify current APCs, waivers, or impact factors.

## 5.1 Recommended target: Journal of Imaging (MDPI, J. Imaging, ISSN 2313-433X)

- **Why it fits:** an imaging-methods venue whose scope explicitly covers medical and biomedical image analysis and understanding, image retrieval and classification, artificial intelligence in computer vision, and colour/texture/material appearance — the paper's actual content (handcrafted colour/texture features, image classification, duplicate-audit methodology) rather than its clinical pretensions. Its recent output centres on medical imaging ML (OpenAlex topic counts in the search result: Advanced Neural Network Applications, Medical Image Segmentation, Radiomics and Machine Learning in Medical Imaging).
- **Verifying evidence (this kind of work is actually published there):** "Skin Lesion Classification Through Test Time Augmentation and Explainable Artificial Intelligence" (Cino et al.), *J. Imaging* **2025**, *11*(1), 15, doi:10.3390/jimaging11010015 — a skin-lesion classification paper in this journal. The journal also runs special issues on deep learning in biomedical image segmentation and classification and on deep learning for image analysis, whose stated topics include image classification, lesion detection, robustness, and explainable deep learning for image analysis.
- **Practical notes:** international peer-reviewed open-access monthly; APC reported as 1,800 CHF in the search results (confirm at submission; check waiver eligibility). Impact factor reported as 3.8 in the search result (secondary source; not independently verified). The paper's 100-dpi figures must be re-exported at 300 dpi (S9) before submission here.
- **Risk:** a reviewer may still judge handcrafted-feature SVM work below the bar without the deep comparator (S4); the leakage-measurement contribution is the paper's best defence at this venue.

## 5.2 Fallback: Applied Sciences (MDPI, Appl. Sci.)

- **Why it fits:** a broad applied-sciences venue with an Applied Biosciences and Bioengineering section; it publishes skin-lesion classification methodology and — decisively for this paper — the leakage literature the paper builds on.
- **Verifying evidence:** "Quantifying Performance Inflation from Same-Lesion Data Leakage in Skin Lesion Classification: A Paired Evaluation on ISIC 2019", *Applied Sciences* **2026**, *16*, 11866 (Phase 4 source 4, full text read in this audit) — the closest published measurement of random-split inflation in dermatology, in this journal. Also "Skin Lesion Classification Using Hybrid Convolutional Neural Network with Edge, Color, and Texture Information", *Appl. Sci.* **2023**, *13*, 5497 (edge/colour/texture features — the same feature family as Project 61), and "Hybrid Transform-Based Feature Extraction for Skin Lesion Classification Using RGB and Grayscale Analysis", *Appl. Sci.* **2025**, *15*, 5860.
- **Practical notes:** international peer-reviewed open-access semimonthly; APC reported as 2,400 CHF in the search results (confirm at submission). Use this venue if *Journal of Imaging* rejects on novelty/scope, or if the authors want the leakage-methodology angle foregrounded — it is the natural home for the leakage argument.
- **Risk:** broader scope means less imaging-specific readership; the same novelty objection applies.

## 5.3 Stretch: Scientific Reports (Nature Portfolio, Sci. Rep.)

- **Why it is a stretch, not a target:** it publishes this kind of work and has the widest readership, but its bar for novelty and rigour is higher than the revised paper can currently meet (no deep comparator, no external validation, no clinical validity, single seed in the project as submitted). Submit here only after S1–S4 are complete, and only if the authors accept a likely rejection.
- **Verifying evidence:** "Skin lesion classification of dermoscopic images using machine learning and convolutional neural network" (Shetty et al.), *Sci. Rep.* **2022**, *12*, 18134, doi:10.1038/s41598-022-22644-9 — ML + CNN skin-lesion classification on HAM10000 (10,015 images), comparing classical ML algorithms with CNNs, in this journal. Also 2025 *Scientific Reports* skin-disease classification papers (attention-enhanced CNNs/transformers for monkeypox and skin-disease detection; CHASHNIt hybrid skin-disease classification, 23 classes).
- **Practical notes:** open access, broad scope, rigorous peer review; APC applies (confirm current figure at submission). The paper would need the deep comparator (S4), the nested-CV redesign (S1), and external validation or a second dataset to be competitive here — none of which exists yet.
- **Risk:** rejection on novelty (Weak A/B/D, Phase 4) is the expected outcome without S4; do not submit here first.

## 5.4 Venues NOT recommended

- **Clinical dermatology journals** (e.g. dermatology specialty journals): no reference standard, no external validation, no patient-level design — desk reject (R3-M2). Do not submit.
- **Generalist high-impact journals** (e.g. *Nature*, *Nature Medicine*): no algorithmic novelty, no deep comparator, no clinical validity. The PanDerm paper (*Nat. Med.* 2025) is the field's bar; this paper is not in that class.
- **Data journals as primary venue** (e.g. *Scientific Data*): the paper is a benchmark + audit, not a data descriptor; the dataset is someone else's Kaggle collection with an unestablished licence (M5).

## 5.5 Submission order

1. **Journal of Imaging** (target) — after all 12 MUST-FIX items + S1, S2, S3, S7, S8, S9, S10. S4 (deep comparator) strengthens the submission; if S4 cannot be done, submit with an explicit limitations statement that no deep comparator was run.
2. **Applied Sciences** (fallback) — if rejected at the target, reframe the cover letter around the leakage methodology.
3. **Scientific Reports** (stretch) — only after S1–S4 complete; do not submit first.

---

# 6. STRONGEST DEFENSIBLE CONTRIBUTION SENTENCE (revised from Phase 4 §5 / Phase 9+10 §6, with corrected numbers)

> On the 9,791-image, six-class Facial Skin Conditions – Real Image Collection, exact enumeration finds 107,885 Hamming ≤ 4 near-duplicate pairs (not 13,867 as first reported); after removing 2,028 files under the corrected enumeration and splitting the remaining 7,763 images by duplicate group, a 27-feature handcrafted colour-and-texture SVM (RBF, C=10) scores macro-F1 0.7801 (n=1,063; 95% CI 0.735–0.818) with 3-fold cross-validation of 0.8527 ± 0.0055, while on the 437 original-test images with no near-duplicate in training it scores macro-F1 0.7981 — the first leakage-measured, multi-model classical baseline reported for this collection, measured against a 0.2702 majority baseline on the original split, for research use only and not for clinical diagnosis.

Rules obeyed: uses only verified numbers (107,885 / 2,028 / 7,763 / 0.7801 / 0.8527 / 0.7981 / 0.2702); the 0.8555 is not headlined (it is a leaked-split number, reported only via its leak-free subset); never claims 90%+, SOTA, "first model", "first split" unqualified, or clinical readiness; "first" is qualified to "leakage-measured, multi-model classical baseline … for this collection"; the majority baseline is stated so the score is anchored; the licence is not stated.

---

# 7. PHASE 11 SUMMARY FOR THE AUDIT LOG

- **Verdicts:** R1 Technical — **MAJOR REVISION**. R2 Statistical & Methodological — **REJECT** (invitation to resubmit after validation redesign). R3 Domain Expert & Journal Editor — **REJECT as a clinical/diagnostic paper; MAJOR REVISION as a benchmarking-methods paper**. Unanimous: not acceptable as submitted.
- **Consolidated decision:** **Major Revision / Revise and Resubmit**, conditional on all 12 MUST-FIX items plus execution of the S1+S2 redesign; otherwise R2's Reject stands.
- **Revision plan counts:** MUST-FIX **12**, SHOULD-FIX **10**, NICE-TO-HAVE **7**, CANNOT-FIX **6** — **35 items total**.
- **Recommended venue:** target **Journal of Imaging (MDPI)** — verified: publishes skin-lesion classification ("Skin Lesion Classification Through Test Time Augmentation and Explainable Artificial Intelligence", *J. Imaging* 2025, *11*(1), 15); scope covers medical/biomedical image analysis and image classification. Fallback **Applied Sciences (MDPI)** — verified: published the ISIC 2019 same-lesion leakage paper (*Appl. Sci.* 2026, *16*, 11866) and skin-lesion classification with edge/colour/texture features. Stretch **Scientific Reports** — verified: Shetty et al., *Sci. Rep.* 2022, *12*, 18134 (ML+CNN skin-lesion classification on HAM10000).
- **Evidence preserved:** 8 files copied from `/tmp` to `working/61/evidence_p910/` and md5-verified (6 Phases 9+10 files + 2 Phases 5+6 files).
- **Simulation disclaimer:** this simulation does not guarantee acceptance at any venue and does not predict any journal's decision. No manuscript has been submitted anywhere.

---
*Phase 11 complete. No notebook was executed; no original file was modified. All numbers trace to the cited phase record; venue fit was verified by web search on 8 Dec 2026.*
