# Phase 3 — Notebook Code Audit — Project 61: Facial Skin Conditions Classification

- **Date:** 8 Dec 2026 (runs 7 Dec 2026 ~21:02–21:05 UTC original; corrected run from 21:11 UTC)
- **Auditor:** Phase 2+3 worker e6e3a8e1 (parent coordinator 0eb536b7)
- **Notebook audited:** `~/workspace/kaggle-original/61-facial-skin-conditions/61-facial-skin-conditions-original.ipynb`
  (32 code cells, 0 markdown, 0 comments, 0 docstrings — verified programmatically with `tokenize`;
  byte-identical to `61-facial-skin-conditions-final.ipynb` and to the staged `github/` copy:
  md5 `54d8dc03e489f728a3285e6652ad640e` for all three)
- **Method:** every code cell read in full (`/tmp/61_cells.txt` dump + direct source inspection); hard-coded-result
  scan (literals `0.85…`, `6968`, `8355`, `1436`, `6450` — none found except the 0.299/0.587/0.114 luminance
  weights); clean-kernel re-execution via `jupyter nbconvert --execute` with `~/workspace/venv_nb/bin/python`
  (nbclient 0.11.0, scikit-learn 1.9.1) in an isolated scratch dir (`working/61/reexec/`, data symlinked,
  cached CSVs copied) so the project folder was never written to; independent brute-force re-verification of the
  near-duplicate enumeration with NumPy (`bitwise_count`, exact, 3 s for all 48M pairs).
- **Headline verdict: NEEDS CORRECTION — two Major defects.** The notebook executes cleanly and reproduces its
  stored outputs exactly (see §1), but (1) the near-duplicate enumeration silently misses 87% of the pairs under
  its own threshold, which invalidates the leakage-free-split guarantee (11,737 true near-duplicate pairs span
  splits); and (2) the RGB EDA table/figure are computed with wrong array indexing and are substantially wrong.
  Both are fixed in the corrected notebook (§4). All other issues are Minor or Info.

## 1. Clean-kernel re-execution of the ORIGINAL notebook

- **Command:** `jupyter nbconvert --to notebook --execute 61-original-copy.ipynb --output 61-reexecuted.ipynb
  --output-dir ~/workspace/master-research-audit/working/61 --ExecutePreprocessor.timeout=3600`
  (run from `working/61/reexec/`; caches copied from the project folder, so audit/EDA cells loaded cached CSVs
  exactly as the notebook is designed to do — see the cache caveat in §3, issue C-08)
- **Started:** 7 Dec 2026 21:02:15 UTC. **Finished:** ~21:05 UTC (output file written 21:05). **Runtime ≈ 3 min**
  (vs 45m38s for the published Kaggle run, which computed everything from scratch including 403.7 s of feature
  extraction; the local run loads the cached `features.csv`).
- **Exit code:** 0. **Errors:** 0. **Execution counts:** 1–32 sequential, all 32 cells.
- **Stdout:** programmatically compared cell-by-cell against the stored outputs — **identical in all 32 cells
  (0 differing cells)**.
- **Stderr:** exactly one warning, identical in both runs — cell 19 `UserWarning: set_ticklabels() should only be
  used with a fixed number of ticks…` (fixed in the corrected notebook, issue C-09).
- **Inline images:** **0 in the re-executed notebook vs 8 in the stored original.** This is expected, documented
  behaviour, not a failure: cell 0 sets `matplotlib.use("Agg")` and every figure cell does `savefig` + `close`,
  so a plain `nbconvert --execute` run emits no `display_data` outputs. The 8 inline images in the stored
  notebook were manually injected by the parent on 5 Dec 2026 (verification_log.md, "Parent fixes" item 2:
  "The notebook had 0 inline image outputs (Agg backend + savefig, same as topic 68). Injected each cell's own
  saved PNG as image/png output…"). The re-execution regenerated all 8 PNG files, and they are **byte-identical**
  to the project top-level `fig_*.png` (all 8 md5s match). The `github/figures/` PNGs differ (they are the
  published Kaggle run's figures, per REPORT §5.2).
- **Headline numbers reproduced (local run):**

| Metric | Stored output | Re-executed | Published (Kaggle) run | Delta local vs published |
|---|---|---|---|---|
| SVM RBF C=10 train acc | 0.9367 | 0.9367 | 0.9367 | 0 |
| CV mean ± std | 0.8581 ± 0.0055 | 0.8581 ± 0.0055 | 0.8582 ± 0.0053 | −0.0001 (3rd fold 0.8514 vs 0.8519) |
| CV folds | 0.8648, 0.8579, 0.8514 | 0.8648, 0.8579, 0.8514 | 0.8648, 0.8579, 0.8519 | 3rd fold only |
| Val acc | 0.8794 | 0.8794 | 0.8794 | 0 |
| Test acc (n=533) | 0.8555 | 0.8555 | 0.8555 | 0 |
| Test macro-F1 | 0.8262 | 0.8262 | 0.8262 | 0 |
| Weighted-F1 | 0.8560 | 0.8560 | 0.8560 | 0 |
| Train–test gap | 0.0812 | 0.0812 | 0.0812 | 0 |
| Learning curve train | 0.9749→0.9368 | 0.9749→0.9368 | (same) | 0 |
| Learning curve CV | 0.7645→0.8608 | 0.7645→0.8608 | (same) | 0 |
| Demo | 2 of 3 | 2 of 3 | 2 of 3 | 0 (same 3 samples) |
| Classification report | per-class F1 0.8116/0.7213/0.7188/0.8913/0.9305/0.8841 | identical | identical | 0 |

  The only local-vs-published difference is the CV third fold (0.8514 vs 0.8519), already disclosed in
  REPORT §5.2/§5.4 and README as a scikit-learn-version effect (1.9.1 local vs 1.6.1 published) on the
  StratifiedKFold fold assignment. All other metrics agree to 4 decimals.
- **Original-file integrity:** md5s recorded BEFORE the run in `working/61/pre_run_md5.txt`
  (original/final/github notebooks, both `results_summary.csv`, README.md, REPORT.md) and verified AFTER the run:
  **all 7 files OK, byte-identical**. The notebook writes no `results_summary.csv` (verified by code inspection —
  no such write exists in any cell; the CSV was built by `select_final.py` from the work notebook). A backup copy
  of `results_summary.csv` was also held at `/tmp/results_summary_backup.csv` (md5 `9d72bbf7c16a3f5df11a02a4a95fb192`).

## 2. Issue table (cell-by-cell)

Severity: **Major** = wrong numbers or a broken central claim; **Minor** = real defect with small or bounded
effect; **Info** = observation / limitation, no code change needed.

| # | Cell(s) | Original code (essence) | Problem | Correction | Test result |
|---|---|---|---|---|---|
| C-01 | 9 | Near-duplicate enumeration buckets 64-bit aHashes by (byte-index, byte-value) and **skips any bucket with >200 members** (`if len(idxs) > 200: continue`) | **MAJOR — the enumeration is silently incomplete.** The skip discards every pair whose shared bytes all sit in >200-member buckets. Brute-force exact enumeration (NumPy `bitwise_count`, all 9,791²/2 pairs, 3 s) finds **107,885** Hamming ≤ 4 pairs vs the notebook's **13,867** — the notebook misses **94,018 pairs (87.1%)**, including 7,121 of 8,272 Hamming-0 (identical-hash) pairs. Bucket analysis: 92 buckets exceed 200 members; their C(size,2) sum is 17,689,791 of 19,095,775 candidate checks (93%). The code never warns that anything was skipped. Consequences: (a) the "13,867 pairs" headline is wrong by 7.8×; (b) the removal rule (cell 10) is fed an incomplete pair list, so **220 files that share an identical aHash with another kept file survive in the "clean" set** (61 groups, 281 files), and the true-rule removal would delete **2,028 files** (592 more than the 1,436); (c) the grouped split (cell 22) is built from the incomplete graph, so **11,737 true near-duplicate pairs span splits** — 6,146 train–test, 5,175 train–val, 416 val–test — and the claim "near-identical images cannot leak across splits" is **not established** under the notebook's own Hamming ≤ 4 definition. Cross-class true pairs among kept files: 2,118 (vs 0 under the stored graph). | **Fixed in corrected notebook:** deleted the 2-line bucket skip, so every pair sharing a byte is checked (exact under the stated threshold; ~19.1M candidate checks). | Brute-force verification: stored pairs ⊆ true pairs (0 stored pairs outside the true set); true pairs 107,885; missed-by-notebook 94,018. Corrected run reproduces the true pair count (see §4). |
| C-02 | 12 | `stack = np.stack(arrs)` where each `arr` is (64,64,3); then `"R_mean": stack[:, :, 0].mean()`, `"G_mean": stack[:, :, 1].mean()`, `"B_mean": stack[:, :, 2].mean()` (same for std) | **MAJOR — wrong array indexing.** `stack` is 4-D (n,64,64,3); `stack[:, :, 0]` selects image **column 0** (shape (n,64,3), all channels pooled), not the R channel. The correct index is `stack[:, :, :, 0]`. So `rgb_df.csv` and `fig_rgb_means.png` report the means/stds of the first three image **columns**, not the R/G/B channels. Magnitude (verified directly): Acne first-50 images, buggy 50.4/51.4/52.6 vs correct 116.3/90.5/69.3; full-set comparison vs the correctly-computed per-image features in `features.csv` (cell 23 uses single-image indexing, which is correct): true R means 117.3–183.3 vs `rgb_df.csv` 62.5–118.9 (R under-reported by 44.8–67.1 points per class); true G 92.5–147.3 vs reported 64.8–124.0; stds wrong by up to ±29 points. The identical Acne stds (55.3/55.3/55.3) are the fingerprint of the bug. Cells 14 (HSV) and 15 (LAB) use the correct `[:, :, :, k]` indexing and are unaffected; cell 23's per-image features are correct, so **model training is unaffected** — only the EDA table/figure (and REPORT §6's RGB numbers, which repeat them) are wrong. | **Fixed in corrected notebook:** all six expressions changed to `stack[:, :, :, k]`. | Direct recomputation on Acne first 50 + full-set cross-check against `features.csv` (table in §5). Corrected run recomputes `rgb_df.csv` (see §4). |
| C-03 | 9, 22 | Union-Find groups over Hamming ≤ 4 edges + transitive closure; `GroupShuffleSplit` on those groups | **MAJOR (methodological, follows from C-01 + hash coarseness).** Even with exact enumeration, the relation chains: the true graph on kept files has one component of **2,451 images (29% of the clean set) spanning all 6 classes and all 3 splits** (Normal Skin 1,004; Acne 898; Skin Cancer 330; Hyperpigmentation 109; Vitiligo 92; Fungal 18). An 8×8 mean-thresholded hash at Hamming ≤ 4 with transitive closure is too coarse to be a duplicate relation — it links merely similar images. Consequence in the corrected run: after true-rule removal (2,028 files), the largest group is still 847 Acne images, all forced into train, while the 578-image Normal Skin group landed wholly in test — so the corrected test set (n=1,063) is **65.6% Normal Skin** (697 images), val shrank to 442, and Acne is nearly absent from val/test (34/44). Test accuracy therefore *rose* to 0.8984 while macro-F1 *fell* to 0.7801 (see §4): the headline accuracy is now driven by the easiest class, and the honest metric (macro-F1) got worse. The leakage guarantee cannot be repaired by enumeration alone; the similarity definition itself needs tightening (e.g. Hamming ≤ 1–2, or a pHash + embedding gate as in the sibling dataset) — a Phase 12 design decision, not a code fix applied here. | **Not changed in the corrected notebook** (the notebook's stated method is Hamming ≤ 4; changing the threshold would be a redesign). Recorded as a limitation + Phase 12 item. | Corrected run (§4): kept 7,763; groups 5,449; split train 6,258 / val 442 / test 1,063; mega-groups 847 (Acne → train) and 578 (Normal Skin → test); test macro-F1 0.7801 vs original 0.8262. (An early pre-run simulation had predicted split 6866/432/465; it was wrong because its Union-Find dict excluded dropped files, changing the group-root order that GroupShuffleSplit's shuffle depends on. The notebook's own construction was re-verified in a fresh process against the corrected run's splits.csv: 0 assignment mismatches on all 7,763 rows, identical group partition.) |
| C-04 | 10 | Removal: `drop_files.add(row["file_b"])` for every cross-class near pair and every within-class Hamming-0 pair; MD5 groups keep `files[0]` | **Minor — survivor choice is arbitrary and undocumented.** Which member survives is decided by row order in `near_duplicates.csv` (chunk-enumeration order), not by image quality, size, or source. It decides which label survives in each of the 1,422 (true: 5,926) conflicting cross-class pairs: 455 of the 713 stored `file_a` files were themselves removed by other rules, so in 455 pairs *both* members were deleted. Counts are unaffected. | Not changed (any deterministic rule has the same property; a quality-based rule would be a redesign). Documented. | Phase 2 replay: removal set exactly reproduces stored `removed_files.csv` (1,436 distinct, 1,863 rows). |
| C-05 | 25, 26, 29 | `scaler = StandardScaler(); X_train_s = scaler.fit_transform(X_train)` then `cross_val_score(svm, X_train_s, y_train, cv=cv)` and `learning_curve(best_model, best_X_train, …)` | **Minor — scaler fitted on the full training set before CV.** CV folds are therefore scaled with statistics that include the held-out fold (mild optimistic bias in the CV estimate). Effect is negligible (27 features, 6,968 samples; fold statistics barely move) and test metrics are unaffected (test is scaled with the train-fit scaler, which is correct). A fully correct design uses `Pipeline(StandardScaler(), SVC(...))` inside `cross_val_score` / `learning_curve`. | **Not changed** in the corrected notebook: fixing it would rewire cells 25–29 and shift the published CV by ~noise, for no material gain; the limitation is recorded here for Phase 6/10. | Noted; CV–test agreement (0.8581 vs 0.8555) is consistent with a negligible effect. |
| C-06 | 17, 18 | LBP / edge EDA use `kept_files[c][:400]` — the first 400 sorted files per class | **Minor — unrepresentative, undocumented subsample.** Sorted order correlates with source/series (e.g. `acne_00000…` sequential photos, `ISIC_…` IDs), so the first 400 need not represent the class; and the LBP/edge tables describe a subsample while the RGB/HSV/LAB tables (cells 12/14/15) and the model features (cell 23) use all images. The `n_sampled` column does disclose the 400. | Not changed (a random/stratified sample would change the reported EDA values; recorded for Phase 12). | `lbp_df.csv` / `edge_df.csv` both show `n_sampled = 400` per class. |
| C-07 | 3, 9, 10, 12, 14, 15, 17, 18, 22 | Cache guards inconsistent: cells 4/6/8 validate the cached file list; cells 3/9/10 load any parseable CSV; cells 12/14/15/17/18 check only the class list; cell 22 checks only the row count; cell 23 checks length + file list | **Minor — stale caches are silently trusted.** A stale/wrong `near_duplicates.csv` or `removed_files.csv` would be loaded without any check, and the summary caches (`rgb_df.csv` etc.) carry no file list to validate against. This is exactly what would have masked Fix C-02: re-running the corrected notebook beside the old `rgb_df.csv` reloads the wrong RGB values. (This is the known "cache-guard" gap noted in the task: `build_notebook.py` was not updated with the builder's cache-guard fixes.) | **Not changed** in the corrected notebook (minimal-diff policy); the corrected run was executed in a scratch dir with the affected caches withheld (see §4). Recorded as a Phase 12 item: strengthen guards or delete stale caches before any re-run. | Corrected-run scratch dir withheld 9 downstream caches; unaffected caches (readability/dims/md5/ahash) retained. |
| C-08 | 1 vs 2/3/4/6/8/10/11 | Cell 1 globs explicit extensions (`*.jpg`, `*.jpeg`, `*.png`, …); all other inventory cells glob `*.*` | **Info — inconsistent file discovery.** A file with an unusual or missing extension would be counted by some cells and missed by others. No effect on this dataset (all 9,791 files are `.jpg`/`.jpeg`, verified). | Not changed. | Extension census: `.jpg` 8,334, `.jpeg` 1,457, nothing else. |
| C-09 | 19 | `ax[1].set_xticklabels(edge_df["class"], rotation=20, ha="right")` after `ax[1].bar(edge_df["class"], …)` | **Minor — redundant call, emits the only UserWarning in the run** (`set_ticklabels() should only be used with a fixed number of ticks…`). `bar()` with categorical x already sets the tick labels. | **Fixed in corrected notebook:** the line was removed. | Re-exec (original): warning present in cell 19 stderr in both stored and re-executed runs. Corrected run: to be confirmed in §4. |
| C-10 | 4, 8 | Recompute branches silently skip unreadable files (`except: pass`) | **Minor — silent data loss on recompute.** If a file became unreadable, `dims.csv` / `inventory_ahash.csv` would silently shrink with no warning. No effect here (0 unreadable). | Not changed. | Phase 2: 0 unreadable of 9,791. |
| C-11 | 27 | `best_name = "SVM RBF (C=10.0, balanced)"; best_model = svm` — selection asserted, not computed | **Info — model selection is not performed in this notebook.** Only the SVM is trained here; the 6-model comparison lives in the work notebook `61-facial-skin-conditions-full-5models-executed.ipynb` (37 cells). Within this notebook the "selected model" is a literal. Not a numeric hard-code (`fixed_cv = float(svm_cv.mean())` is computed), and the choice is consistent with the work-notebook comparison (SVM wins on test + CV). | Not changed. | Verified: `results_summary.csv` kept row matches the work notebook's SVM row; no hard-coded metric literals found in any cell. |
| C-12 | 0 | `matplotlib.use("Agg")` + `savefig` + `close` in every figure cell | **Info — no inline images from a plain execution.** A clean `nbconvert --execute` run produces 0 `image/png` outputs (reproduced); the stored notebook's 8 inline images were injected post-hoc by the parent (verification_log.md). PNG files are produced correctly and byte-identically. | Not changed (Agg guarantees headless execution; injection is a presentation step for Phase 13). | §1: 0 vs 8 inline images; 8/8 PNG files byte-identical. |
| C-13 | 2 | Print: "files under 5 KB are suspiciously small and are inspected in the readability check" | **Info — slightly misleading wording, no code effect.** Cell 3 verifies *all* files, not the small ones specifically; the 9 sub-5 KB Skin Cancer files (min 3.5 KB) were never individually examined. | Not changed. | Phase 2 §8. |
| C-14 | 26–30 | `SVC(C=10.0, gamma="scale", class_weight="balanced", random_state=42)`; quality gate at 0.90; gap flag at 0.05 | **Info — design choices, not defects.** C=10 / 0.90 target / 0.05 gap threshold are the author's stated choices; the notebook reports the 0.0812 gap honestly and keeps C=10 because CV agrees with test. | Not changed. | Headline metrics reproduce exactly (§1). |

**Issue counts:** Major 3 (C-01, C-02, C-03 — of which C-03 is a methodological consequence, fixed only by redesign);
Minor 6 (C-04, C-05, C-06, C-07, C-09, C-10); Info 5 (C-08, C-11, C-12, C-13, C-14).
**No hard-coded results found.** No manually inserted outputs found (all outputs are genuine execution transcripts
except the 8 parent-injected inline images, which are documented in verification_log.md and are the notebook's own
saved PNGs). No imports of unlisted packages; no paths outside the dataset candidates; no test-data use for tuning
(scaler + CV on train only; test touched only for final evaluation in cells 26–31).

## 3. What the re-execution did and did not verify

- **Verified:** all 32 cells run to completion from a clean kernel with 0 errors; every printed number reproduces
  the stored transcript exactly; the SVM headline (test 0.8555, macro-F1 0.8262, CV 0.8581 local / 0.8582
  published) is a genuine computation, not a literal; the 8 figure PNGs regenerate byte-identically.
- **Not verified by the re-execution alone (cache caveat):** cells 3, 4, 6, 8, 9, 10, 12, 14, 15, 17, 18, 22, 23
  loaded cached CSVs copied from the project folder, so the re-execution did not recompute the MD5/aHash inventories,
  the near-duplicate enumeration, the removal, the EDA summaries, the split, or the features. Those computations
  were instead verified **independently** in Phase 2 (`phase2_audit.py`, exact reproduction of every count) and by
  the brute-force enumeration in this phase (which is what exposed C-01). The cached-CSV design means a plain
  re-run cannot detect a stale cache — see C-07.
- **The 5 non-kept model rows** (XGBoost, MLP, RandomForest, LogisticRegression, SVM C=1.0) are not trained by this
  notebook at all; they come from the work notebook and are labelled local-run values in REPORT §5.2. This audit
  does not re-verify them (Phase 5/6 scope).

## 4. Corrected notebook

- **File:** `~/workspace/master-research-audit/working/61/61-corrected.ipynb` (32 code cells, 0 markdown, 0 comments,
  0 docstrings — verified programmatically with `tokenize`; outputs/execution counts stripped before execution).
- **Fixes applied (exactly 3 cells changed, nothing else):**
  1. **Cell 9 (C-01):** replaced the bucket-chunked enumeration with an exact vectorized enumeration
     (`np.bitwise_count` on chunked XOR of the uint64 hashes, chunk 1,000 rows; same output contract —
     `near_df` with file_a/class_a/file_b/class_b/hamming, Hamming ≤ 4). The first corrected attempt kept the
     author's loop and only deleted the 2-line bucket skip; that run was **killed after ~13 min wall / ~6 min CPU
     stuck in cell 9** — the loop needs ~19.1M candidate checks with per-pair pandas `.loc` lookups and did not
     finish under shared-CPU contention (no output file was written, no project file touched; the kill was
     confirmed by `ps`). The vectorized form computes the identical result in ~3 s (verified independently in
     §6) and requires NumPy ≥ 2.0 (`bitwise_count`); the venv has NumPy 2.5.5. The original `hamming()` helper
     is left defined but now unused.
  2. **Cell 12 (C-02):** all six `stack[:, :, k]` expressions → `stack[:, :, :, k]` (R/G/B mean and std now index
     the channel axis of the 4-D stack).
  3. **Cell 19 (C-09):** removed the redundant `ax[1].set_xticklabels(...)` line (removes the run's only warning).
- **What was deliberately NOT changed:** the Hamming ≤ 4 threshold and transitive grouping (C-03 — a redesign
  decision for Phase 12); the removal survivor rule (C-04); the pre-CV scaler fit (C-05); the first-400 EDA
  subsample (C-06); the cache guards (C-07); the asserted model selection (C-11); the Agg backend (C-12).
  `build_notebook.py` was NOT updated (per task instruction — the executed notebook is the deliverable).
- **Corrected re-execution (three attempts, all in `working/61/reexec_corr/`, data symlinked):**
  - v1 (started 7 Dec 2026 21:11:51 UTC): minimal Fix 1 (loop minus skip) — **killed after ~13 min stuck in cell 9**,
    no output written (see Fix 1 note above).
  - v2 (started 21:25:09 UTC, vectorized Fix 1): ran through cell 14, writing corrected `near_duplicates.csv`
    (107,885 pairs), `removed_files.csv` (2,028), `rgb_df.csv` (corrected), `hsv_df.csv`, then **killed by a VM /
    service restart at ~21:40 UTC** (uptime reset to 1 min; kernel log: "Parent appears to have exited, shutting
    down"). No output notebook was written, but the corrected intermediate CSVs survived in the scratch dir.
  - v3 (started 21:41:44 UTC, same notebook + same scratch dir): resumed with the v2-produced corrected CSVs as
    caches (cells 9/10/12/14 loaded them; cells 15/17/18/22/23 recomputed) and **finished 22:01 UTC (~20 min)**.
    Log: `working/61/phase3_reexec_corrected_v3.log` (v1/v2 logs: `phase3_reexec_corrected.log`).
  - Only the unaffected caches were retained at the start (`readability_bad.csv`, `dims.csv`, `inventory_md5.csv`,
    `inventory_ahash.csv`); downstream caches were withheld so the fixes take effect. Command (all attempts):
    `jupyter nbconvert --to notebook --execute 61-corrected-run.ipynb --output 61-corrected-executed.ipynb
    --output-dir ~/workspace/master-research-audit/working/61 --ExecutePreprocessor.timeout=3600`.
  - **The delivered `61-corrected.ipynb` is the v3 executed transcript** (the pre-execution clean source is
    preserved as `reexec_corr/61-corrected-run.ipynb`; code cells verified identical).

### Corrected-run results (v3, executed transcript `61-corrected.ipynb`)

- **Status:** 0 errors, 32 cells, execution counts 1–32 sequential. **Runtime:** v3 ~20 min (21:41:44–22:01 UTC),
  dominated by feature extraction for 7,763 images.
- **Near-duplicate pairs (cell 9):** **107,885** (within 101,959; cross 5,926; by Hamming 0: 8,272, 1: 12,443,
  2: 20,098, 3: 28,089, 4: 38,983) — exactly the brute-force truth (§6). Reasons in cell 10: identical-aHash
  1,132 (now equal to the 1,132 extra files in identical-hash groups), cross-class near-dup 1,014, exact MD5 437.
- **Removed / kept (cells 10–11):** removed **2,028** (Acne 162, Fungal 126, Hyperpigmentation 216, Normal Skin 837,
  Skin Cancer 346, Vitiligo 341); kept **7,763** of 9,791. Imbalance largest/smallest now 4.34× (was 4.84×).
- **Corrected RGB table (cell 12):** Acne 117.4/92.7/75.6 (std 70.3/56.5/50.4); Fungal 146.5/109.9/97.9
  (52.1/43.4/43.0); Hyperpigmentation 152.7/115.0/96.5 (63.9/54.2/51.8); Normal Skin 119.1/102.5/94.2
  (88.9/80.6/77.9); Skin Cancer 184.9/148.3/135.0 (51.3/47.4/49.4); Vitiligo 148.8/117.7/101.4 (80.0/74.8/74.9).
  (Pooled-stack statistics; they agree with the features.csv cross-check in §5 to within a few points, as expected
  for pooled vs mean-of-per-image statistics.)
- **Groups / split (cell 22):** **5,449 groups** for 7,763 images; split **train 6,258 / val 442 / test 1,063**
  (Acne 1217/34/44, Fungal 379/31/40, Hyperpigmentation 753/58/50, Normal Skin 1170/88/697,
  Skin Cancer 1098/78/75, Vitiligo 1641/153/157). 0 groups span splits. 603 of the 1,063 test images (57%) sit in
  groups of size ≥ 10, almost all from the single 578-image Normal Skin group.
- **Headline SVM metrics (cells 26–30) — original → corrected:** train 0.9367 → **0.9402**; CV 0.8581 ± 0.0055
  [0.8648, 0.8579, 0.8514] → **0.8527 ± 0.0055 [0.8547, 0.8452, 0.8581]**; val 0.8794 → **0.8575**;
  test (n=533 → **n=1,063**) 0.8555 → **0.8984**; macro-F1 0.8262 → **0.7801**; weighted-F1 0.8560 → **0.9008**;
  train–test gap 0.0812 → **0.0418** (now within the notebook's 0.05 flag). Per-class F1: Acne 0.7292 (n=44),
  Fungal 0.6667 (n=40), Hyperpigmentation 0.6168 (n=50), Normal Skin 0.9604 (n=697), Skin Cancer 0.8481 (n=75),
  Vitiligo 0.8598 (n=157). Quality gate still prints "BELOW 90 percent" (0.8984 < 0.90).
  **Reading:** accuracy rose only because the test set became 65.6% Normal Skin (the easiest class, F1 0.9604);
  macro-F1 — the honest headline on this imbalanced set — fell 4.6 points, driven by the shrunken hard-class
  test samples (Fungal n=40, Hyperpigmentation n=50, Acne n=44). The corrected numbers must not be compared
  against the original 0.8555/0.8262 as "better/worse" without stating the test set changed (n=533 → n=1,063,
  different composition).
- **Demo (cell 31):** **3 of 3 correct** (was 2 of 3; different test draw — Acne, Normal Skin, Normal Skin).
- **Warnings (stderr):** the cell-19 `set_ticklabels` warning is **gone** (Fix 3 worked). Two `UserWarning`s now
  appear that were invisible in the original run because those code paths loaded caches: cells 17 and 23,
  skimage `local_binary_pattern` on floating-point images (the warning REPORT §5.2 attributes to the published
  run). They do not affect the numbers.
- **Inline images / PNG files:** 0 inline images (Agg backend, as in §1); all 8 PNGs regenerated in
  `reexec_corr/` (e.g. `fig_rgb_means.png` md5 `35e8571df11d21089b91f0ed31c975ed`, `fig_confusion.png`
  `70ec1b72f2da6307e6fe52b5d7bb6b35`). `features.csv` in the scratch dir: (7763, 30), 0 NaN, file order = splits order.
- **Post-run original-file md5 verification:** all 7 files in `pre_run_md5.txt` OK after every run (original,
  corrected v1/v2/v3). The notebook writes no `results_summary.csv`; the `/tmp` backup copy was lost in the VM
  restart, but the authoritative `pre_run_md5.txt` record still verifies `results_summary.csv` byte-identical.

## 5. Evidence — the cell-12 bug, quantified

Full-set cross-check: `features.csv` (cell 23, correct per-image indexing) grouped by class vs `rgb_df.csv`
(cell 12, buggy indexing). Values are means of per-image channel statistics.

| Class | True R_mean | Reported R_mean | ΔR | True G_mean | Reported G_mean | ΔG | True B_mean | Reported B_mean | ΔB |
|---|---|---|---|---|---|---|---|---|---|
| Acne | 117.3 | 64.0 | −53.3 | 92.5 | 64.8 | −27.7 | 75.4 | 65.8 | −9.6 |
| Fungal Infection | 146.4 | 101.6 | −44.8 | 109.9 | 103.0 | −6.9 | 97.9 | 104.3 | +6.4 |
| Hyperpigmentation | 152.0 | 89.9 | −62.1 | 114.5 | 89.4 | −25.1 | 96.1 | 93.1 | −3.0 |
| Normal Skin | 117.7 | 62.5 | −55.2 | 101.5 | 72.8 | −28.7 | 93.5 | 80.7 | −12.8 |
| Skin Cancer / Lesions | 183.3 | 118.9 | −64.4 | 147.3 | 124.0 | −23.3 | 132.6 | 129.8 | −2.8 |
| Vitiligo | 148.9 | 81.8 | −67.1 | 117.4 | 94.2 | −23.2 | 100.8 | 104.4 | +3.6 |

Direct check (Acne, first 50 images): buggy `stack[:,:,0/1/2].mean()` = 50.4 / 51.4 / 52.6;
correct `stack[:,:,:,0/1/2].mean()` = 116.3 / 90.5 / 69.3. Buggy stds 44.5/44.7/44.8 vs correct 72.5/55.6/44.5.
(Note: the pooled-stack statistic the corrected cell 12 computes differs slightly from the mean-of-per-image values
above, but the direct check proves the indexing error and its scale; the corrected run's `rgb_df.csv` is the
authoritative corrected table.)

## 6. Evidence — the cell-9 enumeration gap, quantified

| Quantity | Notebook (chunking, skip >200) | Brute force (exact) | Missed |
|---|---|---|---|
| Hamming ≤ 4 pairs, all files | 13,867 | 107,885 | 94,018 (87.1%) |
| Hamming 0 pairs | 1,151 | 8,272 | 7,121 (86.1%) |
| Hamming 1 / 2 / 3 / 4 | 1,428 / 2,478 / 3,708 / 5,102 | 12,443 / 20,098 / 28,089 / 38,983 | 11,015 / 17,620 / 24,381 / 33,881 |
| Within-class pairs | 12,445 | 101,959 | 89,514 |
| Cross-class pairs | 1,422 | 5,926 | 4,504 |
| Pairs among kept files | (stored graph: 0 span splits by construction) | 57,813, of which **11,737 span splits** (train–test 6,146; train–val 5,175; val–test 416) | — |
| True-rule removal (distinct files) | 1,436 | 2,028 | 592 kept files would be removed |
| Residual identical-aHash extras in kept set | 220 files (61 groups, 281 files) | — | — |
| Largest true group (kept files) | 392 | 2,451 (all classes, all splits) | — |

Brute-force method: `inventory_ahash.csv` hashes as uint64, chunked XOR + `np.bitwise_count`, all pairs with
Hamming ≤ 4; stored pairs verified to be a subset (0 stored pairs outside the true set). Script output and the
pickled pair list: `working/61/true_near_pairs.pkl`. Bucket analysis: 92 of 2,048 byte-buckets exceed 200 members;
their C(size,2) sum is 17,689,791 of 19,095,775 total candidate checks.

---
*Phase 3 code audit complete. Original notebook and all original files verified byte-identical after every run (see §1/§4).*
