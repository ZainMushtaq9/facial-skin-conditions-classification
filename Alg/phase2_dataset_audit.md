# Phase 2 — Dataset Authenticity & Quality Audit — Project 61: Facial Skin Conditions Classification

- **Date:** 8 Dec 2026 (audit run 7 Dec 2026 ~20:35–21:01 UTC; 8 Dec 01:35–02:01 PKT)
- **Auditor:** Phase 2+3 worker e6e3a8e1 (parent coordinator 0eb536b7)
- **Project folder:** `~/workspace/kaggle-original/61-facial-skin-conditions/`
- **Dataset:** Kaggle `shanmukhadattaboda/facial-skin-conditions-real-image-collection`, Version 2, updated 2026-10-29
- **Method:** independent recomputation from disk with `~/workspace/master-research-audit/working/61/phase2_audit.py`
  (stdlib + PIL + pandas + scikit-learn, run from the project folder; no download — the dataset was already on disk).
  Full numeric output: `working/61/phase2_audit_results.json`. Log: `working/61/phase2_audit.log` (elapsed 1,500.5 s).
- **Verdict: PASS with qualifications.** Every headline count in REPORT.md / the notebook's stored outputs was
  reproduced exactly from disk (see §1). Two qualifications: (a) the "CC0" licence is **not** verifiable — no licence
  is stated on disk or in the fetched Kaggle page text, and the page says original source licences apply (§6);
  (b) the duplicate-grouping method over-merges via transitive chaining (giant groups up to 392 images, §5),
  which explains the 1,436-vs-6 discrepancy with the sibling dataset (§7) and makes the validation split
  cluster-dominated (§5).

## 1. Reproduction summary — every published count verified exactly

| Claim (REPORT.md / notebook stored outputs) | Independent recomputation | Match |
|---|---|---|
| 9,791 images, 6 classes | 9,791 files on disk: Acne 1,457; Fungal Infection 576; Hyperpigmentation 1,077; Normal Skin 2,792; Skin Cancer / Lesions 1,597; Vitiligo 2,292 | ✅ exact |
| All files JPG except Acne JPEG | `.jpg` 8,334; `.jpeg` 1,457 (all Acne) | ✅ exact |
| 0 unreadable images | PIL `verify()` + `convert("RGB")` on all 9,791: 0 failures | ✅ exact |
| All JPEG/RGB | PIL format/mode: JPEG/RGB 9,791/9,791 | ✅ exact |
| File-size table (cell 2) | Recomputed min/median/mean/max and under-5 KB / under-20 KB counts per class — identical to stored output in every cell | ✅ exact |
| Dimension table (cell 4); width 143–5184, height 152–5184 | Recomputed per-class width/height min/median/max and square % — identical; `dims.csv` (9,791 rows) matches recomputed dims on all rows and the file list is identical | ✅ exact |
| Exact MD5 duplicates: 437 groups / 437 extra files; 0 cross-class | Recomputed MD5 for all 9,791 files: `inventory_md5.csv` matches on all 9,791 hashes (0 mismatches); 437 within-class groups, all size 2, 437 extra; 0 MD5 hashes in >1 class | ✅ exact |
| Identical aHash groups: 816 groups / 1,132 extra files | Recomputed 8×8 average hash (same algorithm as notebook cell 8): `inventory_ahash.csv` matches on all 9,791 hashes (0 mismatches); 816 within-class groups, 1,132 extra; largest identical-hash group 115 images | ✅ exact |
| Near-duplicate pairs (Hamming 0–4): 13,867; within 12,445; cross 1,422; by Hamming 0: 1,151, 1: 1,428, 2: 2,478, 3: 3,708, 4: 5,102 | Re-ran the notebook's exact chunking pair-enumeration (cell 9, incl. the skip-chunks->200 rule): 13,867 pairs, set-identical to stored `near_duplicates.csv` (0 pairs in either direction missing); same within/cross and per-Hamming counts | ✅ exact |
| Removed 1,436 distinct files; reasons: identical-aHash 866, cross-class near-dup 560, exact MD5 437 (1,863 file+reason rows) | Re-applied cell-10 removal rule to recomputed MD5 + near pairs: 1,436 distinct files, same reason counts, 1,863 rows; removed set AND file+reason rows exactly equal to stored `removed_files.csv` | ✅ exact |
| Kept 8,355; per-class removed Acne 123, Fungal 117, Hyperpigmentation 192, Normal 572, Skin Cancer 188, Vitiligo 244 | Same from recomputed removal set | ✅ exact |
| Duplicate groups 6,450; split train 6,968 / val 854 / test 533 | Rebuilt Union-Find groups from recomputed near pairs (kept files only) and re-ran the two-stage GroupShuffleSplit (seed 42): 6,450 groups; split assignment identical to stored `splits.csv` on all 8,355 rows (0 mismatches); group column identical | ✅ exact |
| No group spans splits | Stored `splits.csv`: 0 of 6,450 groups appear in more than one split | ✅ exact |
| `features.csv` 8,355 × 30, file order = splits order | Verified: shape (8355, 30), 0 NaN values, file and split columns identical to `splits.csv` | ✅ exact |
| Zip archive matches disk | `data_raw/facial-skin-conditions-real-image-collection.zip`: 9,791 entries, names identical to disk (0 in either direction missing), extensions `.jpeg` 1,457 / `.jpg` 8,334; zip bytes 3,041,400,615; uncompressed 3,184,364,503 B. `data/` 3.0 GB on disk; `data_raw/` 5.7 GB (zip + part0–part3 store the same archive twice) | ✅ exact |

Evidence commands (all run from the project folder; script `working/61/phase2_audit.py`):
`find data -type f | wc -l` → 9791; `md5sum` recompute vs `inventory_md5.csv` → 0 mismatches;
aHash recompute vs `inventory_ahash.csv` → 0 mismatches; near-pair re-enumeration vs `near_duplicates.csv` →
set-equal; removal-rule replay vs `removed_files.csv` → set- and row-equal; GroupShuffleSplit replay vs `splits.csv` →
0 assignment mismatches; `python -c zipfile` listing vs disk → 0 differences.

## 2. Source, organisation, and provenance

- **Source:** Kaggle dataset `shanmukhadattaboda/facial-skin-conditions-real-image-collection`, Version 2,
  updated 2026-10-29 (confirmed on the dataset page text, fetched 8 Dec 2026; page crawled 2026-12-05).
  The page's own composition table matches disk exactly (1,457 / 576 / 1,077 / 2,792 / 1,597 / 2,292 = 9,791).
- **Organisation on disk:** folder-only labelling, no metadata file, no per-image source manifest, no patient IDs:
  `data/Face_Skin_datset/{Acne, Fungal_infection, Hyper_Pigmentation, Normal_Skin, Skin_cancer, Vitiligo}/`.
  Folder name is misspelt `Face_Skin_datset` in the archive itself (verified in the zip listing).
- **Upstream sources (per the Kaggle page, not verified image-by-image):** Acne — ACNE04 (Hugging Face);
  Vitiligo — Figshare 15067257, Mendeley wbvnkmbxbf; Hyperpigmentation — MEMI-DS (Figshare), Roboflow melasma;
  Fungal Infection — Harvard Dataverse 10.7910/DVN/W7OUZM, Google SCIN; Skin Lesions — ISIC Archive,
  Hospital Italiano de Buenos Aires 2019–2022; Normal Skin — Kaggle oily/dry/normal skin-types dataset.
  No image-level source attribution exists in the download, so no per-image provenance check is possible.
- **Label quality:** labels are folder-derived only. The dataset page itself warns: "Class labels, image authenticity,
  source provenance, and duplicate status are subject to further verification", "labels … are not verified",
  "Not every skin lesion is malignant. Individual diagnoses must be verified against the original metadata",
  "Skin type and absence of disease are different concepts" (Normal Skin class), and patient independence cannot
  be guaranteed ("Patient identifiers are unavailable"). No label-verification step exists in the notebook, and none
  was possible in this audit (no ground-truth source on disk). **Label correctness is unverified — recorded as a
  limitation, not assumed.**
- **Authenticity signals:** all 9,791 files decode as genuine JPEGs (PIL format JPEG, mode RGB); no file is a
  renamed non-image, a zero-byte file, or a truncated/corrupt image (0 unreadable). File sizes and dimensions vary
  enormously by class (Acne median 1,619.3 KB, 3112×3456 median; Normal Skin median 42.1 KB, all exactly 640×640),
  consistent with a multi-source merge rather than a single controlled collection — exactly as the page describes.

## 3. Class distribution and imbalance

| Class | Original | Share | Removed | Kept | Kept share |
|---|---|---|---|---|---|
| Acne | 1,457 | 14.88% | 123 (8.4%) | 1,334 | 15.97% |
| Fungal Infection | 576 | 5.88% | 117 (20.3%) | 459 | 5.49% |
| Hyperpigmentation | 1,077 | 11.00% | 192 (17.8%) | 885 | 10.59% |
| Normal Skin | 2,792 | 28.52% | 572 (20.5%) | 2,220 | 26.57% |
| Skin Cancer / Lesions | 1,597 | 16.31% | 188 (11.8%) | 1,409 | 16.86% |
| Vitiligo | 2,292 | 23.41% | 244 (10.6%) | 2,048 | 24.51% |
| **Total** | **9,791** | — | **1,436 (14.7%)** | **8,355** | — |

- Imbalance (kept set): largest/smallest = 2,220 / 459 = **4.84×** (original set 4.85×) — removal barely changed
  the balance. Fungal Infection is the smallest class in every split (train 397, val 33, **test 29** — one test image
  is 3.4 points of recall for that class).
- Split crosstab (stored `splits.csv`, re-verified): Acne 897/367/70, Fungal 397/33/29, Hyperpigmentation 748/74/63,
  Normal Skin 1,943/133/144, Skin Cancer 1,240/78/91, Vitiligo 1,743/169/136 (train/val/test).
  Note the uneven val/test shares per class (e.g. Acne val 367 vs test 70) — a consequence of whole-group assignment
  of the giant groups (§5), not of stratification failure: GroupShuffleSplit does not stratify.

## 4. Duplicates and label conflicts

- **Exact duplicates (MD5):** 437 extra files, all in within-class pairs of size 2 (max group size 2), 0 cross-class
  MD5 collisions. Every exact duplicate is a byte-identical copy inside the same class folder.
- **Identical average-hash groups:** 816 within-class groups, 1,132 extra files; largest single group 115 images
  (same 8×8 hash — visually near-identical at thumbnail scale, not necessarily byte-identical).
- **Near-duplicate pairs (Hamming 0–4):** 13,867 pairs — 12,445 within-class, **1,422 cross-class**.
  Per-Hamming: 0: 1,151; 1: 1,428; 2: 2,478; 3: 3,708; 4: 5,102.
- **Label conflicts:** 0 exact (no MD5 hash in two classes) but **1,422 near-duplicate pairs carry different class
  labels** — near-identical images labelled differently. Distinct files involved: 713 as `file_a`, 560 as `file_b`.
  The removal rule deletes `file_b` of every cross-class pair, so **0 cross-class near-duplicate pairs survive among
  kept files** (verified: `cross_class_near_pairs_both_kept = 0`), and all 6,450 kept groups are single-class.
  But 455 of the 713 `file_a` files were themselves removed by other rules, i.e. in 455 pairs *both* members were
  deleted and in 967 pairs only `file_b` was deleted — the surviving member's label is the arbitrary one (see §5).
  The 1,422 conflicting pairs are the label-noise ceiling the report already flags; no sampled manual review of them
  was done in this audit (Phase 4 open item 9 stands).
- **Removal-rule detail (cell 10, replayed exactly):** a file is removed if it is (a) unreadable (0 files),
  (b) a non-first member of an MD5 group (437 rows), (c) `file_b` of a cross-class near pair (560 distinct files),
  or (d) `file_b` of a within-class Hamming-0 pair (866 distinct files). 1,863 file+reason rows collapse to 1,436
  distinct files: 1,013 files carry 1 reason, 419 carry 2 reasons, 4 carry 3 reasons.
  Within-class Hamming-0 pairs: 1,145 pairs but only 866 distinct `file_b` (pairs share members).
  Cross-class pairs: 1,422 pairs but only 560 distinct `file_b` (one file can be near-duplicate to many others).
  **Arbitrariness in the rule:** which member survives is decided by row order in `near_duplicates.csv`
  (`file_b` = the later index in the chunk-enumeration order), not by image quality, size, or source — an
  undocumented, effectively arbitrary choice. It does not affect the counts, but it does decide which label survives
  in each conflicting pair.

## 5. Group structure — the over-merging finding (new in this audit)

Union-Find over near-duplicate edges (Hamming ≤ 4, kept files only) gives 6,450 groups, but the size distribution
is extreme:

| Group size | # groups | Images |
|---|---|---|
| 1 (singleton) | 5,992 | 5,992 |
| 2 | 356 | 712 |
| 3 | 66 | 198 |
| 4–9 | 26 | ~130 |
| 10–33 | 6 | 131 |
| 187 | 1 (Skin Cancer) | 187 |
| 294 | 1 (Acne) | 294 |
| 304 | 1 (Acne) | 304 |
| 392 | 1 (Normal Skin) | 392 |

- 10 groups of size ≥ 10 hold **1,318 kept images (15.8% of the clean set)**. The four largest groups are
  single-class: Normal Skin 392, Acne 304, Acne 294, Skin Cancer 187.
- **Interpretation:** a 392-image "duplicate group" of Normal Skin photos is not 392 copies of one photo — it is
  transitive chaining through Hamming ≤ 4 links on 8×8 average hashes. Downscaling every image to 8×8 greyscale
  and thresholding at the mean discards almost all detail; visually similar but distinct images (e.g. 640×640
  centred-face photos, or high-resolution Acne photos of different people with similar framing/lighting) chain
  together through intermediate images. The notebook never inspects group members, so the chaining was invisible.
- **Consequences:**
  1. The split is still leak-free by construction (0 groups span splits), and is in fact *over*-conservative:
     distinct images were confined together, which can only make the test set harder, not leakier.
  2. The validation split is cluster-dominated: the Acne 304-group sits wholly in **val** (304 of 854 val images,
     35.6% of the validation set), while the Acne 294-group sits wholly in train. Val accuracy is therefore heavily
     weighted by one near-homogeneous Acne cluster. Test contains **0 images from groups of size ≥ 10** — the test
     set is the least cluster-affected split, which strengthens the headline test numbers.
  3. The same chaining inflates the removal count: files deleted as `file_b` of a Hamming-0 pair are genuine
     identical-hash matches, but the 1,436 total also sweeps in files whose only offence is membership in a chained
     cluster (via cross-class pairs at Hamming ≤ 4). The audit cannot say how many of the 1,436 are true copies
     vs distinct images — that needs visual inspection of a sample of removed files (recommended Phase 12 task).
- **No group is multi-class** (0 of 6,450) — a direct consequence of deleting `file_b` of every cross-class pair.

## 6. Licence and permitted use — CC0 NOT verified (finding)

- **On disk:** no licence file, no README, no metadata file exists in `data/`, in the zip (9,791 entries, all images),
  or anywhere in the project folder. Nothing on disk states a licence.
- **Kaggle page text (fetched 8 Dec 2026, crawled 2026-12-05):** the retrieved page text contains **no licence
  statement at all** — no "CC0", no licence field. (Caveat: the text fetch may omit a Kaggle metadata sidebar; the
  licence badge, if one exists on the live page, was not visible in the retrieved text.)
- **What the page does say:** "Original creators retain their applicable rights, and users should consult each
  source's license and citation requirements"; "Use the dataset for educational and research purposes only, subject
  to the conditions imposed by each original data provider"; "Redistribution rights, image-level attribution,
  consent-related restrictions, and applicable licenses must be checked before any public release or downstream
  redistribution." The sibling dataset's page likewise warns that original source licences apply.
- **Conclusion:** REPORT.md §6's "CC0" (and novelty_survey.md line 8, "License: CC0-1.0 (Kaggle page)") is
  **unverified and, as a blanket claim over a multi-source merge, contradicted by the page's own text** — the
  upstream sources include ISIC, SCIN, ACNE04, Figshare/Mendeley and Roboflow material whose licences differ and
  are not all CC0. The correct statement is: *licence unestablished; Kaggle uploader label (if CC0) does not
  override the original providers' terms; research/educational use only; not for clinical use; redistribution
  requires per-source checks.* This matches Phase 4 banned-claim #9. The final paper must not state "CC0" as a
  verified fact; it must be corrected in Phase 12 / Phase 22 (or the licence confirmed from the Kaggle API/dataset
  metadata by a live-browser read — recorded here as an open item, not assumed).
- **Research-use limits (verified from the page):** academic research / education / experimentation only; explicitly
  "not intended for medical diagnosis, treatment decisions, or deployment in a clinical setting"; "not a clinically
  validated diagnostic dataset". The notebook/report's "research only, NOT clinical diagnosis" framing is consistent
  with the page.

## 7. The 1,436-vs-6 discrepancy — reconciliation (Phase 4 open item 2, answered from the data)

Phase 4 found the curator's sibling dataset ("Facial Dermatology Image Dataset", same 9,791 source images)
quarantines only **6** images and keeps 9,785 eligible, with 7,428 similarity groups — vs Project 61's **1,436**
removed, 8,355 kept, 6,450 groups. The data now explain the gap; it is method + philosophy, not an error in
either count:

1. **Delete vs confine (the largest factor).** Project 61 *deletes* one member of every duplicate/near-duplicate
   pair (1,436 files). The sibling *keeps* near-duplicates and confines each similarity group to a single split,
   deleting only 6 images with irreconcilable cross-class label conflicts. The 437 exact-MD5 extra files alone
   illustrate it: Project 61 deletes all 437; the sibling keeps them (confined to one split), so they never appear
   in its removal count.
2. **Different similarity tests.** Project 61: 8×8 average hash, Hamming ≤ 4, transitive Union-Find chaining, no
   second gate — a wide net that chain-merges up to 392 images (§5). Sibling (per Phase 4): 64-bit pHash Hamming ≤ 5
   *plus* ResNet-50 embedding cosine ≥ 0.90, in 4 orientations — the embedding gate rejects pairs that merely share
   a coarse average hash, so its groups are smaller and more numerous (7,428 groups on 9,785 images vs 6,450 on
   8,355 kept — i.e. the sibling's mean group size is ~1.32 vs Project 61's ~1.30 on the kept set, but on
   incomparable bases because Project 61 deleted 1,436 files first).
3. **Different thresholds for "conflict".** Project 61 removes `file_b` of *every* cross-class near pair (560 files
   from 1,422 pairs); the sibling quarantines only 6 images — presumably only pairs where the conflict could not be
   resolved by grouping. Project 61's rule treats every cross-class near pair as a deletion trigger.
4. **Net effect on the benchmark:** Project 61's clean set (8,355) is a *subset* of the sibling's eligible set
   (9,785) in spirit — stricter, with 1,430 fewer images — and its split is leak-free under its own (wider)
   grouping. Neither audit is shown "correct": the sibling's is more conservative about deleting data, Project 61's
   is more conservative about leakage. The final paper must state the removal philosophy explicitly and must not
   present 1,436 as the count of "true duplicates" — a substantial share are distinct images caught by a coarse
   hash and transitive chaining. A direct overlap comparison of the two groupings (which of the 1,436 removed files
   the sibling quarantined or grouped) was not possible here: the sibling's per-file grouping is not on disk.
   Recorded as a Phase 12 task.

## 8. Other quality observations

- **Outliers / suspicious files:** 9 Skin Cancer files under 5 KB (min 3.5 KB) and 288 files under 20 KB overall
  (Fungal 130, Skin Cancer 64, Acne 42, Normal 34, Hyperpigmentation 16, Vitiligo 2). All 9,791 decode cleanly,
  so none was excluded; the notebook flags them only as "inspected in the readability check" (cell 2) but performs
  no per-file inspection and no exclusion — acceptable, but the 3.5 KB Skin Cancer file(s) were never individually
  examined. No zero-byte files, no non-image files, no missing files (disk = zip = page = 9,791).
- **Dimension heterogeneity:** Normal Skin is uniformly 640×640 (100% square); Hyperpigmentation 87.9% square at
  640×640 median; Vitiligo 99.3% square; Acne is high-resolution (median 3112×3456, max 5184×3456); Skin Cancer
  spans 162–4128 px wide. All features are computed on 64×64 downscales, so resolution heterogeneity is neutralised
  for the model but remains a source-confound signal (a classifier could partly learn "source" from resolution
  artefacts — noted, not measured).
- **No missing values:** the dataset is images only; there are no tabular fields to be missing. `features.csv`
  (the derived table) has 0 NaN in 8,355 × 30.
- **Bias / coverage:** no demographic, skin-tone, age, sex, or acquisition metadata exists, so no subgroup or
  fairness analysis is possible from the data as supplied. The page notes demographic coverage is unestablished.
  The Normal Skin class is drawn from a skin-*type* dataset (oily/dry/normal), i.e. "absence of disease" is not
  established for those images — a label-semantics risk the page itself flags.
- **Sampling:** no sampling was applied; the notebook uses the full collection as downloaded. The download itself
  (5 Dec 2026, `download.log`) fetched the Kaggle bundle (archive.zip, 2,676 MB expected) in parts and reassembled
  it; the zip on disk is byte-complete (9,791 entries, sizes match the page's per-class counts).

## 9. Findings register (Phase 2)

| # | Severity | Finding | Evidence |
|---|---|---|---|
| P2-1 | **Major** | "CC0" licence unverified; page text states no licence and says original providers' terms apply. REPORT.md §6 / novelty_survey.md state CC0 as fact. Must be corrected or confirmed from Kaggle metadata. | §6; fetched Kaggle page text 8 Dec 2026 (no licence field); no licence file in zip/disk |
| P2-2 | **Major** | aHash transitive chaining over-merges: giant groups (392 / 304 / 294 / 187 images) are almost certainly distinct images, not copies. Removal count 1,436 and "duplicate" framing overstate true duplication; val split is 35.6% one Acne cluster. | §5; `phase2_audit_results.json` group_size_dist; splits.csv group crosstab |
| P2-3 | **Minor** | Removal rule's survivor choice is arbitrary (row order in `near_duplicates.csv`), undocumented; decides which label survives in each of the 1,422 conflicting pairs. | §4; cell 10 code |
| P2-4 | **Minor** | 9 Skin Cancer files under 5 KB (min 3.5 KB) flagged but never individually inspected or dispositioned. | §8; sizes_kb |
| P2-5 | **Minor** | No label verification possible or performed; 1,422 cross-class near-duplicate pairs cap achievable accuracy; no sampled manual review done. | §4; Phase 4 open item 9 (stands) |
| P2-6 | **Info** | All headline counts reproduced exactly (see §1 table). No fabrication or arithmetic error found in the dataset audit. | §1 |
| P2-7 | **Info** | 1,436-vs-6 discrepancy reconciled: delete-vs-confine philosophy + wider hash net + no embedding gate (§7). Not an error. | §7 |

## 10. Open items for later phases

1. Confirm or correct the licence from Kaggle dataset metadata/API (live-browser read) — Phase 12/22.
2. Visually inspect a sample of removed files and of giant-group members (are the 392 Normal Skin images distinct?
   how many of the 1,436 are true copies?) — Phase 12.
3. Sampled manual review of the 1,422 cross-class near-duplicate pairs — Phase 4 open item 9 (stands).
4. Note val-split cluster dominance (Acne 304-group = 35.6% of val) in Phase 6/10; consider reporting val metrics
   with and without giant-group members, or a second seed.
5. Direct comparison of Project 61's grouping vs the sibling dataset's grouping, if its per-file data become
   available — Phase 12.

## 11. Postscript — Phase 3 brute-force finding (added 8 Dec 2026)

Phase 3 re-verified the near-duplicate enumeration with an exact brute-force computation (all 9,791²/2 pairs,
NumPy `bitwise_count`) and found the notebook's chunking method — which skips hash-byte buckets with >200 members —
**misses 94,018 of the 107,885 true Hamming ≤ 4 pairs (87.1%)**. The §1 table above therefore records exact
*reproduction* of the notebook's method, not exactness of the method itself: the stored 13,867-pair count is
reproducible to the pair, but it is not the true pair count under the notebook's own threshold. Consequences
(full detail in `phase3_code_audit.md` §6 / C-01): the true-rule removal deletes 2,028 files (not 1,436); 220
identical-hash extra files survive in the "clean" set; and **11,737 true near-duplicate pairs span the
train/val/test splits** (6,146 of them train–test), so the leakage-free-split claim is not established under the
notebook's own Hamming ≤ 4 definition. The corrected notebook fixes the enumeration and reports the corrected
counts (pairs 107,885; kept 7,763; test macro-F1 0.7801 on n=1,063).

---
*Phase 2 complete. All numbers above are recomputed from disk in this audit; stored CSVs were used only as the
comparison target, never as the source of a claimed number.*
