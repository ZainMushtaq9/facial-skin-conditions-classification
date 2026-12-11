# Verification Checklist — Project 61: Facial Skin Conditions Classification (Kaggle, shanmukhadattaboda/facial-skin-conditions-real-image-collection)

- **Project:** 61 — Facial Skin Conditions Classification
- **Phase:** 14 — Final Quality Control (Phases 13/14/15 worker, 8 December 2026)
- **Delivery folder:** `~/workspace/master-research-audit/Project_61_Facial_Skin_Conditions/Alg/`
- **Sources verified against:** `~/workspace/master-research-audit/working/61/final/` (final notebook + executed copy, figures, Phase 22 DOCX/PDF/HTML, REPORT-corrected.md, phase12_verification_log.md, run CSVs) and `~/workspace/master-research-audit/working/61/` (phase audit docs, `pre_run_md5.txt`).
- **Method:** every check below was run programmatically against the Alg/ copies on 8 December 2026 (JSON + Python `tokenize`/`ast` for the notebook; PIL for the PNGs; python-docx and `pdftotext`/`pdfinfo`/`pdfimages` for DOCX/PDF; md5/sha256 for byte-identity; `wc -w` for the report word count, matching the Phase 12 method). No check result below is asserted from memory.

## 1. Per-deliverable QC results

### Deliverable 1 — Final notebook: `61-final.ipynb` — PASS (with the structural note below)

| Check | Result |
|---|---|
| Opens (JSON parse) | PASS — parses cleanly |
| Cell count / types | PASS — 40 cells, all code; **0 markdown cells** |
| Comments (programmatic count) | PASS — **0 comment tokens** (Python `tokenize`, all 40 cells, incl. inline comments); **0 docstring-expression statements** (AST check); 0 source lines containing `#` |
| Execution counts | PASS as shipped — the shipped file is the **unexecuted source**: all 40 execution counts are `null`, 0 stored outputs, 0 error outputs. This is by task design (the task names `61-final.ipynb`); it differs from Projects 58/59, where the shipped notebook was the executed copy. See the execution-evidence row below. |
| Inline images | PASS — **0 inline PNG images** (matplotlib Agg backend, `savefig` + `close()`; figures exist as PNG files). Matches both Phase 3 executed notebooks exactly. |
| Byte-identical to the Phase 12 final notebook | PASS — md5 `d745405788fbf74947125255fff48451`, identical to `working/61/final/61-final.ipynb`; size 77,034 bytes |
| Execution evidence (Phase 12 executed copy, not shipped) | `working/61/final/61-final-executed.ipynb` (118,980 B): execution counts **1–40 sequential, 0 errors**, runtime 2,088 s (7 Dec 2026 22:27–23:02 UTC). Stored outputs contain 0.8984 ×12, 0.7801 ×9, 107885 ×1, 2028 ×1, 7763 ×4. |
| Re-execution in this phase | **NOT performed, by design** — the notebook already passed a full clean-kernel run in Phase 12 (delivered run, 2,088 s, 0 errors; see phase12_verification_log.md §2). A re-execution is not required by the Phase 13/14/15 task and was not repeated here. |

### Deliverable 2 — `Project_61_Final_Report.docx` — PASS

| Check | Result |
|---|---|
| Opens (python-docx) | PASS — 229 paragraphs, 22 tables, 9 inline shapes |
| Sections | PASS — **14/14** present: Title (para 0, "Facial Skin Conditions Classification with Handcrafted Features and a Duplicate-Group-Aware Split on a 6-Class Real-Image Collection"), Abstract, Keywords, 1. Introduction … 10. Conclusion and Future Work, References. (Only 12 carry Heading 1 style — Title and Keywords do not — so the check is by section name, not style count.) |
| Figures embedded | PASS — **9** inline shapes |
| Figure captions | PASS — **9/9** caption paragraphs ("Figure 1" … "Figure 9"); a 10th "Figure 7" regex hit is an in-text reference ("The counts in Figure 7 match this table cell for cell"), not a caption |
| Table captions | PASS — **22/22** caption paragraphs ("Table 1" … "Table 22") |
| References | PASS — **21** reference entries (`[1]` … `[21]`); in-text citations cover exactly [1]–[21] |
| Key numbers | PASS — counts reproduced exactly in the DOCX (paragraphs + tables): 0.8262 ×21, 0.7801 ×16, 0.8555 ×30, 0.8984 ×9, 0.8228 ×7, 107,885 ×5 — identical to the Phase 22 audit-log record |
| Licence placeholder | PASS — "UNESTABLISHED" ×1 ("…Real Image Collection is UNESTABLISHED. No licence is stated on disk, in the archive, or in the retrieved…"); "NOT SUBMITTED" ×1 ("Manuscript status: NOT SUBMITTED") |
| Byte-identical to Phase 22 DOCX | PASS — md5 `12f8bd2d0b6f68363fe309a6858e818a`; size 6,841,035 bytes |

### Deliverable 3 — `Project_61_Final_Report.pdf` — PASS

| Check | Result |
|---|---|
| Pages | PASS — **41 pages** A4 (WeasyPrint 70.0; `pdfinfo` Page size 595.276 × 841.89 pts) |
| Embedded images | PASS — **9 unique embedded images** (`pdfimages -list`: 9 rows of type `image`; the 9 additional `smask` entries are the images' alpha masks, not figures) |
| Sections | PASS — **14/14** present in the extracted text (Abstract, Keywords, "1. Introduction" … "10. Conclusion", References) |
| Figure captions | PASS — **9/9** ("Figure N." matches) |
| Table captions | PASS — **22/22** ("Table N." matches) |
| Key numbers | PASS — 0.8262 ×21, 0.7801 ×16, 0.8555 ×30, 0.8984 ×9, 0.8228 ×7, 107,885 ×5 — **identical counts to the DOCX** |
| DOCX↔PDF agreement | PASS — all six spot-checked numbers present with identical counts in both; the two outputs were built from one content model in `build_paper61.py`, so they cannot drift apart |
| Licence placeholder | PASS — "UNESTABLISHED" ×1 in the extracted text (same title-page notice as the DOCX) |
| Byte-identical to Phase 22 PDF | PASS — md5 `75b0ef7b11167a45d0054428d30494e0`; size 6,568,200 bytes |

**Note on word counts:** the Phase 22 audit-log record is 15,680 words (DOCX text). This phase's python-docx count is 15,702 words (paragraphs + tables, Python `split()`) and `pdftotext` on the PDF gives 16,499 words — both differences are counting/extraction artefacts (whitespace handling; repeated running headers/footers in the PDF extraction), not content differences; the key-number counts above are identical in both outputs.

### Deliverable 4 — `graphs/` (9 PNGs) — PASS

| Figure | Size (bytes) | Dimensions (px) | dpi (PIL) | md5 vs `working/61/final/figures/` | Verdict |
|---|---|---|---|---|---|
| fig_width_height.png | 95,072 | 3600 × 1500 | 299.9994 | identical | PASS |
| fig_rgb_means.png | 135,811 | 3300 × 1500 | 299.9994 | identical | PASS — corrected values (Acne R 117.4, Cancer R 184.9) |
| fig_lab_centres.png | 112,187 | 2400 × 1800 | 299.9994 | identical | PASS |
| fig_texture.png | 366,986 | 3600 × 1500 | 299.9994 | identical | PASS |
| fig_samples.png | 5,710,882 | 2400 × 4200 | 299.9994 | identical | PASS |
| fig_feature_corr.png | 230,726 | 3600 × 3000 | 299.9994 | identical | PASS |
| fig_confusion.png | 199,492 | 2700 × 2100 | 299.9994 | identical | PASS — corrected test, n = 1,063 |
| fig_learning_curve.png | 126,970 | 2700 × 1500 | 299.9994 | identical | PASS — corrected run |
| fig_calibration.png | 122,976 | 2100 × 1800 | 299.9994 | identical | PASS |

**Visual verification (Phase 12, carried over — the bytes in this folder are md5-identical to the Phase 12 verified figures, so the Phase 12 visual verification carries over to these copies):** all 9 visually checked in Phase 12 (§6 of the Phase 12 log): width/height 640 px spike as expected; RGB bars match corrected values; LAB points match the LAB table; texture LBP bin-4 peak and Normal Skin bin-8 spike 0.207; samples 12 real photos, 2 per class, correct labels; feature-corr 27×27 diagonal 1.0; confusion all 36 counts match `s8_confusion.csv`; learning curve matches cell-30 values; calibration bars above the diagonal in 0.6–0.9, matching ECE 0.2267. Three pre-existing cosmetic issues noted (texture edge-panel x-tick overlap; LAB "Skin Cancer / Lesions" vs "Fungal Infection" label overlap; calibration empty bins as dots at 0.0) — inherited from the original plotting code, not data errors. The two Phase 12 caption errors (Fig. 7 first captioned as original test n = 533; Fig. 8 as published run) were fixed before delivery and the delivered captions state the corrected run.

### Deliverable 5 — `phase2_dataset_audit.md` — PASS

Phase 2 record reproduced in full (24,686 B, byte-identical to `working/61/phase2_dataset_audit.md`). Spot-check: 9,791; 8,355; CC0-unverified licence gap; aHash over-merging qualification. PASS.

### Deliverable 6 — `phase3_code_audit.md` — PASS

Phase 3 record reproduced in full (30,641 B, byte-identical). Spot-check: 107,885; C-01; C-02; corrected-notebook verification; re-execution logs. PASS.

### Deliverable 7 — `phase4_novelty.md` — PASS

Phase 4 record reproduced in full (39,720 B, byte-identical). Spot-check: mikedelong listing-level-only verification; narrowed "first" claims; sibling-dataset grouped splits; banned-claims list. PASS.

### Deliverable 8 — `phase5_6_model_validation.md` — PASS

Phases 5+6 record reproduced in full (37,108 B, byte-identical). Spot-check: 0.8555; McNemar p = 0.14; test-used-for-selection FAIL; ~2.3-pt leakage inflation; P56-2 provenance break. PASS.

### Deliverable 9 — `phase7_8_graphs_consistency.md` — PASS

Phases 7+8 record reproduced in full (36,885 B, byte-identical). Spot-check: fig_rgb_means FAIL (C-02); fig_confusion PASS (456/533); 3 Critical / 7 Major / 11 Minor. PASS.

### Deliverable 10 — `phase9_10_domain_robustness.md` — PASS

Phases 9+10 record reproduced in full (55,406 B, byte-identical). Spot-check: 0.8330; 0.7981; calibration missing-from-project (audit-computed only); winner's-curse bound; 23 overreaching sentences. PASS.

### Deliverable 11 — `phase11_reviewer_simulation.md` — PASS

Phase 11 record reproduced in full (80,778 B, byte-identical to `working/61/phase11_reviewer_simulation.md`). All three verdicts present: R1 Major Revision; R2 Reject (invitation to resubmit after validation redesign); R3 Reject as clinical / Major Revision as benchmarking-methods. Counts present: 12 MUST-FIX / 10 SHOULD-FIX / 7 NICE-TO-HAVE / 6 CANNOT-FIX. Target venue Journal of Imaging (MDPI) with Applied Sciences fallback and Scientific Reports stretch, each verified in Phase 11. Simulation disclaimer present (does not guarantee acceptance). PASS.

### Deliverable 12 — `phase12_verification_log.md` — PASS

Phase 12 record reproduced in full (23,434 B, byte-identical to `working/61/final/phase12_verification_log.md`). Spot-check: 2,088 s; 0.8228; MUST-FIX 12/12; SHOULD-FIX 9/10 (S4 not done); P56-2 resolved; calibration discrepancy §10. PASS.

### Deliverable 13 — `REPORT-corrected.md` — PASS

Delivery copy of the Phase 12 corrected report (88,647 B, md5 `462dbd2b0f6e410e86f8e38f67e99585`), byte-identical to `working/61/final/REPORT-corrected.md`. The `working/61/final/` source copy was **not** edited. Checks on the delivered copy: **14,034 words** (`wc -w`, the Phase 12 method — Python `split()` gives 14,271 because it splits on non-breaking spaces that `wc -w` does not; the 14,034 figure is the one Phase 12 recorded); **9 unique figure links** (fig_width_height, fig_rgb_means ×2, fig_lab_centres, fig_texture, fig_samples, fig_feature_corr, fig_confusion, fig_learning_curve, fig_calibration); licence stated as **"licence unestablished" ×4** (case-insensitive; §6, §11 ref 2, §12); headline counts 0.8555 ×31, 0.8262 ×18, 0.8984 ×9, 0.7801 ×14, 0.8228 ×4, 107,885 ×7; no TODO/XXX placeholders. See §2 for the two withdrawn-phrasing occurrences on line 602 (meta-text, not claims). PASS.

### Deliverable 14 — `Verification_Checklist.md` — PASS (this document)

Per-deliverable QC results recorded above with PASS/FAIL; 0-md/0-comments counts (§1, deliverable 1); the line-602 wording note (§2); licence placeholder status (§3); Section 18 status recommendation (§6).

### Deliverable 15 — `README.md` — PASS

Short delivery index: what each file is, headline results with their qualifications, licence placeholder notice (UNESTABLISHED, paper NOT SUBMITTED), how to reproduce (including the unexecuted-source notebook note and the `sha256sum -c` verification command). Headline numbers in the README were checked against the notebook/paper (0.8555, 0.8262, 0.8984, 0.7801, 0.8228, 0.8330, 0.7981, 107,885, 2,028, 7,763, 2,088 s). PASS.

### Deliverable 16 — `SHA256SUMS.txt` — PASS

SHA-256 checksums computed after all files were final, covering every file in `Alg/` except `SHA256SUMS.txt` itself (a file cannot contain its own hash — standard practice, stated in the README). Verification: `cd Alg && sha256sum -c SHA256SUMS.txt` — **all files report OK** (see §5).

## 2. Wording note — withdrawn phrasings on REPORT-corrected.md line 602 (NOT a QC failure)

| Item | Detail |
|---|---|
| **What was found** | The strings "best honest model" (×1) and "most likely" (×1) occur in `REPORT-corrected.md`, both on line 602 — the §12 MUST-FIX disposition list: 'M6 "SVM wins / best honest model" downgraded to "highest point estimate" … M12 ceiling / "most likely" / clinical-framing claims withdrawn.' |
| **Why it is not a failure** | Both occurrences are **meta-text naming the wording that was withdrawn**, not assertions. The report does not claim the SVM is the "best honest model" and does not make a "most likely" claim anywhere; the surrounding sentence documents the downgrade/withdrawal. The narrowed wording ("highest point estimate") is what the report uses in its results sections. |
| **Correction to the Phase 12 record** | The Phase 12 log §7 (M12) states the report was "verified by grep: no … 'best honest model', 'most likely' … remains". That grep statement is imprecise: the two strings do remain, once each, in the §12 disposition list quoted above. The substance of M12 (the claims themselves are withdrawn from the report's results narrative) holds; only the grep claim overstates it. Recorded here so the audit log is accurate. |
| **What was NOT changed** | Nothing. The Alg/ copy is byte-identical to the Phase 12 source (md5 `462dbd2b0f6e410e86f8e38f67e99585`), and the line-602 text is the Phase 12 record of its own fixes. No edit was made to remove the occurrences, because they are accurate meta-text. |

## 3. Licence placeholder status — PAPER NOT SUBMITTABLE

- The dataset's licence is **UNESTABLISHED — NOT CC0**. No licence is stated on disk, in the archive, or in the retrieved Kaggle dataset page text; the page states that original creators retain their applicable rights and redistribution rights must be checked before any public release. The original REPORT.md §6 claim of "CC0" was unverified and has been corrected to "licence unestablished" in the corrected report (§6, §11 ref 2, §12 — 4 occurrences) and to "UNESTABLISHED" in the paper (title-page notice, 1 occurrence each in DOCX and PDF).
- **No licence or attribution was invented and nothing was silently omitted.** The user/coordinator ruling is still pending. **The paper is NOT SUBMITTED and is not submittable until the licence is confirmed.** This is a publication blocker, not a formatting issue, and it is the principal reason the Section 18 status is not VERIFIED (see §6).
- Authorship/affiliation were not specified in the Phase 22 task: the paper's author line names the project owner (Muhammad Zain Mushtaq); affiliation, corresponding-author contact and funding statements are left blank for the author to supply ("[to be supplied by the author]"), not invented.

## 4. QC failures — NONE

**Nothing failed QC in this phase.** All 16 deliverables passed every check in §1. No file was re-done, no number was altered to pass a check, and no check was waived.

Known non-failures recorded for completeness (all previously disclosed, none blocking):

- The shipped notebook is the **unexecuted source** (`61-final.ipynb`, all execution counts null, 0 stored outputs), unlike Projects 58/59 where the shipped notebook was the executed copy. Not a QC failure — the task names `61-final.ipynb` as the deliverable, and the execution evidence (Phase 12 executed copy, counts 1–40, 0 errors, 2,088 s) is recorded in §1 and the README. A reader who wants stored outputs should open `working/61/final/61-final-executed.ipynb`.
- S4 (deep-learning comparator + uncleaned-random-split re-run) was **not done** in Phase 12 — no torch / pretrained weights on the machine — and is carried as CANNOT-FIX, disclosed in REPORT §10 and the paper §8. Not a QC failure — a scoped impossibility, recorded in the Phase 12 log §9.
- The **calibration-variant discrepancy** (project `CalibratedClassifierCV` ECE 0.2267 vs audit libsvm Platt ECE 0.0351) is open, investigated and reported in both the report and the paper, not hidden. Not a QC failure — a disclosed open item.
- **Same-person leakage is unmeasurable** from the data (no patient IDs); the duplicate-group-aware split controls image-level near-duplicates only. Disclosed in the report/paper limitations. Not a QC failure.
- The **README edits recorded in Phase 12** (M1 heading + "How to run" note, REPORT §12) were **not yet applied** to the original README — originals are never modified, and the edits exist only as a record. The Alg/ README in this folder is a new delivery document, not the edited original. Not a QC failure.
- DOCX word count via python-docx (15,702) vs the Phase 22 record (15,680) and PDF `pdftotext` word count (16,499) — counting/extraction artefacts only; key-number counts are identical in both outputs. Not a QC failure.
- REPORT word count via Python `split()` (14,271) vs `wc -w` (14,034) — non-breaking-space handling; the Phase 12 figure (14,034, `wc -w`) is used. Not a QC failure.
- The Phase 12 log's grep claim about withdrawn phrasing is imprecise in one narrow respect (§2). The report's substance is unaffected. Not a QC failure.
- DOCX "Figure 7" appears as a 10th "Figure N" regex hit — it is an in-text reference, not a caption; the 9 figure captions are all present. Not a QC failure.
- Figure cosmetics inherited from the original plotting code (texture edge-panel x-tick overlap; LAB label overlap; calibration empty-bin dots) — pre-existing, not data errors, noted in Phase 12 §6/§10. Not a QC failure.

## 5. Checksums and ZIP verification

- `SHA256SUMS.txt` was computed after all files in `Alg/` were final (including this checklist), covering every file in `Alg/` except itself. Re-verification with `sha256sum -c SHA256SUMS.txt` from inside `Alg/`: **all files OK**.
- ZIP (Phase 15): `~/workspace/master-research-audit/Project_61_Facial_Skin_Conditions.zip` contains the complete `Project_61_Facial_Skin_Conditions/` folder (extracts to `Project_61_Facial_Skin_Conditions/Alg/...`). The ZIP was built fresh (never appended), extracted to a temp dir and verified: all 16 deliverables + the 9 graphs present, unique entries, `testzip` OK, and `sha256sum -c SHA256SUMS.txt` re-verified **all OK** inside the extracted copy. ZIP size and SHA-256 are recorded in the Phase 15 report to the parent agent and in the audit log (they are not repeated here because this checklist is itself inside the ZIP and cannot contain the ZIP's hash of itself — the ZIP hash is in the delivery report).
- Originals untouched: nothing under `~/workspace/kaggle-original/61-facial-skin-conditions/` was edited, overwritten, or deleted in Phases 13–15 (no notebook execution was performed in this phase, so no `results_summary.csv` side effect could occur). Re-verified after this phase's work: `md5sum -c working/61/pre_run_md5.txt` — **7/7 OK**. Nothing was submitted to or modified on Kaggle or GitHub.

## 6. Section 18 status recommendation — VERIFIED WITH LIMITATIONS (PROPOSED)

**Proposed label: VERIFIED WITH LIMITATIONS** (from the allowed set: VERIFIED, VERIFIED WITH LIMITATIONS, NEEDS CORRECTION, NOT VERIFIED, BLOCKED). Proposed by the Phases 13/14/15 worker; the coordinator/parent confirms the final label.

**Justification.** The work itself is verified to the full extent the audit program can verify it:

- The final notebook (40 code cells, 0 markdown, 0 comments, 0 docstrings) executes clean from a clean kernel (Phase 12, 2,088 s, 0 errors) and the shipped source file is byte-identical to the Phase 12 final notebook.
- Every headline number reproduces exactly (Phase 3 clean-kernel re-execution, 0 deltas on the original split; Phase 5+6 independent refits, 0.0000 deltas; Phase 12 headline reproduction table, every row matched; Phase 22 DOCX↔PDF key-number cross-check, 0 missing).
- All 12 MUST-FIX and 9/10 SHOULD-FIX reviewer items were implemented; the one unimplemented SHOULD-FIX item (S4, deep-learning comparator) is impossible on this machine, not skipped, and is disclosed as CANNOT-FIX.
- The S1+S2 redesign R2 conditioned its Reject on was executed, not merely promised (nested group-aware CV + locked holdout, holdout macro-F1 mean 0.8228).

**Why not VERIFIED:** five limitations prevent an unqualified label, and marking VERIFIED just because the notebook executes would misrepresent them:

1. **Licence blocker (open).** The dataset licence is unestablished (NOT CC0); the package carries only a placeholder, pending the user's ruling. The paper is not submittable until ruled. A package that cannot be published as-is is not unqualifiedly verified.
2. **No deep-learning comparator (S4).** The 0.971 mikedelong figure stays an inference (listing-level verification only); no DL model was ever run on this dataset in this program.
3. **Calibration-variant discrepancy (open).** Project `CalibratedClassifierCV` ECE 0.2267 vs audit libsvm Platt ECE 0.0351 — investigated, reported, unresolved.
4. **Same-person leakage unmeasurable.** No patient IDs exist in the data; the group-aware split controls image-level near-duplicates only.
5. **README edits not yet applied.** The M1 heading + "How to run" edits recorded in Phase 12 §12 exist only as a record; the original README is unmodified by design.

**Why not a lower label:** NEEDS CORRECTION would require an uncorrected defect in the deliverables — there is none (the one wording note, §2, is accurate meta-text, not a defect). NOT VERIFIED / BLOCKED would misrepresent a package whose numbers, code, figures, and paper all pass QC; the licence item blocks *submission*, not verification of the work. VERIFIED WITH LIMITATIONS is the honest label: the audit is complete, the numbers are verified, and the limitations that remain are disclosed, not hidden.
