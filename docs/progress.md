# Category 1 progress

Status values: **Pending**, **In progress**, **Done** (only with evidence).

| # | Deliverable | Phase | Status | Evidence |
|---|---|---|---|---|
| 1 | Initialize Git repository and modular project structure | 1 | Done | Structure committed (`df53e93`) |
| 2 | Configure Python 3.11 virtual environment | 1 | Done | `.venv` runs Python 3.11.9 (checked 2026-12-09) |
| 3 | Install and verify dependencies | 1 | Done | `pip check` clean, verification script passed, installed versions match `requirements.lock.txt`, 64 tests passed (2026-12-10) |
| 4 | Download and validate IEEE DataPort dataset | 2 | In progress | HaGRID substitute downloaded and validated (SHA-256 matches Hugging Face). **Pending: supervisor approval** to replace the IEEE DataPort dataset |
| 5 | Document dataset classes, license and distribution | 2 | Done | [dataset.md](dataset.md): classes, distribution and licence for HaGRID; open licence questions listed there |
| 6 | Implement OpenCV webcam capture | 3 | Pending | |
| 7 | Implement MediaPipe hand landmark detection | 3 | Pending | |
| 8 | Implement reusable feature normalization | 3 | Pending | |
| 9 | Preprocess pilot dataset | 3 | Pending | |
| 10 | Train baseline Random Forest classifier | 4 | Pending | |
| 11 | Generate initial evaluation metrics | 4 | Pending | |
| 12 | Initialize Overleaf report and project documentation | 4 | Pending | |

The phase numbers are an interpretation of the four-phase plan, not a stated requirement.

## Phase 2, Task 6: data quality verification (2026-12-10)

Reports: `artifacts/results/quality_summary.json` (counts, class distribution, thresholds, limitations). Rebuild with `python scripts/assess_quality.py`.

| Measure | Before | After (`status = include`) | Retained |
|---|---|---|---|
| Images | 31,833 | 31,832 | 99.997% |
| Hand instances | 38,884 | 38,883 | 99.997% |
| Target gestures | 31,832 | 31,832 | 100% |
| `no_gesture` | 7,052 | 7,051 | 99.986% |
| Participant IDs | 7,973 | 7,972 | 99.987% |
| Split groups | 7,970 | 7,969 | 99.987% |

- Status: 38,883 include, 1 review, 0 exclude. The review sample is a `fist`-folder image labelled `no_gesture`; it is not relabelled.
- 9,327 included hands carry at least one warning flag. All 8,633 hands under 32 px are kept.
- Six reviewed image links join six participant IDs into three pairs (7,973 IDs, 7,970 groups). The held sample is its participant's only image.
- Split by `split_group`, not by participant ID.
- 58 tests passed.

**Working thresholds (engineering choices, not dataset requirements):** extremely small: shorter side under 20 px; small: 20 to under 32 px; narrow or short: width or height under 20 px; possibly clipped: within 1 px of the image edge; elongated: width/height above 2.5 or below 0.4; dark or bright: mean grey below 40 or above 220; box boundary tolerance: 0.00001 of image size.

**Limitations:** participant-independent evaluation cannot be guaranteed, because unidentified overlaps may remain. Blur and label correctness were not assessed. The licence was checked later (see Task 8).

**Private files (not in Git):** the dataset, manifest, reports and `configs/same_person_links.json`. Back up the links file, because the assessment stops without it.

## Phase 2, Task 7: data visualization (2026-12-10)

Rebuild with `python scripts/visualize_dataset.py`. Output: `artifacts/results/visualizations/` (12 figures as 300 DPI PNG, 10 also as PDF, plus `chart_statistics.json`). Not in Git.

- Chart numbers reconcile with `quality_summary.json` (all 7 checks true); sample images use random seed 42.
- 64 tests passed.
- Figures 03 and 04 are photographs of identifiable people. Check the dataset license before putting them in a report.

## Phase 2, Task 8: documentation and final verification (2026-12-10)

- Created [dataset.md](dataset.md) and [phase3_handover.md](phase3_handover.md); updated `README.md`.
- Licence read: custom licence reworked from CC BY-SA 4.0, not Creative Commons. Trained-model status unresolved.
- Rerunning analysis, quality and visualization gave identical manifest, reports and PNG figures. Raw files match the ZIP.
- 64 tests passed.
- **Phase 2 tasks 1-8 are complete. Open: supervisor approval of the dataset.**
