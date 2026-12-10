# Category 1 progress

Status values: **Pending**, **In progress**, **Done** (only with evidence).

| # | Deliverable | Phase | Status | Evidence |
|---|---|---|---|---|
| 1 | Initialize Git repository and modular project structure | 1 | In progress | Repository exists (commit `efd38e1`); structure created, not yet committed |
| 2 | Configure Python 3.11 virtual environment | 1 | Done | `.venv` runs Python 3.11.9 (checked 2026-12-09) |
| 3 | Install and verify dependencies | 1 | In progress | Pinned versions installed, `pip check` clean; editable install done; 37 tests passed (owner run, 2026-12-09) |
| 4 | Download and validate IEEE DataPort dataset | 2 | In progress | HaGRID Sample 30K (Hugging Face, not IEEE DataPort): 1,009,688,861 bytes, CRC check clean, SHA-256 `575efb79315ee0de1415bbbacb0ded975ad156cb7c43b1538f27a91c29134861`; extracted to `data/raw/hagrid/`, all 31,852 files match archive CRCs |
| 5 | Document dataset classes, license and distribution | 2 | Pending | |
| 6 | Implement OpenCV webcam capture | 3 | Pending | |
| 7 | Implement MediaPipe hand landmark detection | 3 | Pending | |
| 8 | Implement reusable feature normalization | 3 | Pending | |
| 9 | Preprocess pilot dataset | 3 | Pending | |
| 10 | Train baseline Random Forest classifier | 4 | Pending | |
| 11 | Generate initial evaluation metrics | 4 | Pending | |
| 12 | Initialize Overleaf report and project documentation | 4 | Pending | |

The phase numbers are an interpretation of the four-phase plan, not a stated requirement.
