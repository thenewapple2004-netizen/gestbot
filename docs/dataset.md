# Dataset documentation: HaGRID Sample 30K (384p)

Last verified: 2026-12-10. All figures describe the downloaded subset unless marked "reported by the source".

**Approval status:** the project plan named an IEEE DataPort dataset. HaGRID is a proposed alternative and **supervisor approval is pending**.

## 1. Source and attribution

| Item | Value |
|---|---|
| Original dataset | HaGRID (HAnd Gesture Recognition Image Dataset), version 1 |
| Original repository | <https://github.com/hukenovs/hagrid> (version 1 is on branch `Hagrid_v1`) |
| Authors (WACV paper) | A. Kapitanov, K. Kvanchiani, A. Nagaev, R. Kraynov, A. Makhliarchuk |
| Publication | WACV 2024, pages 4572-4581; preprint [arXiv:2206.08219](https://arxiv.org/abs/2206.08219) |
| Subset used | <https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p> |
| Subset creator | Hugging Face account `cj-mills` (not one of the HaGRID authors) |
| Subset revision | `40b00da827c57b98efb5bc73f5abf49307c713d4`, last modified 2023-07-02 |
| Archive | `hagrid-sample-30k-384p.zip`, 1,009,688,861 bytes |
| SHA-256 | `575efb79315ee0de1415bbbacb0ded975ad156cb7c43b1538f27a91c29134861` (equals the value Hugging Face publishes) |

The subset is not labelled with a HaGRID version. It is identified as version 1 because its card quotes version 1's size and image count and its 18 classes, and its 509,323 annotation records equal version 1's reported train/validation image count. The card says images were downscaled to 384p. It does not say how they were selected.

Reported by the source for the full version 1 dataset: 716 GB, 552,992 images at 1920×1080, 34,730 persons aged 18 to 65, mostly indoor, gesture distance 0.5 to 4 m, split 92% train / 8% test by `user_id`.

### BibTeX

```bibtex
@InProceedings{Kapitanov_2024_WACV,
  author    = {Kapitanov, Alexander and Kvanchiani, Karina and Nagaev, Alexander and Kraynov, Roman and Makhliarchuk, Andrei},
  title     = {HaGRID -- HAnd Gesture Recognition Image Dataset},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  month     = {January},
  year      = {2024},
  pages     = {4572-4581}
}

@misc{cjmills_hagrid_sample_30k_384p,
  author       = {{cj-mills}},
  title        = {{HaGRID Sample 30k 384p}},
  year         = {2023},
  howpublished = {Hugging Face dataset},
  url          = {https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p},
  note         = {Revision 40b00da827c57b98efb5bc73f5abf49307c713d4; subset of HaGRID v1}
}
```

## 2. Licence

The applicable text is the [HaGRID licence](https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf), titled "Public license with attribution and conditions reserved". The file on `master` and on `Hagrid_v1` is identical (SHA-256 `14f4845e…134d22`) and has one revision, dated 2022-06-15.

**It is not a Creative Commons licence.** Its own footnote says: "This license is not a Creative Commons license. The text of this license is a reworking of a Creative Commons Corporation (Attribution-ShareAlike 4.0) license". The Hugging Face card tags the subset `cc-by-sa-4.0`. We follow the original licence, because the subset creator is not the licensor.

This is a reading by the project team, not legal advice.

| Topic | What the licence text says |
|---|---|
| Permitted use | Worldwide, royalty-free, non-exclusive: reproduce and make available the material, and create and provide Adapted Material (§2(a)(1)) |
| Academic or commercial limits | No non-commercial or research-only clause was found. This does not mean use is unrestricted: the conditions below apply |
| Attribution (§3(a)) | When you "submit" the material: keep creator information, copyright, licence and warranty notices and a link; state changes; link the licence |
| ShareAlike (§3(b)) | Adapted Material you submit must carry a licence with the same elements, a later version, or a BY-SA-compatible licence |
| Photographs of people (§2(b)(1)) | **Privacy, publicity and portrayal rights are not granted** |
| Databases (§4) | Extraction and reuse are allowed; a database containing substantially all the content counts as Adapted Material |
| Warranty (§5) | Provided "as is" |
| Termination (§6) | Rights end on breach; restored if corrected within 30 days |

### Unresolved

- **Trained models and extracted landmarks:** the licence does not mention models. Whether a model or a landmark table is Adapted Material is not settled by this text.
- **Meaning of "submit":** conditions are triggered by this word, which the licence does not define. Treat any publication or sharing as covered.
- **Consent of the people shown:** not verified.

### Our working rules (project choice)

- Do not publish or commit images, annotations, manifests or participant identifiers.
- Do not put sample photographs (figures 03 and 04) in a report or slides without supervisor agreement. If used, attribute, say they were downscaled and annotated, link the licence, and consider blurring faces.
- Ask the supervisor or the authors before releasing a trained model or derived features.

Suggested attribution: "Images from HaGRID v1 (Kapitanov et al., WACV 2024), via the cj-mills 384p sample, under the HaGRID public licence (link). Bounding boxes and labels drawn by us."

## 3. Why this subset

- **HaGRID (project rationale):** 18 hand gestures, per-hand boxes and labels, participant identifiers, and indoor scenes at varying distances.
- **30K, 384p:** about 1 GB against 716 GB for the full set, within the 5 GB limit and manageable on an 11th-generation Core i5 with 16 GB RAM and no GPU.
- **Cost of that choice:** smaller hands in pixels, fewer images per class, and no official test partition.

## 4. Structure and annotation schema

```
data/raw/hagrid/hagrid-sample-30k-384p/
├── ann_train_val/            18 JSON files, one per gesture folder
├── annotations_df.parquet    not used (needs pyarrow, which is not installed)
└── hagrid_30k/               18 folders, train_val_<gesture>/<image id>.jpg
```

The archive holds 31,852 files: 31,833 JPEG, 18 JSON, 1 Parquet.

Each JSON file is a dictionary keyed by image identifier (the file name without `.jpg`):

| Field | Meaning |
|---|---|
| `bboxes` | One box per hand: `[left, top, width, height]` as fractions of image width and height |
| `labels` | One label per box, same order |
| `leading_hand` | `left` or `right`: the hand showing the gesture (source definition). One value per image, not per box |
| `leading_conf` | Confidence for `leading_hand`; 0.6 to 1.0 here |
| `user_id` | Anonymised participant identifier |

Pixel box: `x = left × image width`, `y = top × image height`, and likewise for the size.

The source README also describes a `Landmarks` field. **Our subset's annotations do not contain it.**

## 5. Classes and distribution

The 18 targets: `call`, `dislike`, `fist`, `four`, `like`, `mute`, `ok`, `one`, `palm`, `peace`, `peace_inverted`, `rock`, `stop`, `stop_inverted`, `three`, `three2`, `two_up`, `two_up_inverted`. The extra label `no_gesture` marks a second hand that is not showing a target gesture. It includes ordinary hand poses and hands holding objects.

Included hand instances:

| Label | Count | Label | Count |
|---|---|---|---|
| call | 1,763 | peace_inverted | 1,742 |
| dislike | 1,783 | rock | 1,736 |
| fist | 1,734 | stop | 1,748 |
| four | 1,805 | stop_inverted | 1,803 |
| like | 1,732 | three | 1,751 |
| mute | 1,811 | three2 | 1,737 |
| ok | 1,750 | two_up | 1,855 |
| one | 1,778 | two_up_inverted | 1,765 |
| palm | 1,770 | no_gesture | 7,051 |
| peace | 1,769 | | |

Target classes: minimum 1,732, maximum 1,855, ratio **1.07**. `no_gesture` is about 4 times an average target class.

### Totals

| Measure | Original | Included |
|---|---|---|
| Images | 31,833 | 31,832 |
| Hand instances | 38,884 | 38,883 |
| Target gesture instances | 31,832 | 31,832 |
| `no_gesture` instances | 7,052 | 7,051 |
| Participant IDs | 7,973 | 7,972 |
| Split groups | 7,970 | 7,969 |

Hands per included image: 24,781 with one, 7,051 with two.

### Participants

Images per ID: median 1, mean 3.99, maximum 86; 4,584 IDs have one image. IDs per gesture class: 1,074 (`three2`) to 1,286 (`mute`).

## 6. Image properties

All 31,833 images decode as 3-channel JPEG. The shorter side is 384 px. There are 267 distinct sizes; 19,235 images (60%) are 384×512. OpenCV loads them in BGR order as `uint8`.

## 7. Quality assessment and cleaning

Nothing is deleted or edited. Cleaning produces a manifest with a status per hand.

| Check | Result |
|---|---|
| Missing annotations, labels, boxes or identifiers; malformed records | 0 |
| Unreadable, empty or truncated images; wrong channel count | 0 |
| Identical files; duplicate identifiers | 0 |
| Invalid boxes (tolerance 0.00001 of image size) | 0 |
| Folder gesture missing from the labels | 1, held for review |
| Look-alike image groups (difference hash) | 46, covering 120 hands |

Result: 38,883 include, 1 review, 0 exclude. The review sample is in the `fist` folder, labelled `no_gesture`, and shows a raised open hand; it is not relabelled. Its path is in `artifacts/results/quality_exclusions.csv`.

**Participant overlap:** some look-alike images with different IDs showed what appears to be the same person. Six reviewed image links join six IDs into three pairs.

**Flags** (warnings; the hand stays included). 9,327 included hands have at least one; 29,556 have none. Counts overlap, adding to 11,684.

| Flag | Hands | Rule (our engineering choice) |
|---|---|---|
| `small_hand` | 6,765 | Shorter side 20 to under 32 px |
| `extremely_small` | 1,868 | Shorter side under 20 px |
| `narrow_box` / `short_box` | 1,825 / 174 | Width / height under 20 px |
| `possibly_clipped` | 659 | Within 1 px of the image edge |
| `elongated_box` | 136 | Width/height above 2.5 or below 0.4 |
| `dark_image` / `bright_image` | 132 / 4 | Mean grey below 40 / above 220 |
| `similar_to_other_image` | 120 | Same difference hash as another image |
| `boundary_rounding` | 1 | Overshoots the edge within tolerance |

## 8. Visualization findings

Figures are in `artifacts/results/visualizations/`.

| Figure | Finding |
|---|---|
| 01, 02 | Targets balanced; `no_gesture` much larger |
| 03, 04 | Wide variation in distance and lighting; `no_gesture` can be a hand holding a phone |
| 05 | 81.9% target hands; 22.2% of images have two hands |
| 06 | Median shorter side 47.4 px; 22.2% under 32 px, 4.8% under 20 px |
| 07 | Width and height correlate (0.83); 91.6% of boxes taller than wide |
| 08 | Under 32 px: `no_gesture` 52.4%, `one` 28.5%, `three2` 2.4% |
| 09, 10 | Many participants; a long tail of images per ID |
| 11, 12 | Cleaning removed one hand from use; flags overlap |

## 9. Limitations

- A reduced-resolution subset with an undocumented selection method; results do not automatically generalise to HaGRID.
- No official test partition: the subset comes from train/validation only.
- Many hands are very small, and landmark failures may differ by gesture.
- Participant identifiers may not identify individuals uniquely. The overlap check only caught near-identical photos, so **person-independent evaluation cannot be guaranteed**.
- `no_gesture` mixes resting poses and object-holding hands.
- Still images do not represent dynamic gestures.
- Blur and label correctness were not systematically assessed.
- Webcam performance has not been evaluated. No model has been trained and no accuracy measured.

## 10. Reproducing the results

From the repository root, with `.venv` active (see `README.md`):

```powershell
# 1. Place the ZIP in data\raw\ and check it
Get-FileHash data\raw\hagrid-sample-30k-384p.zip -Algorithm SHA256
# 2. Extract (refuses to overwrite an existing folder)
python scripts/extract_dataset.py
# 3. Explore, analyse, assess, visualize
python scripts/explore_dataset.py
python scripts/analyze_dataset.py
python scripts/assess_quality.py
python scripts/visualize_dataset.py
```

On 2026-12-10, rerunning steps analyse, assess and visualize produced byte-identical manifest, reports and PNG figures (PDF files were not compared, because they store a creation time).

### Private file: `configs/same_person_links.json`

The reviewed participant links come from visual review and **cannot be rebuilt by code**. Git ignores the file, and `assess_quality.py` stops without it.

- Back it up yourself to private storage you control, such as an encrypted drive. Never put it in the repository or a public share.
- Verify a copy with `Get-FileHash`; keep the hash with the backup.
- After restoring it to `configs/`, rerun `assess_quality.py` and expect 7,969 split groups among included hands.
