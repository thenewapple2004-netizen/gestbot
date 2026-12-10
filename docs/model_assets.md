# Pretrained model assets

This covers third-party pretrained models. It is separate from the dataset licence in [dataset.md](dataset.md).

## MediaPipe Hand Landmarker

| Item | Value |
|---|---|
| Bundle | HandLandmarker (full), float16, `hand_landmarker.task` |
| Pinned version | `1` |
| Source | <https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task> |
| Size | 7,819,105 bytes |
| SHA-256 | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |
| MD5 | `15318430ea3851670fe9914116a9cfad` (matches Google Cloud Storage's header) |
| Contents | Palm detector (192×192 input) and hand landmark model (224×224 input) |
| Local path | `assets/mediapipe/` (not in Git) |

**Provenance.** Google's [Hand Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) links to [litert-community/MediaPipe-HandLandmarker-Full](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full). That model card publishes the SHA-256 above and states the file is byte-identical to the Google Storage artifact. Our download from Google Storage matches it.

**Licence.** The Google model card PDF in that repository ("Hand Tracking (Lite/Full) with Fairness", Oct 2021, SHA-256 `43127ff8…ab76b`) states **Apache License, Version 2.0**. This applies to the model, not to HaGRID images or anything derived from them.

**Limits stated by the model card.** Not appropriate for counting hands in crowds; for hands with gloves or occlusions, including hands holding objects or decorated with jewellery, tattoos or henna; or for surveillance or identity recognition.

### Acquire it

```powershell
python scripts/download_hand_model.py
python scripts/verify_hand_landmarker.py   # needs the dataset and manifest
```

The download is skipped if a valid copy exists. Size, SHA-256 and MD5 are checked before the file is accepted, and again every time the model is loaded.

### Citation

```bibtex
@article{zhang2020mediapipehands,
  title   = {MediaPipe Hands: On-device Real-time Hand Tracking},
  author  = {Zhang, Fan and Bazarevsky, Valentin and Vakunov, Andrey and Tkachenka, Andrei and Sung, George and Chang, Chuo-Ling and Grundmann, Matthias},
  journal = {arXiv preprint arXiv:2006.10214},
  year    = {2020}
}
```
