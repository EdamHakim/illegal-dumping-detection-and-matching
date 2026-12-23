# Illegal dumping search by complaint

This project matches a citizen complaint (English, French or Tunisian Derja in Arabic script) to the CCTV clip of the dumping act it describes. First a detector finds dumping acts and when they start; then a matcher ranks those acts against the complaint.

- `complaints/`: builds and checks the complaint texts. `notebooks/01_complaints.ipynb` shows the result.
- `detection/`: frame sampling, frozen CLIP and VideoMAE features, scene-grouped folds, a small temporal head that gives each video a dumping score and an onset, and the contest metrics.
- `matching/`: act windows, text features, the fusion scorer that matches a complaint to an act, its metrics, and `search`.
- `kaggle/`: the two notebooks that extract features and train. `python kaggle/build_notebooks.py` builds them from the modules.
- `scripts/`: contact sheets, and a resumable UCF-Crime download.
- `docs/plans/`: the design notes.

## Results

From a Kaggle run on 2026-12-08, on the official MIVIA-IWDD-500 test split (100 videos, 50 with dumping).

**Detection**, with the contest rule at Δt = 5 s: a detection counts if it falls between 5 s before and 10 s after the true onset. The onset error is over the correct detections.

| Model | F1 | Onset error |
|---|---|---|
| CLIP | 0.680 | 2.12 s |
| VideoMAE | 0.725 | 2.65 s |
| Early fusion | 0.766 | 2.60 s |
| Mid fusion | 0.752 | 2.33 s |
| Late fusion (used by the search) | 0.727 | 2.42 s |
| Baseline: always the median onset | 0.507 | 2.85 s |

Every model beats the baseline, but paired bootstrap on 100 videos cannot tell the models apart. Late fusion was chosen on out-of-fold F1 on the training split, not on these test scores. Test scores from earlier runs were seen during development, so treat all test numbers as slightly optimistic.

**Matching** with the deployed model (complaints translated to English, then CLIP text features):

| Complaint language | R@1, true onsets | R@1, end to end | Near-miss accuracy |
|---|---|---|---|
| English | 0.38 | 0.28 | 0.84 |
| French | 0.42 | 0.24 | 0.86 |
| Derja | 0.24 | 0.18 | 0.72 |
| Chance | 0.02 | | 0.50 |

- *R@1, true onsets*: how often the right clip ranks first among the 50 dumping clips.
- *R@1, end to end*: how often the top result is the right clip with its onset inside the contest window, searching the 38 acts the detector found in all 100 videos. An act it missed cannot be found.
- *Near-miss accuracy*: how often the true complaint scores above one that is wrong in one detail.

With 50 test clips these numbers are rough: the 95 % interval for English R@1 is 0.24 to 0.52. Two limits matter:

- **Training the matcher is not a proven gain.** Its R@1 is only 0.04 to 0.08 above zero-shot CLIP with the same translations, which these clips cannot tell apart from no difference.
- **Two test clips have a near-duplicate in the detector's training data.** Without them, late-fusion F1 is 0.714 and matching R@1 is 0.35 (English), 0.40 (French) and 0.23 (Derja).

## Data

No dataset files are in this repo. The code reads them from `data/`, or from the folder in the `O2_DATA` environment variable:

| Folder | Content | Source |
|---|---|---|
| `MIVIA-IWDD-500/` | videos and labels in `{train,test}/{videos,labels}/` | its authors, [MiviaLab/IllegalWasteDumping](https://github.com/MiviaLab/IllegalWasteDumping) |
| `annotations/moment_detr/data/` | QVHighlights annotations (CC BY-NC-SA 4.0) | [moment_detr](https://github.com/jayleicn/moment_detr) |
| `features/QVHighlight/clip/` | QVHighlights CLIP features | [moment_detr](https://github.com/jayleicn/moment_detr), where the folder is called `clip_features/` |
| `complaints/` | the complaint texts, `complaints.jsonl` | made for this project, not published |

The complaint file is not published. Both Kaggle notebooks need it, so the results above cannot be reproduced from this repo alone.

Two official labels put the onset after the end of the video. Save our corrections as `MIVIA-IWDD-500/labels_fixes.json`:

```json
{"vid0481": {"timestamp": 10, "note": "original 17 is past the clip end"},
 "vid0185": {"timestamp": 10, "note": "original 12 is past the last video frame"}}
```

### How the complaints were made

No complaint data exists for these videos, so the texts are synthetic. Claude drafted them in English from 8 frames of each clip and translated them to French and Derja, using the prompts in `complaints/prompts/`. They are not real reports from citizens.

- 248 dumping clips, 4,014 texts: true complaints, and near-misses that are wrong in exactly one detail.
- The 450 test texts were reviewed after drafting.
- Two training clips have no complaints because they show the same event as a test clip.

## Setup and tests

Python 3.13:

```
pip install -r requirements.txt
python -m pytest tests -q
```

Tests that need the data or the model weights are skipped when those are missing.

## Run on Kaggle

1. Make two **private** datasets:
   - `o2-data`: one zip of the `MIVIA-IWDD-500/`, `complaints/`, `annotations/` and `features/QVHighlight/clip/` folders (Kaggle takes at most 1,000 files per upload);
   - `o2-features`: made in step 2.

   The notebooks find each attached dataset wherever Kaggle mounts it.
2. Attach `o2-data` and run `kaggle/extract_features.ipynb` on a T4 with internet on; the weights download from Hugging Face. Use "Save & Run All". Download `o2-features.zip`, unzip it into `features/` in the data folder, and upload it as `o2-features`.
3. Attach `o2-data` and `o2-features`, and run `kaggle/train.ipynb` once with `RETRAIN_DETECTION = True`. Look at the closest-pairs contact sheet; if the scene groups look wrong, change `SCENE_THR` and run again.
4. Download `WORK/detection/` into `detection/` in the data folder and upload it as `o2-detection`. Later runs with `RETRAIN_DETECTION = False` then reuse the frozen detector.
5. Download `WORK/o2-model-bundle.zip` (the winning detector head(s), matcher checkpoint, and `manifest.json`) for standalone PyTorch inference via `inference.py`:

```
python inference.py info   --bundle o2-model-bundle.zip
python inference.py detect --bundle o2-model-bundle.zip --video path/to/clip.mp4
python inference.py index  --bundle o2-model-bundle.zip --videos path/to/videos/ --out act_index
python inference.py search --bundle o2-model-bundle.zip --index act_index --lang aeb --text "..."
```

Each notebook holds all the code it runs and imports nothing from this project. After changing a module, rebuild the notebooks and import them into Kaggle again.

Do not commit notebooks with image outputs: they contain dataset frames. The tests catch this, so run them before you commit.

## Citations

```bibtex
@article{greco2026benchmarking,
  title     = {Benchmarking Illegal Waste Dumping Detection: A Public Video Dataset and a Reference Baseline},
  author    = {Greco, Antonio and Ricciardi, Andrea Vincenzo and Sansone, Carlo and Vento, Bruno},
  journal   = {Image and Vision Computing},
  volume    = {174},
  pages     = {106125},
  year      = {2026}
}

@inproceedings{bouwmans2026illegal,
  title     = {Illegal waste dumping detection},
  author    = {Bouwmans, Thierry and Greco, Antonio and Pierard, Sebastien and Ricciardi, Andrea Vincenzo and Sansone, Carlo and Van Droogenbroeck, Marc and Vento, Bruno},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision},
  pages     = {539--548},
  year      = {2026}
}

@inproceedings{lei2021qvhighlights,
  title     = {QVHighlights: Detecting Moments and Highlights in Videos via Natural Language Queries},
  author    = {Lei, Jie and Berg, Tamara L. and Bansal, Mohit},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2021}
}
```

## License

The code is under the [MIT license](LICENSE). It does not cover the datasets or the pretrained weights, which keep their own terms.
