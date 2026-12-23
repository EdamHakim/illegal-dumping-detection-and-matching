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

Every model beats the baseline, but paired bootstrap on 100 videos cannot tell the models apart. Late fusion was chosen on out-of-fold F1 on the training split, not on these test scores.

**Matching** with the deployed model (complaints translated to English, then CLIP text features):

| Complaint language | R@1, true onsets | R@1, end to end | Near-miss accuracy |
|---|---|---|---|
| English | 0.38 | 0.28 | 0.84 |
| French | 0.42 | 0.24 | 0.86 |
| Derja | 0.24 | 0.18 | 0.72 |
| Chance | 0.02 | | 0.50 |

- *R@1, true onsets*: how often the right clip ranks first among the 50 dumping clips.
- *R@1, end to end*: the same, searching the acts the detector found in all 100 videos.
- *Near-miss accuracy*: how often the true complaint scores above one that is wrong in one detail.

With 50 test clips these numbers are rough: the 95 % interval for English R@1 starts at 0.24.

## Data

No dataset files are in this repo. The code reads them from `data/`, or from the folder in the `O2_DATA` environment variable:

| Folder | Content | Source |
|---|---|---|
| `MIVIA-IWDD-500/` | videos and labels in `{train,test}/{videos,labels}/` | its authors, [MIVIA Lab](https://mivia.unisa.it/iwddcontest2027/) |
| `annotations/moment_detr/data/` | QVHighlights annotations (CC BY-NC-SA 4.0) | [moment_detr](https://github.com/jayleicn/moment_detr) |
| `features/QVHighlight/clip/` | QVHighlights CLIP features | [moment_detr](https://github.com/jayleicn/moment_detr) |
| `complaints/` | the complaint texts, `complaints.jsonl` | made for this project, not published |

The complaint file and our two label corrections (`MIVIA-IWDD-500/labels_fixes.json`) are not published, so the results above cannot be reproduced from this repo alone.

### How the complaints were made

No complaint data exists for these videos, so the texts are synthetic. Claude drafted them in English from 8 frames of each clip and translated them to French and Derja, using the prompts in `complaints/prompts/`. They are not real reports from citizens.

- 248 dumping clips, 4,014 texts: true complaints, and near-misses that are wrong in exactly one detail.
- The 450 test texts were reviewed with AI help.
- Two training clips were dropped because they show the same event as a test clip.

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
2. Run `kaggle/extract_features.ipynb` on a T4 with internet on; the weights download from Hugging Face. Use "Save & Run All". Download `o2-features.zip`, unzip it into `features/` in the data folder, and upload it as `o2-features`.
3. Run `kaggle/train.ipynb` once with `RETRAIN_DETECTION = True`. Look at the closest-pairs contact sheet; if the scene groups look wrong, change `SCENE_THR` and run again.
4. Download `WORK/detection/` into `detection/` in the data folder and upload it as `o2-detection`. Later runs with `RETRAIN_DETECTION = False` then reuse the frozen detector.

Each notebook holds all the code it runs and imports nothing from this project. After changing a module, rebuild the notebooks and import them into Kaggle again.

Do not commit notebooks with image outputs: they contain dataset frames, and a test refuses them.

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
