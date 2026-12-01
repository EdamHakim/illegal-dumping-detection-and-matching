# Module 5 · O2: illegal dumping search by complaint

O2 matches a citizen complaint (English, French or Tunisian Derja in Arabic script) to the CCTV clip of the dumping act it describes. This repo holds the code, tests and notebooks; data and generated outputs live in `Data/Module 5/O2` (`paths.DATA`, override with the `O2_DATA` environment variable).

Done: the complaint dataset on MIVIA-IWDD-500, `Data/Module 5/O2/complaints/complaints.jsonl`.
- 248 dumping clips, 4,014 rows: true complaints and near-misses in English, French and Derja.
- The 450 test texts are hand-checked.
- Two train clips were dropped because they leaked test events.
- See `notebooks/01_complaints.ipynb`; the plans are in `docs/plans/2026-11-27-o2-complaints-*.md` and `docs/plans/2026-12-01-o2-complaints-finish-plan.md`.

Part 2, detection and matching (plans: `docs/plans/2026-12-01-o2-detection-matching-*.md`):
- `detection/`: frame sampling, frozen CLIP and VideoMAE features, scene-grouped folds, a small temporal head that gives each video a dumping score and an onset, and the contest metrics (Δt = 5 s and 3 s).
- `matching/`: act windows, text features, the fusion scorer that matches a complaint to an act, its metrics, and `search`.
- `kaggle/`: the two notebooks, built by `python kaggle/build_notebooks.py` (it skips notebooks that already hold outputs unless `--force`). Each notebook defines all the code it runs in its own cells and imports nothing from this project, so after changing a module, rebuild the notebooks and import them into Kaggle again.

## Run on Kaggle

1. Make two private datasets:
   - `o2-data`: one zip of the `MIVIA-IWDD-500/`, `complaints/`, `annotations/` and `features/QVHighlight/clip/` folders of `DATA` (Kaggle takes at most 1,000 files per upload);
   - `o2-features`: made in step 2.

   The notebooks find each attached dataset wherever Kaggle mounts it.
2. Run `kaggle/extract_features.ipynb` on a T4 with internet on; the weights download from Hugging Face. Use "Save & Run All". Download `o2-features.zip`, unzip it into `DATA/features/`, and upload it as `o2-features`.
3. Run `kaggle/train.ipynb` once with `RETRAIN_DETECTION = True`. Look at the closest-pairs contact sheet; if the scene groups look wrong, change `SCENE_THR` and run again.
4. Download `WORK/detection/` into `DATA/detection/` and upload it as `o2-detection`. Later runs with `RETRAIN_DETECTION = False` then reuse the frozen detector.
5. Save both notebooks, with their outputs, over the copies in `kaggle/`, then run the tests.

Run the tests:

```
python -m pytest tests -q
```
