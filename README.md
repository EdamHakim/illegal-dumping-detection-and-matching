# Module 5 · O2: illegal dumping search by complaint

O2 matches a citizen complaint (English, French or Tunisian Derja in Arabic script) to the CCTV clip of the dumping act it describes. This repo holds the code, tests and notebooks; data and generated outputs live in `Data/Module 5/O2` (`paths.DATA`, override with the `O2_DATA` environment variable).

Done: the complaint dataset on MIVIA-IWDD-500, `Data/Module 5/O2/complaints/complaints.jsonl`.
- 248 dumping clips, 4,014 rows: true complaints and near-misses in English, French and Derja.
- The 450 test texts are hand-checked.
- Two train clips were dropped because they leaked test events.
- See `notebooks/01_complaints.ipynb`; the plans are in `docs/plans/2026-11-27-o2-complaints-*.md` and `docs/plans/2026-12-01-o2-complaints-finish-plan.md`.

Run the tests:

```
python -m pytest tests -q
```
