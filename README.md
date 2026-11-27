# Module 5 · O2: illegal dumping search by complaint

O2 matches a citizen complaint (English, French or Tunisian Derja in Arabic script) to the CCTV clip of the dumping act it describes. This repo holds the code, tests and notebooks; data and generated outputs live in `Data/Module 5/O2` (`paths.DATA`, override with the `O2_DATA` environment variable).

Current work: building the complaint dataset on MIVIA-IWDD-500 (`docs/plans/2026-11-27-o2-complaints-*.md`).

Run the tests:

```
python -m pytest tests -q
```
