# O2 complaints generation: design (2026-11-27)

## Intent
O2 matches a citizen's complaint to a CCTV dumping act. No complaint data exists, so we build it on MIVIA-IWDD-500:
one complaint per dumping clip, near-miss versions that are wrong in exactly one detail, and Derja/French translations.
Everything after this (features, models, UCA, stitched nights) is out of scope and planned later.

## Goals
- 250 dumping clips (train + test, official split) → 1 English complaint each, written from frames of the clip.
- Training clips (200): 4 phrasings of the true complaint (same facts, different wording, length and certainty), so a matcher trained on MIVIA only does not memorise one sentence per clip. Test clips (50): 1 phrasing.
- 2 near-miss complaints per clip, each changing exactly one visible detail so the complaint no longer fits the clip.
- French and Derja (Arabic script) translations of every complaint and near-miss.
- The 50 test dumping clips are hand-checked by the user. Training complaints stay as drafted.
- Fix the onset label of vid0481.

## Non-goals
- Complaints for the 250 normal clips (in pool ranking they are the negatives automatically).
- Arabizi, audio, or any model or feature work.

## Anti-goals (a failure even if the files exist)
- Complaints that read like captions ("a man in a blue shirt places a bag at 00:04"). They must sound like a neighbour reporting it.
- Details that are not visible in the frames (invented landmarks, plate numbers, faces).
- Leaks: the clip id, the onset second, or the event_type label appearing in the text.
- Near-misses that still fit the clip (e.g. "dark truck" vs "blue truck" at night).

## Approaches considered
- (a) User writes every complaint while watching: most realistic, many hours. Not picked.
- **(b) AI drafts each one from frames, user checks the test ones: picked by the user.**
- (c) User tags attributes per clip, complaints generated from tags. Not picked; but (b) also outputs the attributes, which gives (c)'s benefit for near-misses.

## Decided by the user
- AI drafts from frames (b); only the 50 test dumping clips are hand-checked.
- Later evaluation is ranking over the pool of 100 MIVIA test clips (headline) plus a small stitched-nights demo. This sets what the complaint must contain: details that tell one clip from the others; no clock time is needed.

## My calls (correct any of them)
1. **Frames:** one contact sheet per clip (OpenCV, already installed): 8 frames, 2 before the onset, 4 from onset to onset+3 s, 2 after, each stamped with its time. Clips are 2.9–79.8 s (most 5–20 s). One image per clip keeps the drafting cheap.
2. **Who drafts:** this Claude Code session, with helper agents in batches of about 25 clips. No API key; reruns are by asking again, not by a script.
3. **What the drafter writes per clip:** the attributes it sees (vehicle, colour, number of people, waste type, static/dynamic, scene, day/night), then the complaint from those attributes. Day/night and static/dynamic come from the clip's metadata (`time_of_day`, `event_type`); day/night is said vaguely ("last night", "this afternoon"). Style, length and certainty vary across clips; unclear details are hedged ("I think it was a van").
4. **Near-misses:** each changes one attribute to a value that the frames contradict; the changed field and its old/new values are recorded. Prefer details that a matcher must actually look for: vehicle type/colour, waste type, people count, on-foot vs vehicle.
5. **Translation:** the same session translates to French and Derja in Arabic script. NLLB-200 (has Tunisian Arabic, `aeb_Arab`) is the fallback if the Derja reads badly on the checked test set.
6. **Output:** `Data/Module 5/O2/complaints/complaints.jsonl`, one row per text: `clip_id, split, kind (true|near_miss_1|near_miss_2), phrasing (1–4, true only), lang (en|fr|aeb), text, attrs, changed_field, old, new, checked`. Contact sheets in `Data/Module 5/O2/complaints/frames/`. Code (contact-sheet script, a validity checker) in `Act Phase/Module 5/O2/`.
7. **Checks (asserts):** (200 train × 6 texts + 50 test × 3 texts) × 3 langs = 4,050 rows; phrasings of one clip share the same `attrs`; every near-miss differs from its true complaint in exactly the recorded field; no text contains a clip id, a seconds timestamp or "static/dynamic dumping".
8. **User review of the 50 test clips:** one review page showing each contact sheet next to its 9 texts; the user's edits go back into the jsonl with `checked = true`.
9. **vid0481:** read its frames, set the corrected onset in an override file (`labels_fixes.json`), never edit the original label.

## Left to the builder
- Exact drafting prompt wording; batch size; review page format.
- Whether O2 gets its own git repo now (README says it does when work starts).
