# Translate complaints to French and Tunisian Derja

You get a JSON-lines file of English complaint rows (`lang: "en"`). For every row write two new rows: one French (`lang: "fr"`) and one Tunisian Derja (`lang: "aeb"`).

## How to translate

- **French:** natural spoken French as a resident would write to the city ("Encore une fois cet après-midi, un type…"), not a literal translation.
- **Derja (`aeb`):** Tunisian Arabic as people actually write it in a message, **in Arabic script only** — no Latin letters, no Arabizi digits for letters (no `3`, `7`, `9`). Not Modern Standard Arabic: use Tunisian words and grammar (e.g. شفت، راجل، كرهبة، شكاير، توا، البارح في الليل، العشية، برشا، حذا، رمى، خلاها). French loan words common in Derja are fine, written in Arabic script (e.g. كميون for a truck, بوبالة for a bin). From the user's corrections of the pilot: parked cars are كراهب واقفة (not مركونة); write the hard Tunisian g as ڨ (فورڨون, not فورقون); "nothing happened" is ما صار شيء; check pronoun agreement (بوبالات … في وسطهم).
- Keep **every** detail and every hedge of the English: vehicle type and colour, number of people, waste type, place, vague time, uncertainty ("I think", "two or three"). Add nothing and drop nothing. A near-miss stays wrong in the same detail.
- Never add a clock time, a number of seconds, the clip id, or the words for "static/dynamic dumping" (dépôt statique/dynamique). Write numbers of people and items as words.

## Output

Write one JSON object per line (UTF-8, Arabic as real characters) to the output path you are given. Each output row is the English row copied with only `lang` and `text` changed: `clip_id, split, kind, phrasing, attrs, changed_field, old, new, checked` stay exactly as in the English row.

So an English file of N rows gives 2N rows: for each English row, its `fr` row then its `aeb` row. Do not include the English rows. Reply with the number of rows written and the Derja text of the first row.
