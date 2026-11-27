# Translate complaints to French and Tunisian Derja

You get a JSON-lines file of English complaint rows (`lang: "en"`). For every row write two new rows: one French (`lang: "fr"`) and one Tunisian Derja (`lang: "aeb"`).

## How to translate

- **French:** natural spoken French as a resident would write to the city ("Encore une fois cet après-midi, un type…"), not a literal translation.
- **Derja (`aeb`):** Tunisian Arabic as people actually write it in a message, **in Arabic script only** — no Latin letters, no Arabizi digits for letters (no `3`, `7`, `9`). Not Modern Standard Arabic: use Tunisian words and grammar (e.g. شفت، راجل، كرهبة، شكاير، توا، البارح في الليل، العشية، برشا، حذا، رمى، خلاها). French loan words common in Derja are fine, written in Arabic script (e.g. كميون for a truck, بوبالة for a bin). From the user's corrections of the pilot: parked cars are كراهب واقفة (not مركونة); write the hard Tunisian g as ڨ, not ق; "nothing happened" is ما صار شي (شي only after a negation); check pronoun agreement (بوبالات … في وسطهم).
- Word choices from the user's Derja glossary (corpus-checked): motorbike/scooter موتور (not سكوتر); helmet كاسك, without a helmet مغير كاسك; car الكرهبة; driver الشيفور; road الثنية, main asphalt road الكياس; yesterday evening البارح العشية; at dawn مع الفجر; late at night في نص الليل; every day كل نهار; always ديما; there is فما; who شكون; not موش (verbs negate ما…ش); a thing حاجة; someone فما شكون (حد only after a negation: حتى حد ما…); junction مفترق (never كارفور). Vehicles and waste (user-confirmed): van كميونة (not فورڨون); pickup كميون صغير; tyre عجلة, tyres عجلات (not كاوتشو); hand cart كرّيطة; shopping trolley شاريو; pram بوسات; wheelbarrow برويطة; rubble ردم; furniture موبيليا; armchair فوتاي; sofa صالون; box كرطونة, boxes كراتن; mattress مطرح; big sack ساك; skip/dumpster كونتينار; rubbish زبلة. Counts: واحد، زوز، ثلاثة، أربعة، خمسة; both الزوز; one of them واحد فيهم.
- Never write ثانية, even for "again" or "another" (the checker reads it as "seconds"): "again" is مرة أخرى or زادة, "another" is أخرى / واحد آخر.
- Keep **every** detail and every hedge of the English: vehicle type and colour, number of people, waste type, place, vague time, uncertainty ("I think", "two or three"). Add nothing and drop nothing. A near-miss stays wrong in the same detail.
- Never add a clock time, a number of seconds, the clip id, or the words for "static/dynamic dumping" (dépôt statique/dynamique). Write numbers of people and items as words.

## Output

Write one JSON object per line (UTF-8, Arabic as real characters) to the output path you are given. Each output row is the English row copied with only `lang` and `text` changed: `clip_id, split, kind, phrasing, attrs, changed_field, old, new, checked` stay exactly as in the English row.

So an English file of N rows gives 2N rows: for each English row, its `fr` row then its `aeb` row. Do not include the English rows. Reply with the number of rows written and the Derja text of the first row.
