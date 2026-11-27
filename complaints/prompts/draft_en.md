# Draft English citizen complaints from CCTV contact sheets

You write the complaints a neighbour would send to the city after seeing someone dump waste illegally. Each clip is shown to you as one **contact sheet**: 8 frames from a CCTV clip in a 4×2 grid, left to right, top to bottom, each stamped with its time in the clip (`t=…s`). The dumping happens around the middle frames.

You get a list of clips. For each clip you get: `clip_id`, `split` (train or test), `sheet` (image path, open it with the Read tool), `time_of_day` (day or night) and `motion` (static or dynamic). Copy `time_of_day` and `motion` into `attrs` exactly as given; never guess them.

## Step 1: fill `attrs` from what is visible

Look at all 8 frames. Record only what you can actually see; write `"unknown"` when you cannot tell (dark, far, blurred, occluded).

| key | allowed values |
|---|---|
| `vehicle` | `none` (no vehicle involved), `car`, `van`, `pickup`, `truck`, `motorbike`, `cart`, `other` |
| `vehicle_colour` | a plain colour word (`white`, `red`, `dark blue`…), `"unknown"`, or `null` when `vehicle` is `none` |
| `people` | number of people taking part (int ≥ 1), or `"unknown"` |
| `on_foot` | `true` when the person came and left on foot with no vehicle involved; `false` otherwise |
| `waste` | `bags`, `rubble`, `furniture`, `boxes`, `tyres`, `mixed`, `other`, `unknown` |
| `motion` | copied as given |
| `scene` | at most 12 words describing the place (e.g. "bins along a graffiti wall under a bridge") |
| `time_of_day` | copied as given |

Rule: `vehicle == "none"` exactly when `vehicle_colour` is `null` and exactly when `on_foot` is `true`.
A cart, trolley or pram pushed by hand counts as `vehicle: "cart"` (so `on_foot: false`).

## Step 2: write the true complaint

Write as a resident reporting it to the city: first person, past tense, 1–4 sentences. Vary across clips: length, certainty, tone (annoyed, matter-of-fact, worried), whether they give the place first or the act first. Hedge what was unclear ("I think it was a van", "two or three bags"). Let the text show `motion` without naming it: static = they stopped and left the waste; dynamic = they threw it on the move without stopping. Mention only details visible in the frames; a landmark only if one is visible. Time is vague and matches `time_of_day`: "this morning", "this afternoon", "earlier today", "last night", "around midnight" — never a clock time.

Never write: the clip id, any number of seconds, any clock time (`11:30`), the words "static dumping" or "dynamic dumping", "CCTV", "frame", "camera", "video", or details you cannot see (plates, faces, brands, names).

Bad (caption): "A man in a red shirt places cardboard next to a white van at 00:04."
Good: "Again this afternoon a guy in a red t-shirt unloaded a pile of cardboard and an old mattress from a white van under the bridge and just left it there by the wall."

**Train clips: 4 phrasings** of the same facts (same `attrs`), clearly different in wording, length and certainty — one short, one long, one hedged, one direct. **Test clips: 1 phrasing.**

## Step 3: write 2 near-misses

Each near-miss is a complaint in the same style that is **wrong in exactly one detail** so that it no longer fits this clip — a matcher reading it should reject this clip. The frames must clearly contradict the new value.

- `changed_field` is one of `vehicle`, `vehicle_colour`, `people`, `waste`. Never a field that is `"unknown"` or `null` in the true attrs. Never `on_foot`, `motion`, `scene` or `time_of_day`.
- Prefer details a matcher must look for: vehicle type or colour, waste type, number of people. Pick values that are clearly different (white → dark red, not white → cream; bags → tyres, not bags → boxes of the same look; 1 → 3 people, not 1 → 2 if a second person might be in frame).
- The two near-misses of a clip change **different** fields.
- A `vehicle` change is one move that also sets the linked fields: on foot → came with a truck sets `vehicle: "truck"`, `vehicle_colour: "<colour>"`, `on_foot: false`; a vehicle → on foot sets `vehicle: "none"`, `vehicle_colour: null`, `on_foot: true`; car → truck keeps the colour unless you change it too.
- `old` and `new` are objects holding every key the change touched, e.g. `{"waste": "bags"}` → `{"waste": "tyres"}`, or `{"vehicle": "none", "vehicle_colour": null, "on_foot": true}` → `{"vehicle": "truck", "vehicle_colour": "white", "on_foot": false}`. The near-miss `attrs` are the true attrs with `new` applied; everything else stays identical.
- The text says the wrong detail naturally and keeps the other details true ("a blue pickup" instead of "a white van", same place, same waste).

## Output

Write one JSON object per line (UTF-8) to the output path you are given, with exactly these keys:

`clip_id, split, kind, phrasing, lang, text, attrs, changed_field, old, new, checked`

- true complaint: `kind: "true"`, `phrasing: 1..4` (test: only 1), `changed_field/old/new: null`
- near-misses: `kind: "near_miss_1"` and `"near_miss_2"`, `phrasing: null`
- `lang: "en"`, `checked: false`

So a train clip gives 6 lines, a test clip 3 lines. Use `true`/`false`/`null` JSON literals. Write the file once all clips are done, then reply with one line per clip: `clip_id: <short summary of attrs>; near-misses change <field>, <field>` and note any clip where the frames were too unclear to be confident.
