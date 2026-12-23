"""Validate, merge and store complaint rows.

Row keys: clip_id, split, kind, phrasing, lang, text, attrs, changed_field, old, new, checked."""
import json
import re
from pathlib import Path

LANGS = ("en", "fr", "aeb")
KINDS = ("true", "near_miss_1", "near_miss_2")
VEHICLES = {"none", "car", "van", "pickup", "truck", "motorbike", "cart", "other"}
WASTES = {"bags", "rubble", "furniture", "boxes", "tyres", "mixed", "other", "unknown"}
ATTR_KEYS = {"vehicle", "vehicle_colour", "people", "on_foot", "waste", "motion", "scene", "time_of_day"}
CHANGEABLE = {"vehicle", "vehicle_colour", "people", "waste"}
VEHICLE_MOVE = {"vehicle", "vehicle_colour", "on_foot"}  # linked fields a vehicle change may also set
COPIED = ("split", "attrs", "changed_field", "old", "new")  # translations keep these from their English row

LEAKS = [re.compile(p, re.I) for p in (
    r"\bvid\d{3,4}\b",
    r"\b\d+(?:[.,]\d+)?\s?(?:s|sec|secs|seconds?|secondes?)\b",
    r"\b\d{1,2}:\d{2}\b",  # seconds stamps and clock times: the design wants vague times only
    r"\b\d{1,2}\s?h\s?\d{2}\b",  # French clock time, 23h30
    r"\b(?:static|dynamic) dumping\b",
    r"\bdépôt (?:statique|dynamique)\b",
    r"ثانية|ثواني|ثوان",
)]
ARABIC = re.compile(r"[ء-يٱ-ۓۺ-ۿ]")
LATIN = re.compile(r"[A-Za-zÀ-ɏ]")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _key(r):
    return r["clip_id"], r["kind"], r["phrasing"], r["lang"]


def merge(batch_dir):
    """Batch files must not overlap; each fix_<NN>.jsonl (in number order) replaces every row of its clip+lang pairs."""
    files = sorted(Path(batch_dir).glob("*.jsonl"))
    fixes = sorted((f for f in files if f.name.startswith("fix_")), key=lambda f: int(f.stem.split("_")[1]))
    rows, seen = [], set()
    for f in (f for f in files if not f.name.startswith("fix_")):
        for r in read_jsonl(f):
            if _key(r) in seen:
                raise ValueError(f"{r['clip_id']}: duplicate row {_key(r)} in {f.name}")
            seen.add(_key(r))
            rows.append(r)
    for f in fixes:
        new = read_jsonl(f)
        if len({_key(r) for r in new}) != len(new):
            raise ValueError(f"duplicate rows inside {f.name}")
        pairs = {(r["clip_id"], r["lang"]) for r in new}
        rows = [r for r in rows if (r["clip_id"], r["lang"]) not in pairs] + new
    return rows


def _attr_errors(a):
    if not isinstance(a, dict) or set(a) != ATTR_KEYS:
        return [f"attrs keys {sorted(a) if isinstance(a, dict) else a}"]
    e = []
    if a["vehicle"] not in VEHICLES:
        e.append(f"vehicle {a['vehicle']!r}")
    if not (a["vehicle_colour"] is None or (isinstance(a["vehicle_colour"], str) and a["vehicle_colour"].strip())):
        e.append(f"vehicle_colour {a['vehicle_colour']!r}")
    p = a["people"]
    if not (p == "unknown" or (isinstance(p, int) and not isinstance(p, bool) and p >= 1)):
        e.append(f"people {p!r}")
    if not isinstance(a["on_foot"], bool):
        e.append(f"on_foot {a['on_foot']!r}")
    if a["waste"] not in WASTES:
        e.append(f"waste {a['waste']!r}")
    if a["motion"] not in ("static", "dynamic"):
        e.append(f"motion {a['motion']!r}")
    if not isinstance(a["scene"], str) or len(a["scene"].split()) > 12:
        e.append("scene must be a string of at most 12 words")
    if a["time_of_day"] not in ("day", "night"):
        e.append(f"time_of_day {a['time_of_day']!r}")
    no_vehicle = a["vehicle"] == "none"
    if not (no_vehicle == (a["vehicle_colour"] is None) == a["on_foot"]):
        e.append("vehicle none, vehicle_colour null and on_foot must go together")
    return e


def is_arabic_script(text):
    """At least 80 % of the letters are Arabic script (catches Arabizi and Excel's '????')."""
    ar, lat = len(ARABIC.findall(text)), len(LATIN.findall(text))
    return ar > 0 and ar / (ar + lat) >= 0.8


def _text_errors(r):
    t = r["text"]
    if not isinstance(t, str) or not t.strip():
        return ["empty text"]
    e = [f"leak {m.group(0)!r}" for p in LEAKS for m in [p.search(t)] if m]
    if r["lang"] == "aeb" and not is_arabic_script(t):
        e.append("aeb text is not in Arabic script")
    return e


def _near_miss_errors(true, nm):
    cf, old, new, a = nm["changed_field"], nm["old"], nm["new"], nm["attrs"]
    if cf not in CHANGEABLE:
        return [f"changed_field {cf!r} not allowed"]
    if not isinstance(old, dict) or not isinstance(new, dict) or set(old) != set(new) or cf not in new:
        return ["old/new must be dicts with the same keys, including changed_field"]
    allowed = VEHICLE_MOVE if cf == "vehicle" else {cf}
    if not set(new) <= allowed:
        return [f"{cf} change may only set {sorted(allowed)}, got {sorted(new)}"]
    e = []
    if true[cf] in ("unknown", None):
        e.append(f"near-miss changes {cf}, which is {true[cf]!r} in the true complaint")
    for k in new:
        if old[k] != true[k]:
            e.append(f"old {k}={old[k]!r} but true complaint has {true[k]!r}")
        if a[k] != new[k]:
            e.append(f"new {k}={new[k]!r} but near-miss attrs have {a[k]!r}")
        if new[k] == old[k]:
            e.append(f"{k} listed as changed but unchanged")
    for k in ATTR_KEYS - set(new):
        if a[k] != true[k]:
            e.append(f"{k} differs from the true complaint but is not recorded")
    return e


def validate(rows, labels):
    """Every problem found, one message each, starting with the clip id; empty list = valid."""
    meta = labels[labels.label].set_index("clip_id")
    errors = []
    by_clip = {}
    for r in rows:
        by_clip.setdefault(r["clip_id"], []).append(r)
    for clip, rs in sorted(by_clip.items()):
        err = lambda msg, r=None: errors.append(f"{clip}" + (f" {r['kind']}/{r['phrasing']}/{r['lang']}" if r else "") + f": {msg}")
        if clip not in meta.index:
            err("not a dumping clip in the labels")
            continue
        m = meta.loc[clip]
        n_true = 4 if m.split == "train" else 1
        expected = {("true", p) for p in range(1, n_true + 1)} | {("near_miss_1", None), ("near_miss_2", None)}
        keys = [_key(r) for r in rs]
        if len(set(keys)) != len(keys):
            err("duplicate rows")
        for lang in LANGS:
            got = {(k, p) for c, k, p, l in keys if l == lang}
            if got != expected:
                err(f"{lang} rows {sorted(got, key=str)} != expected {sorted(expected, key=str)}")
        for r in rs:
            if r["split"] != m.split:
                err(f"split {r['split']} but label says {m.split}", r)
            if r["lang"] not in LANGS or r["kind"] not in KINDS:
                err("bad lang or kind", r)
                continue
            if not isinstance(r.get("checked"), bool):
                err("checked must be true/false", r)
            for e in _attr_errors(r["attrs"]) + _text_errors(r):
                err(e, r)
            if isinstance(r["attrs"], dict):
                if r["attrs"].get("time_of_day") != m.time_of_day:
                    err(f"time_of_day {r['attrs'].get('time_of_day')} but label says {m.time_of_day}", r)
                if r["attrs"].get("motion") != m.event_type.split()[0]:
                    err(f"motion {r['attrs'].get('motion')} but label says {m.event_type}", r)
            if r["kind"] == "true" and (r["changed_field"], r["old"], r["new"]) != (None, None, None):
                err("true complaint must have no changed_field/old/new", r)
        en = {(k, p): r for r in rs if r["lang"] == "en" for k, p in [(r["kind"], r["phrasing"])]}
        for r in rs:
            src = en.get((r["kind"], r["phrasing"]))
            if r["lang"] != "en" and src is not None:
                for f in COPIED:
                    if r[f] != src[f]:
                        err(f"{f} differs from the English row", r)
        trues = [r for r in rs if r["kind"] == "true" and r["lang"] == "en"]
        if any(r["attrs"] != trues[0]["attrs"] for r in trues):
            err("phrasings of the true complaint have different attrs")
        nms = [en.get((k, None)) for k in ("near_miss_1", "near_miss_2")]
        if trues and not _attr_errors(trues[0]["attrs"]):
            for nm in filter(None, nms):
                if isinstance(nm["attrs"], dict) and set(nm["attrs"]) == ATTR_KEYS:
                    for e in _near_miss_errors(trues[0]["attrs"], nm):
                        err(e, nm)
        if all(nms) and nms[0]["changed_field"] == nms[1]["changed_field"]:
            err(f"both near-misses change {nms[0]['changed_field']}")
    return errors
