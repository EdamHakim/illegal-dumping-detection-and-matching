"""Write DATA/complaints/frames/<clip_id>.jpg for every dumping clip; existing sheets are kept."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from complaints.frames import contact_sheet  # noqa: E402
from complaints.labels import load_labels  # noqa: E402
from paths import DATA  # noqa: E402


def main():
    out_dir = DATA / "complaints" / "frames"
    dumps = load_labels().query("label")
    made = 0
    for r in dumps.itertuples():
        out = out_dir / f"{r.clip_id}.jpg"
        if not out.exists():
            contact_sheet(r.video_path, r.onset, out)
            made += 1
    print(f"{made} new sheets, {len(list(out_dir.glob('*.jpg')))} in {out_dir}")


if __name__ == "__main__":
    main()
