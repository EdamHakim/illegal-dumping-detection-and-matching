# Resumable UCF-Crime download from the Hugging Face mirror jinmang2/ucf_crime (same 103 GB as the original crcv zip set).
# Each zip is fetched with `curl -C -` into <name>.part, then checked against the SHA-256 that Hugging Face publishes;
# only a verified file is renamed to its final name. Rerun at any time: finished files are skipped, partial ones resume.
# All of it is needed: UCA (O2 pre-training) annotates 1,854 UCF-Crime videos, 910 of them normal ones from the Training-Normal parts.
# The HF loading script ucf_crime.py and .gitattributes are not fetched. Exit code 1 means some file is still missing.
# usage: python ucf_crime_download.py "DL project/Data/Module 5/O2/UCF-Crime"
import os, sys, hashlib, subprocess, glob, time
from huggingface_hub import HfApi

OUT = sys.argv[1]
REPO = "jinmang2/ucf_crime"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
os.makedirs(OUT, exist_ok=True)

files = [s for s in HfApi().dataset_info(REPO, files_metadata=True).siblings
         if s.rfilename.endswith((".zip", ".txt")) or s.rfilename == "README.md"]
files.sort(key=lambda s: s.size or 0)  # small first, the two 34-38 GB parts last

# adopt partial files left by an earlier huggingface_hub run (their name carries the sha256)
for s in files:
    if s.lfs:
        part = os.path.join(OUT, s.rfilename + ".part")
        for inc in glob.glob(os.path.join(OUT, ".cache", "huggingface", "download", f"*.{s.lfs.sha256}.*.incomplete")):
            if os.path.getsize(inc) and (not os.path.exists(part) or os.path.getsize(inc) > os.path.getsize(part)):
                os.replace(inc, part)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


left = []
for s in files:
    dst = os.path.join(OUT, s.rfilename)
    if os.path.exists(dst) and os.path.getsize(dst) == s.size:
        continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part = dst + ".part"
    for attempt in range(100):
        # -f: an HTTP error (429, 5xx, expired link) must not append its error page to the partial file
        r = subprocess.run(["curl", "-s", "-f", "-L", "-C", "-", "--retry", "10", "--retry-delay", "30",
                            "--speed-time", "300", "--speed-limit", "1000", "-o", part, BASE + s.rfilename])
        if os.path.exists(part) and os.path.getsize(part) >= s.size:
            break
        print(s.rfilename, "curl exit", r.returncode, "have", os.path.getsize(part) if os.path.exists(part) else 0, "/", s.size, flush=True)
        time.sleep(60)
    else:  # still short after every attempt: keep the partial for the next run, never hash or delete it
        left.append(s.rfilename)
        continue
    if s.lfs and sha256(part) != s.lfs.sha256:
        print(s.rfilename, "SHA-256 MISMATCH: deleting partial, will redownload on next run", flush=True)
        os.remove(part)
        left.append(s.rfilename)
        continue
    os.replace(part, dst)
    print(s.rfilename, "ok", s.size, flush=True)
print("UCF-Crime pass finished;", f"{len(left)} file(s) still missing, rerun: {left}" if left else "all files verified", flush=True)
sys.exit(1 if left else 0)
