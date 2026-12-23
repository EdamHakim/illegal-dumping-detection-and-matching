"""Standalone PyTorch inference for an exported illegal-dumping detection & complaint matching bundle.

Usage (CLI):
    python inference.py info   --bundle o2-model-bundle.zip
    python inference.py detect --bundle o2-model-bundle.zip --video path/to/clip.mp4
    python inference.py index  --bundle o2-model-bundle.zip --videos path/to/videos/ --out act_index
    python inference.py search --bundle o2-model-bundle.zip --index act_index --lang aeb --text "..."
"""
import argparse
import json
import tempfile
import warnings
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import torch

from detection.backbones import CLIP_REPO, VIDEOMAE_REPO, extract_video, load_clip, load_videomae
from detection.train import decide, load_head, predict_curves
from matching.data import act_window, pool_steps
from matching.text import MCLIP_REPO, MCLIP_XLMR_REPO, NLLB_ENCODERS, encode_clip_text, encode_mclip, translate
from matching.train import load_matcher, search

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
VALID_DET_ARMS = ("clip", "videomae", "fusion_early", "fusion_mid", "fusion_late")
VALID_LANGS = ("en", "fr", "aeb")
NLLB_FALLBACK = {"facebook/nllb-200-3.3B": "facebook/nllb-200-distilled-1.3B"}
SEARCH_COLS = ["clip_id", "onset", "score", "video_path"]


def _safe_bundle_path(root, rel):
    """Resolve `rel` strictly inside `root`, rejecting absolute paths and `..` traversal."""
    root_resolved = Path(root).resolve()
    rel_path = Path(rel)
    if rel_path.is_absolute():
        raise ValueError(f"Bundle path must be relative: {rel!r}")
    target = (root_resolved / rel_path).resolve()
    if not target.is_relative_to(root_resolved):
        raise ValueError(f"Bundle path escapes bundle directory: {rel!r}")
    return target


def _extract_zip_safe(zip_path, dst_dir):
    dst_resolved = Path(dst_dir).resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            member = PurePosixPath(info.filename.replace("\\", "/"))
            if member.is_absolute() or ".." in member.parts:
                raise ValueError(f"Unsafe path in zip archive: {info.filename!r}")
            dest = (dst_resolved / Path(*member.parts)).resolve()
            if not dest.is_relative_to(dst_resolved):
                raise ValueError(f"Unsafe path in zip archive: {info.filename!r}")
        zf.extractall(dst_resolved)


@dataclass
class ActIndex:
    """Detected dumping acts and their pooled CLIP act windows, ready for complaint search."""

    candidates: pd.DataFrame
    acts: list

    def save(self, out_dir):
        if len(self.candidates) != len(self.acts):
            raise ValueError(f"candidates ({len(self.candidates)}) and acts ({len(self.acts)}) length mismatch")
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.candidates.to_csv(out / "candidates.csv", index=False)
        arrays = {str(i): np.asarray(a, np.float16) for i, a in enumerate(self.acts)}
        np.savez_compressed(out / "acts.npz", **arrays)

    @classmethod
    def load(cls, out_dir):
        out = Path(out_dir)
        candidates = pd.read_csv(
            out / "candidates.csv",
            dtype={"clip_id": str, "video_path": str},
            keep_default_na=False,
        )
        for col in ("onset", "det_prob"):
            if col in candidates.columns:
                candidates[col] = pd.to_numeric(candidates[col], errors="coerce")
        with np.load(out / "acts.npz") as z:
            if len(z.files) != len(candidates):
                raise ValueError(f"acts.npz has {len(z.files)} arrays but candidates.csv has {len(candidates)} rows")
            acts = [z[str(i)].astype(np.float32) for i in range(len(candidates))]
        return cls(candidates=candidates, acts=acts)


def _resolve_bundle(bundle_path):
    """Return (root_dir, manifest_dict, optional_tempdir) for a bundle zip, export folder, or Kaggle work folder."""
    path = Path(bundle_path)
    tmp = None
    try:
        if path.is_file() and path.suffix.lower() == ".zip":
            tmp = tempfile.TemporaryDirectory(prefix="o2_bundle_")
            _extract_zip_safe(path, tmp.name)
            root = Path(tmp.name)
            # Support zips that wrap files in a single top-level directory
            if not (root / "manifest.json").exists():
                children = [p for p in root.iterdir() if p.is_dir()]
                if len(children) == 1 and (children[0] / "manifest.json").exists():
                    root = children[0]
        elif path.is_dir():
            root = path
        else:
            raise FileNotFoundError(f"Bundle not found: {path}")

        manifest_file = root / "manifest.json"
        if manifest_file.exists():
            return root, json.loads(manifest_file.read_text(encoding="utf-8")), tmp

        # Fallback: raw Kaggle working directory containing detection/, matching/, matching_choices.json
        choices_file = root / "matching_choices.json"
        if choices_file.exists():
            ch = json.loads(choices_file.read_text(encoding="utf-8"))
            arm, enc = ch["det"], ch["main_text"]
            text_repos = {**NLLB_ENCODERS, "mclip": MCLIP_REPO, "mclip_xlmr": MCLIP_XLMR_REPO}
            det_info = {
                "arm": arm,
                "heads": ["detection/head_clip.pt", "detection/head_videomae.pt"]
                if arm == "fusion_late" else [f"detection/head_{arm}.pt"],
            }
            if arm == "fusion_late":
                late_path = _safe_bundle_path(root, "detection/cv_fusion_late.json")
                det_info["fusion_late"] = json.loads(late_path.read_text(encoding="utf-8"))
            manifest = {
                "version": 1,
                "detector": det_info,
                "matcher": {"encoder": enc, "file": f"matching/matcher_{enc}.pt", "text_repo": text_repos.get(enc, "")},
                "backbones": {"clip": CLIP_REPO, "videomae": VIDEOMAE_REPO},
            }
            return root, manifest, tmp

        raise FileNotFoundError(f"No manifest.json or matching_choices.json found in {path}")
    except Exception:
        if tmp is not None:
            tmp.cleanup()
        raise


def _unique_clip_ids(video_paths):
    """Return path.stem when unique, or parent/stem (and further suffix if needed) when stems collide."""
    paths = [Path(p) for p in video_paths]
    counts = Counter(p.stem for p in paths)
    seen = Counter()
    out = []
    for p in paths:
        cid = p.stem if counts[p.stem] == 1 else (f"{p.parent.name}/{p.stem}" if p.parent.name else p.stem)
        seen[cid] += 1
        out.append(cid if seen[cid] == 1 else f"{cid}#{seen[cid]}")
    return out


class DumpingPipeline:
    """Loads exported PyTorch detection head(s) and complaint matcher, lazy-loading HF backbones on demand."""

    def __init__(self, root, manifest, device="cpu", translator_repo=None, _tmp=None):
        self.root = Path(root)
        self.manifest = manifest
        self.device = device
        self.translator_repo = translator_repo
        self._tmp = _tmp

        det = manifest["detector"]
        self.det_arm = det["arm"]
        if self.det_arm not in VALID_DET_ARMS:
            raise ValueError(f"Unsupported detector arm: {self.det_arm!r} (expected one of {VALID_DET_ARMS})")

        if self.det_arm == "fusion_late":
            clip_head, _, _, _ = load_head(_safe_bundle_path(self.root, det["heads"][0]), device)
            vm_head, _, _, _ = load_head(_safe_bundle_path(self.root, det["heads"][1]), device)
            self.det_heads = {"clip": clip_head, "videomae": vm_head}
            late = det.get("fusion_late") or json.loads(
                _safe_bundle_path(self.root, "cv_fusion_late.json").read_text(encoding="utf-8")
            )
            self.tau = float(late["tau"])
            self.shift = float(late["shift"])
            self.late_weights = tuple(float(w) for w in late.get("weights", (0.5, 0.5)))
        else:
            head, _, tau, shift = load_head(_safe_bundle_path(self.root, det["heads"][0]), device)
            self.det_heads = {self.det_arm: head}
            self.tau = float(tau)
            self.shift = float(shift)
            self.late_weights = (1.0,)

        mat = manifest["matcher"]
        self.matcher, self.matcher_cfg, meta = load_matcher(_safe_bundle_path(self.root, mat["file"]), device)
        self.text_encoder = meta["encoder"]
        self.use_det = meta["use_det"]
        self.thresholds = meta["thresholds"]
        self.text_repo = translator_repo or mat.get("text_repo", "")
        self.backbones_cfg = manifest.get("backbones", {"clip": CLIP_REPO, "videomae": VIDEOMAE_REPO})

        # Lazy-loaded frozen backbones
        self._clip = None
        self._videomae = None
        self._mclip = None
        self._nllb = None
        self._mclip_xlmr = None

    @classmethod
    def from_bundle(cls, bundle_path, device=None, translator_repo=None):
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if device in (None, "auto") else device
        root, manifest, tmp = _resolve_bundle(bundle_path)
        try:
            return cls(root, manifest, device=dev, translator_repo=translator_repo, _tmp=tmp)
        except Exception:
            if tmp is not None:
                tmp.cleanup()
            raise

    def close(self):
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _get_clip(self):
        if self._clip is None:
            self._clip = load_clip(self.device, self.backbones_cfg.get("clip", CLIP_REPO))
        return self._clip

    def _get_videomae(self):
        if self._videomae is None:
            self._videomae = load_videomae(self.device, self.backbones_cfg.get("videomae", VIDEOMAE_REPO))
        return self._videomae

    def _get_mclip(self):
        if self._mclip is None:
            from sentence_transformers import SentenceTransformer
            self._mclip = SentenceTransformer(self.text_repo or MCLIP_REPO, device=self.device)
        return self._mclip

    def _get_nllb(self):
        if self._nllb is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            repo = self.text_repo or NLLB_ENCODERS[self.text_encoder]
            dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32
            try:
                model = AutoModelForSeq2SeqLM.from_pretrained(repo, dtype=dtype).to(self.device).eval()
            except (OSError, RuntimeError, MemoryError) as err:
                if repo not in NLLB_FALLBACK or self.translator_repo is not None:
                    raise
                fallback = NLLB_FALLBACK[repo]
                warnings.warn(f"Could not load {repo} ({err}); falling back to {fallback}", RuntimeWarning, stacklevel=2)
                repo = fallback
                model = AutoModelForSeq2SeqLM.from_pretrained(repo, dtype=dtype).to(self.device).eval()
                self.text_repo = repo
            tok = AutoTokenizer.from_pretrained(repo)
            self._nllb = (model, tok)
        return self._nllb

    def _get_mclip_xlmr(self):
        if self._mclip_xlmr is None:
            import transformers
            from multilingual_clip import pt_multilingual_clip
            repo = self.text_repo or MCLIP_XLMR_REPO
            model = pt_multilingual_clip.MultilingualCLIP.from_pretrained(repo).eval()
            tok = transformers.AutoTokenizer.from_pretrained(repo)
            self._mclip_xlmr = (model, tok)
        return self._mclip_xlmr

    def _act_repr(self, clip_feats, onset):
        w = act_window(np.asarray(clip_feats, np.float32), onset)
        return pool_steps(w, self.matcher_cfg.pool) if self.matcher_cfg.pool > 1 else w

    def detect_features(self, clip_feats=None, videomae_feats=None):
        """Run the exported detector head(s) on precomputed 0.5 s step features."""
        arm = self.det_arm
        if arm == "clip":
            if clip_feats is None:
                raise ValueError("clip_feats is required for detector arm 'clip'")
            curve = predict_curves(self.det_heads["clip"], {"x": clip_feats}, ["x"], self.device)["x"]
        elif arm == "videomae":
            if videomae_feats is None:
                raise ValueError("videomae_feats is required for detector arm 'videomae'")
            curve = predict_curves(self.det_heads["videomae"], {"x": videomae_feats}, ["x"], self.device)["x"]
        elif arm in ("fusion_early", "fusion_mid"):
            if clip_feats is None or videomae_feats is None:
                raise ValueError(f"Both clip_feats and videomae_feats are required for detector arm '{arm}'")
            n = min(len(clip_feats), len(videomae_feats))
            fused = np.concatenate([clip_feats[:n], videomae_feats[:n]], axis=1).astype(np.float32)
            curve = predict_curves(self.det_heads[arm], {"x": fused}, ["x"], self.device)["x"]
        elif arm == "fusion_late":
            if clip_feats is None or videomae_feats is None:
                raise ValueError("Both clip_feats and videomae_feats are required for detector arm 'fusion_late'")
            c_clip = predict_curves(self.det_heads["clip"], {"x": clip_feats}, ["x"], self.device)["x"]
            c_vm = predict_curves(self.det_heads["videomae"], {"x": videomae_feats}, ["x"], self.device)["x"]
            n = min(len(c_clip), len(c_vm))
            w0, w1 = self.late_weights
            curve = (w0 * c_clip[:n] + w1 * c_vm[:n]).astype(np.float32)
        else:
            raise ValueError(f"Unsupported detector arm: {arm}")

        is_dump, onset = decide(curve, self.tau, self.shift)
        return {
            "is_dump": bool(is_dump),
            "onset": None if np.isnan(onset) else float(onset),
            "score": float(np.max(curve)),
            "curve": curve,
        }

    def detect_video(self, video_path, include_clip_feats=False):
        """Extract features from a video file and run dumping detection."""
        path = Path(video_path)
        if not path.is_file():
            raise FileNotFoundError(f"Video not found: {path}")
        need_clip = include_clip_feats or self.det_arm in ("clip", "fusion_early", "fusion_mid", "fusion_late")
        need_vm = self.det_arm in ("videomae", "fusion_early", "fusion_mid", "fusion_late")
        clip_feats = extract_video(path, "clip", *self._get_clip(), self.device) if need_clip else None
        vm_feats = extract_video(path, "videomae", *self._get_videomae(), self.device) if need_vm else None
        res = self.detect_features(clip_feats=clip_feats, videomae_feats=vm_feats)
        res["clip_id"] = path.stem
        res["video_path"] = str(path)
        if include_clip_feats:
            res["clip_feats"] = clip_feats
        return res

    def index_features(self, clip_feats_by_id, videomae_feats_by_id=None, video_paths=None):
        """Detect dumping acts from precomputed feature dicts and build a searchable ActIndex."""
        rows, acts = [], []
        vm_map = videomae_feats_by_id or {}
        vp_map = video_paths or {}
        for clip_id, c_feat in clip_feats_by_id.items():
            res = self.detect_features(clip_feats=c_feat, videomae_feats=vm_map.get(clip_id))
            if not res["is_dump"]:
                continue
            rows.append({
                "clip_id": str(clip_id),
                "video_path": str(vp_map.get(clip_id, "")),
                "onset": res["onset"],
                "det_prob": res["score"],
            })
            acts.append(self._act_repr(c_feat, res["onset"]))
        cols = ["clip_id", "video_path", "onset", "det_prob"]
        return ActIndex(candidates=pd.DataFrame(rows, columns=cols), acts=acts)

    def index_videos(self, video_paths):
        """Run detection over a list of videos and build a searchable ActIndex of detected acts."""
        paths = [Path(p) for p in video_paths]
        clip_ids = _unique_clip_ids(paths)
        rows, acts = [], []
        defer_clip = self.det_arm == "videomae"
        for p, cid in zip(paths, clip_ids):
            res = self.detect_video(p, include_clip_feats=not defer_clip)
            if not res["is_dump"]:
                continue
            clip_feats = extract_video(p, "clip", *self._get_clip(), self.device) if defer_clip else res["clip_feats"]
            rows.append({
                "clip_id": cid,
                "video_path": res["video_path"],
                "onset": res["onset"],
                "det_prob": res["score"],
            })
            acts.append(self._act_repr(clip_feats, res["onset"]))
        cols = ["clip_id", "video_path", "onset", "det_prob"]
        return ActIndex(candidates=pd.DataFrame(rows, columns=cols), acts=acts)

    def encode_complaint(self, text, lang="en"):
        """Encode one citizen complaint ('en', 'fr', or 'aeb') into the matcher's text embedding space."""
        if lang not in VALID_LANGS:
            raise ValueError(f"lang must be one of {VALID_LANGS}; got {lang!r}")
        if self.text_encoder == "mclip":
            return encode_mclip([text], self._get_mclip())[0]
        if self.text_encoder in NLLB_ENCODERS:
            english = text if lang == "en" else translate([text], lang, *self._get_nllb())[0]
            return encode_clip_text([english], *self._get_clip(), self.device)[0]
        if self.text_encoder == "mclip_xlmr":
            model, tok = self._get_mclip_xlmr()
            with torch.no_grad():
                e = model.forward([text], tok).numpy().astype(np.float32)
            return (e / np.linalg.norm(e, axis=1, keepdims=True).clip(1e-12))[0]
        raise ValueError(f"Unsupported text encoder: {self.text_encoder}")

    def search_embedding(self, text_emb, lang, index, top_k=None):
        """Rank indexed acts against a precomputed complaint embedding and return (ranked_df, is_match)."""
        if lang not in self.thresholds:
            raise ValueError(f"No threshold for lang {lang!r}; available: {sorted(self.thresholds)}")
        if top_k is not None and top_k < 0:
            raise ValueError(f"top_k must be >= 0; got {top_k}")
        if not len(index.candidates):
            return pd.DataFrame(columns=SEARCH_COLS), False
        # Pass unique row indices through search() so duplicate clip_ids never cross-contaminate video_path.
        indexed = index.candidates.reset_index(drop=True).assign(clip_id=np.arange(len(index.candidates)))
        table, is_match = search(
            text_emb, lang, self.matcher, indexed, index.acts,
            self.thresholds, self.device, use_det=self.use_det,
        )
        row_idx = table["clip_id"].to_numpy(int)
        src = index.candidates.reset_index(drop=True)
        table["clip_id"] = src["clip_id"].iloc[row_idx].to_numpy()
        table["video_path"] = src["video_path"].iloc[row_idx].to_numpy() if "video_path" in src.columns else ""
        if top_k is not None:
            table = table.head(top_k)
        return table, is_match

    def search_complaint(self, text, lang, index, top_k=None):
        """Encode a complaint and rank all detected acts in `index`."""
        if lang not in VALID_LANGS:
            raise ValueError(f"lang must be one of {VALID_LANGS}; got {lang!r}")
        if lang not in self.thresholds:
            raise ValueError(f"No threshold for lang {lang!r}; available: {sorted(self.thresholds)}")
        if top_k is not None and top_k < 0:
            raise ValueError(f"top_k must be >= 0; got {top_k}")
        if not len(index.candidates):
            return pd.DataFrame(columns=SEARCH_COLS), False
        return self.search_embedding(self.encode_complaint(text, lang=lang), lang, index, top_k=top_k)

    def summary(self):
        return {
            "detector_arm": self.det_arm,
            "tau": self.tau,
            "shift": self.shift,
            "text_encoder": self.text_encoder,
            "text_repo": self.text_repo,
            "matcher_fusion": self.matcher_cfg.fusion,
            "matcher_alpha": float(self.matcher.alpha),
            "matcher_pool": self.matcher_cfg.pool,
            "use_det": self.use_det,
            "thresholds": self.thresholds,
            "device": str(self.device),
        }


def _collect_videos(inputs):
    paths = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in VIDEO_EXTS))
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(f"Video path not found: {p}")
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description="Illegal dumping detection and complaint matching inference.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--bundle", required=True, help="Path to o2-model-bundle.zip or extracted bundle directory.")
        p.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'.")
        p.add_argument("--translator-repo", default=None, help="Optional HF repo override for NLLB translation.")

    add_common(sub.add_parser("info", help="Print metadata of an exported model bundle."))

    p_det = sub.add_parser("detect", help="Detect dumping and onset in a single video.")
    add_common(p_det)
    p_det.add_argument("--video", required=True, help="Path to a video file.")

    p_idx = sub.add_parser("index", help="Run detection over videos and save a searchable act index.")
    add_common(p_idx)
    p_idx.add_argument("--videos", nargs="+", required=True, help="Video files or directories.")
    p_idx.add_argument("--out", required=True, help="Output directory for the act index.")

    p_src = sub.add_parser("search", help="Match a complaint against a saved act index.")
    add_common(p_src)
    p_src.add_argument("--index", required=True, help="Directory created by `inference.py index`.")
    p_src.add_argument("--lang", required=True, choices=list(VALID_LANGS), help="Complaint language.")
    p_src.add_argument("--text", required=True, help="Citizen complaint text.")
    p_src.add_argument("--top-k", type=int, default=5, help="Number of top candidates to print.")

    args = ap.parse_args(argv)
    with DumpingPipeline.from_bundle(args.bundle, device=args.device, translator_repo=args.translator_repo) as pipe:
        if args.cmd == "info":
            print(json.dumps(pipe.summary(), indent=2))
        elif args.cmd == "detect":
            res = pipe.detect_video(args.video)
            out = {k: v for k, v in res.items() if k != "curve"}
            print(json.dumps(out, indent=2))
        elif args.cmd == "index":
            videos = _collect_videos(args.videos)
            idx = pipe.index_videos(videos)
            idx.save(args.out)
            print(f"Indexed {len(idx.candidates)} detected act(s) from {len(videos)} video(s) -> {args.out}")
        elif args.cmd == "search":
            idx = ActIndex.load(args.index)
            table, is_match = pipe.search_complaint(args.text, args.lang, idx, top_k=args.top_k)
            print("match:", "YES" if is_match else "NO (flag for site visit)")
            if len(table):
                print(table.to_string(index=False))
            else:
                print("(no detected acts in index)")


if __name__ == "__main__":
    main()
