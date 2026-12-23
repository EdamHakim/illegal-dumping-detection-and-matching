import json
import shutil
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from detection.head import TemporalHead
from detection.train import HeadConfig, save_head
from inference import ActIndex, DumpingPipeline, _collect_videos, main as cli_main
from matching.model import FusionScorer, JointScorer
from matching.train import MatchConfig, save_matcher


def _make_bundle(tmp_path, det_arm="fusion_late", matcher_fusion="mid", encoder="nllb33_clip",
                 tau=0.0, use_det=False, as_zip=False, wrapped_zip=False, raw_work=False,
                 text_repo="facebook/nllb-200-3.3B"):
    root = tmp_path / "bundle_src"
    det_dir = root / "detection" if raw_work else root
    mat_dir = root / "matching" if raw_work else root
    det_dir.mkdir(parents=True, exist_ok=True)
    mat_dir.mkdir(parents=True, exist_ok=True)

    c_dim, v_dim = 8, 12
    if det_arm == "fusion_late":
        save_head(det_dir / "head_clip.pt", TemporalHead(c_dim, hidden=16), HeadConfig(hidden=16), 0.5, 0.0, c_dim)
        save_head(det_dir / "head_videomae.pt", TemporalHead(v_dim, hidden=16), HeadConfig(hidden=16), 0.5, 0.0, v_dim)
        late_cfg = {"tau": tau, "shift": 0.0, "weights": [0.5, 0.5]}
        (det_dir / "cv_fusion_late.json").write_text(json.dumps(late_cfg), encoding="utf-8")
        heads = ["head_clip.pt", "head_videomae.pt"]
    else:
        in_dim = c_dim if det_arm == "clip" else v_dim if det_arm == "videomae" else c_dim + v_dim
        split = c_dim if det_arm == "fusion_mid" else 0
        cfg = HeadConfig(hidden=16, split=split)
        save_head(det_dir / f"head_{det_arm}.pt", TemporalHead(in_dim, hidden=16, split=split), cfg, tau, 0.0, in_dim)
        heads = [f"head_{det_arm}.pt"]

    mcfg = MatchConfig(hidden=16, pool=2, fusion=matcher_fusion)
    if matcher_fusion == "early":
        matcher = JointScorer(c_dim, hidden=16)
    else:
        matcher = FusionScorer(c_dim, hidden=16, attend=(matcher_fusion == "mid"))
    matcher.alpha = 0.5
    thr = {"en": -10.0, "fr": -10.0, "aeb": 1e6}
    save_matcher(mat_dir / f"matcher_{encoder}.pt", matcher, mcfg, c_dim, encoder, use_det, thr)

    if raw_work:
        choices = {"main_text": encoder, "det": det_arm,
                   "encoders": {encoder: {"qvh": False, "fusion": matcher_fusion, "alpha": 0.5,
                                          "use_det": use_det, "thresholds": thr}}}
        (root / "matching_choices.json").write_text(json.dumps(choices), encoding="utf-8")
    else:
        manifest = {
            "version": 1,
            "detector": {"arm": det_arm, "heads": heads,
                         **({"fusion_late": late_cfg} if det_arm == "fusion_late" else {})},
            "matcher": {"encoder": encoder, "file": f"matcher_{encoder}.pt", "text_repo": text_repo},
            "backbones": {"clip": "openai/clip-vit-base-patch32",
                          "videomae": "MCG-NJU/videomae-base-finetuned-kinetics"},
        }
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    if wrapped_zip:
        outer = tmp_path / "wrapped"
        shutil.copytree(root, outer / "export")
        return shutil.make_archive(str(tmp_path / "o2-model-bundle-wrapped"), "zip", outer)
    if as_zip:
        return shutil.make_archive(str(tmp_path / "o2-model-bundle"), "zip", root)
    return root


@pytest.mark.parametrize("det_arm", ["clip", "videomae", "fusion_early", "fusion_mid", "fusion_late"])
def test_detect_features_all_arms(tmp_path, det_arm):
    bundle = _make_bundle(tmp_path, det_arm=det_arm, tau=0.0)
    rng = np.random.default_rng(0)
    cf = rng.normal(size=(20, 8)).astype(np.float32)
    vf = rng.normal(size=(19, 12)).astype(np.float32)
    with DumpingPipeline.from_bundle(bundle, device="cpu") as pipe:
        res = pipe.detect_features(clip_feats=cf, videomae_feats=vf)
        assert res["is_dump"] is True
        assert 0.0 <= res["score"] <= 1.0
        assert res["onset"] is not None
        expected_len = 20 if det_arm == "clip" else 19
        assert len(res["curve"]) == expected_len


@pytest.mark.parametrize("mode", ["dir", "zip", "wrapped_zip", "raw_work"])
def test_bundle_loading_modes_and_search(tmp_path, mode):
    bundle = _make_bundle(
        tmp_path, det_arm="fusion_late", matcher_fusion="mid",
        as_zip=(mode == "zip"), wrapped_zip=(mode == "wrapped_zip"), raw_work=(mode == "raw_work"),
    )
    rng = np.random.default_rng(1)
    cfeats = {f"vid{i}": rng.normal(size=(24, 8)).astype(np.float32) for i in range(3)}
    vfeats = {f"vid{i}": rng.normal(size=(24, 12)).astype(np.float32) for i in range(3)}
    vpaths = {f"vid{i}": f"/videos/vid{i}.mp4" for i in range(3)}

    with DumpingPipeline.from_bundle(bundle, device="cpu") as pipe:
        idx = pipe.index_features(cfeats, vfeats, video_paths=vpaths)
        assert len(idx.candidates) == 3 and len(idx.acts) == 3

        idx_dir = tmp_path / "saved_index"
        idx.save(idx_dir)
        idx2 = ActIndex.load(idx_dir)
        assert idx2.candidates.clip_id.tolist() == idx.candidates.clip_id.tolist()
        assert all(np.allclose(a, b, atol=1e-2) for a, b in zip(idx.acts, idx2.acts))

        q = rng.normal(size=8).astype(np.float32)
        table, is_match = pipe.search_embedding(q, "en", idx2, top_k=2)
        assert len(table) == 2 and is_match is True
        assert table.score.is_monotonic_decreasing
        assert table.video_path.str.startswith("/videos/").all()

        _, is_match_aeb = pipe.search_embedding(q, "aeb", idx2)
        assert is_match_aeb is False  # threshold for aeb set to 1e6

        with pytest.raises(ValueError, match="top_k must be >= 0"):
            pipe.search_embedding(q, "en", idx2, top_k=-1)


def test_duplicate_clip_id_preserves_video_path_attribution(tmp_path):
    bundle = _make_bundle(tmp_path, det_arm="clip", use_det=True)
    # Two rows share the same clip_id but point to distinct cameras with opposite act vectors
    cand = pd.DataFrame({
        "clip_id": ["clip001", "clip001"],
        "video_path": ["/cam1/clip001.mp4", "/cam2/clip001.mp4"],
        "onset": [2.0, 4.0],
        "det_prob": [0.9, 0.9],
    })
    act1 = np.ones((4, 8), np.float32)
    act2 = -np.ones((4, 8), np.float32)
    idx = ActIndex(candidates=cand, acts=[act1, act2])
    with DumpingPipeline.from_bundle(bundle, device="cpu") as pipe:
        table, _ = pipe.search_embedding(np.ones(8, np.float32), "en", idx)
        assert table["video_path"].tolist() == ["/cam1/clip001.mp4", "/cam2/clip001.mp4"]
        table_rev, _ = pipe.search_embedding(-np.ones(8, np.float32), "en", idx)
        assert table_rev["video_path"].tolist() == ["/cam2/clip001.mp4", "/cam1/clip001.mp4"]


def test_act_index_preserves_empty_paths_and_na_clip_ids(tmp_path):
    cand = pd.DataFrame({
        "clip_id": ["NA", "null", "vid1"],
        "video_path": ["", "", "/cam/vid1.mp4"],
        "onset": [1.0, 2.0, 3.0],
        "det_prob": [0.7, 0.8, 0.9],
    })
    acts = [np.ones((2, 8), np.float32) for _ in range(3)]
    idx = ActIndex(candidates=cand, acts=acts)
    idx.save(tmp_path / "idx")
    loaded = ActIndex.load(tmp_path / "idx")
    assert loaded.candidates["clip_id"].tolist() == ["NA", "null", "vid1"]
    assert loaded.candidates["video_path"].tolist() == ["", "", "/cam/vid1.mp4"]
    with pytest.raises(ValueError, match="length mismatch"):
        ActIndex(candidates=cand, acts=acts[:2]).save(tmp_path / "bad_idx")


def test_empty_act_index_roundtrip_and_short_circuit(tmp_path):
    bundle = _make_bundle(tmp_path, det_arm="clip", tau=1.1)  # impossible threshold -> 0 acts
    rng = np.random.default_rng(2)
    with DumpingPipeline.from_bundle(bundle, device="cpu") as pipe:
        idx = pipe.index_features({"v1": rng.normal(size=(10, 8)).astype(np.float32)})
        assert idx.candidates.empty and idx.acts == []
        idx.save(tmp_path / "empty_idx")
        idx2 = ActIndex.load(tmp_path / "empty_idx")
        assert idx2.candidates.empty and idx2.acts == []
        table, is_match = pipe.search_embedding(np.ones(8, np.float32), "en", idx2)
        assert table.empty and is_match is False
        assert list(table.columns) == ["clip_id", "onset", "score", "video_path"]
        # search_complaint on an empty index must not download/load HF models
        pipe.encode_complaint = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not encode"))
        table2, is_match2 = pipe.search_complaint("blue truck", "aeb", idx2)
        assert table2.empty and is_match2 is False and list(table2.columns) == ["clip_id", "onset", "score", "video_path"]


def test_bundle_security_rejects_traversal(tmp_path):
    # 1. Zip slip
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "nope")
    with pytest.raises(ValueError, match="Unsafe path"):
        DumpingPipeline.from_bundle(bad_zip, device="cpu")

    # 2. Manifest path traversal
    bundle = _make_bundle(tmp_path, det_arm="clip")
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    manifest["matcher"]["file"] = "../outside.pt"
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes bundle directory"):
        DumpingPipeline.from_bundle(bundle, device="cpu")

    # 3. Unknown detector arm
    manifest["matcher"]["file"] = "matcher_nllb33_clip.pt"
    manifest["detector"]["arm"] = "unknown_arm"
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported detector arm"):
        DumpingPipeline.from_bundle(bundle, device="cpu")


def test_detect_video_checks_file_exists_before_loading_backbones(tmp_path):
    bundle = _make_bundle(tmp_path, det_arm="fusion_late")
    with DumpingPipeline.from_bundle(bundle, device="cpu") as pipe:
        pipe._get_clip = lambda: (_ for _ in ()).throw(AssertionError("should not load clip"))
        pipe._get_videomae = lambda: (_ for _ in ()).throw(AssertionError("should not load videomae"))
        with pytest.raises(FileNotFoundError, match="Video not found"):
            pipe.detect_video(tmp_path / "missing.mp4")


def test_index_videos_disambiguates_stems_and_defers_clip_for_videomae(tmp_path, monkeypatch):
    bundle = _make_bundle(tmp_path, det_arm="videomae", tau=0.6)
    (tmp_path / "cam1").mkdir()
    (tmp_path / "cam2").mkdir()
    (tmp_path / "cam3.mp4").mkdir()  # directory with .mp4 suffix must be ignored
    v1 = tmp_path / "cam1" / "clip.mp4"
    v2 = tmp_path / "cam2" / "clip.mp4"
    v1.write_bytes(b"")
    v2.write_bytes(b"")
    assert _collect_videos([tmp_path]) == [v1, v2]

    extracted = []
    def fake_extract(path, bb, model, proc, device):
        extracted.append((Path(path).parent.name, bb))
        return np.ones((10, 8 if bb == "clip" else 12), np.float32)

    monkeypatch.setattr("inference.extract_video", fake_extract)
    with DumpingPipeline.from_bundle(bundle, device="cpu") as pipe:
        pipe._clip = ("cm", "cp")
        pipe._videomae = ("vm", "vp")
        # Make cam1 positive and cam2 negative via detect_features
        orig = pipe.detect_features
        calls = {"n": 0}
        def fake_detect(clip_feats=None, videomae_feats=None):
            calls["n"] += 1
            if calls["n"] == 1:
                return {"is_dump": True, "onset": 2.0, "score": 0.9, "curve": np.ones(10, np.float32)}
            return {"is_dump": False, "onset": None, "score": 0.1, "curve": np.zeros(10, np.float32)}
        pipe.detect_features = fake_detect
        idx = pipe.index_videos([v1, v2])
        # VideoMAE ran on both; CLIP ran ONLY on the positive cam1 video!
        assert extracted == [("cam1", "videomae"), ("cam1", "clip"), ("cam2", "videomae")]
        assert idx.candidates["clip_id"].tolist() == ["cam1/clip"]
        assert idx.candidates["video_path"].tolist() == [str(v1)]
        pipe.detect_features = orig


def test_encode_complaint_all_encoders_and_nllb_fallback(tmp_path, monkeypatch):
    # 1. NLLB: skips translation for en, translates aeb
    bundle = _make_bundle(tmp_path, det_arm="clip", encoder="nllb33_clip")
    calls = []
    monkeypatch.setattr("inference.translate", lambda texts, lang, m, t: calls.append(("tr", lang, texts)) or ["translated"])
    monkeypatch.setattr("inference.encode_clip_text", lambda texts, m, p, d: calls.append(("clip", texts)) or np.ones((1, 8), np.float32))
    with DumpingPipeline.from_bundle(bundle, device="cpu") as pipe:
        pipe._clip = ("m", "p")
        pipe._nllb = ("nm", "nt")
        e_en = pipe.encode_complaint("blue truck", lang="en")
        assert e_en.shape == (8,) and calls == [("clip", ["blue truck"])]
        calls.clear()
        e_aeb = pipe.encode_complaint("كميون أزرق", lang="aeb")
        assert e_aeb.shape == (8,) and calls == [("tr", "aeb", ["كميون أزرق"]), ("clip", ["translated"])]
        with pytest.raises(ValueError, match="lang must be one of"):
            pipe.encode_complaint("hola", lang="es")

    # 2. NLLB fallback warns and updates text_repo; explicit translator_repo does NOT fall back
    class _FakeModel:
        def to(self, d): return self
        def eval(self): return self

    loaded_repos = []
    fake_transformers = types.ModuleType("transformers")
    class _FakeSeq2Seq:
        @staticmethod
        def from_pretrained(repo, dtype=None):
            loaded_repos.append(repo)
            if repo == "facebook/nllb-200-3.3B":
                raise MemoryError("OOM")
            return _FakeModel()
    class _FakeTok:
        @staticmethod
        def from_pretrained(repo):
            return f"tok:{repo}"
    fake_transformers.AutoModelForSeq2SeqLM = _FakeSeq2Seq
    fake_transformers.AutoTokenizer = _FakeTok
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    with DumpingPipeline.from_bundle(bundle, device="cpu") as pipe:
        with pytest.warns(RuntimeWarning, match="falling back to facebook/nllb-200-distilled-1.3B"):
            _, tok = pipe._get_nllb()
        assert tok == "tok:facebook/nllb-200-distilled-1.3B"
        assert pipe.text_repo == "facebook/nllb-200-distilled-1.3B"

    with DumpingPipeline.from_bundle(bundle, device="cpu", translator_repo="facebook/nllb-200-3.3B") as pipe:
        with pytest.raises(MemoryError, match="OOM"):
            pipe._get_nllb()

    # 3. mclip & mclip_xlmr
    b_mclip = _make_bundle(tmp_path / "mc", det_arm="clip", encoder="mclip")
    monkeypatch.setattr("inference.encode_mclip", lambda texts, m: np.full((1, 8), 0.5, np.float32))
    with DumpingPipeline.from_bundle(b_mclip, device="cpu") as pipe:
        pipe._mclip = "stub"
        assert np.allclose(pipe.encode_complaint("salut", lang="fr"), 0.5)

    b_xlmr = _make_bundle(tmp_path / "xl", det_arm="clip", encoder="mclip_xlmr")
    class _FakeXLMR:
        def forward(self, texts, tok):
            return torch.zeros((1, 8), dtype=torch.float32)  # zero norm must not produce NaN
    with DumpingPipeline.from_bundle(b_xlmr, device="cpu") as pipe:
        pipe._mclip_xlmr = (_FakeXLMR(), "tok")
        v = pipe.encode_complaint("test", lang="en")
        assert v.shape == (8,) and np.isfinite(v).all()


def test_cli_subcommands(tmp_path, monkeypatch, capsys):
    bundle = _make_bundle(tmp_path, det_arm="clip", matcher_fusion="early", encoder="mclip", as_zip=True)
    # info
    cli_main(["info", "--bundle", str(bundle), "--device", "cpu"])
    out = json.loads(capsys.readouterr().out)
    assert out["detector_arm"] == "clip" and out["matcher_fusion"] == "early" and out["matcher_alpha"] == pytest.approx(0.5)

    # detect, index, search (with stubbed video/text encoders so no HF downloads happen)
    vid = tmp_path / "cam1.mp4"
    vid.write_bytes(b"")
    monkeypatch.setattr("inference.DumpingPipeline._get_clip", lambda self: ("m", "p"))
    monkeypatch.setattr("inference.DumpingPipeline._get_mclip", lambda self: "st")
    monkeypatch.setattr("inference.extract_video", lambda path, bb, m, p, d: np.ones((12, 8), np.float32))
    monkeypatch.setattr("inference.encode_mclip", lambda texts, m: np.ones((1, 8), np.float32))

    cli_main(["detect", "--bundle", str(bundle), "--device", "cpu", "--video", str(vid)])
    det_out = json.loads(capsys.readouterr().out)
    assert det_out["clip_id"] == "cam1" and det_out["is_dump"] is True

    idx_dir = tmp_path / "cli_idx"
    cli_main(["index", "--bundle", str(bundle), "--device", "cpu", "--videos", str(vid), "--out", str(idx_dir)])
    assert "Indexed 1 detected act(s)" in capsys.readouterr().out

    cli_main(["search", "--bundle", str(bundle), "--device", "cpu", "--index", str(idx_dir),
              "--lang", "en", "--text", "bags dumped", "--top-k", "3"])
    search_out = capsys.readouterr().out
    assert "match: YES" in search_out and "cam1" in search_out
