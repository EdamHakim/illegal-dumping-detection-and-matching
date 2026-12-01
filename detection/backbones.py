"""Frozen backbones: CLIP ViT-B/32 (one frame per step) and VideoMAE v1 Kinetics (16 frames per step)."""
import os
from pathlib import Path

import numpy as np
import torch

from detection.sampling import clip_frame_indices, read_frames, save_features, step_times, video_meta

CLIP_REPO = "openai/clip-vit-base-patch32"
VIDEOMAE_REPO = "MCG-NJU/videomae-base-finetuned-kinetics"
DIMS = {"clip": 512, "videomae": 768}


def remap_videomae_state(sd, target_keys):
    """The checkpoint stores q_bias/v_bias. transformers 4.x owns those names; 5.x expects query/key/value.bias."""
    if any(k.endswith("q_bias") for k in target_keys):
        return sd
    out = {}
    for k, v in sd.items():
        if k.endswith("attention.attention.q_bias"):
            b = k[: -len("q_bias")]
            out[b + "query.bias"] = v
            out[b + "value.bias"] = sd[b + "v_bias"]
            if b + "key.bias" in target_keys:  # 5.x before 5.20 has a key bias; VideoMAE trained none
                out[b + "key.bias"] = torch.zeros_like(v)
        elif not k.endswith("attention.attention.v_bias"):
            out[k] = v
    return out


def load_videomae(device, repo=VIDEOMAE_REPO):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
    model = VideoMAEForVideoClassification.from_pretrained(repo)
    raw = load_file(hf_hub_download(repo, "model.safetensors"))
    model.load_state_dict(remap_videomae_state(raw, set(model.state_dict())), strict=True)
    return model.to(device).eval(), VideoMAEImageProcessor.from_pretrained(repo)


def load_clip(device, repo=CLIP_REPO):
    from transformers import CLIPModel, CLIPProcessor
    return CLIPModel.from_pretrained(repo).to(device).eval(), CLIPProcessor.from_pretrained(repo)


def _tensor(z):
    return getattr(z, "pooler_output", z)  # transformers 5 may return an output object


@torch.no_grad()
def extract_video(path, backbone, model, processor, device, batch=16):
    fps, n_frames, duration = video_meta(path)
    times = step_times(duration)
    if backbone == "clip":
        idx = [min(round(t * fps), n_frames - 1) for t in times]
    else:
        idx = [clip_frame_indices(t, fps, n_frames) for t in times]
    flat = np.concatenate([np.atleast_1d(i) for i in idx])
    frames = read_frames(path, flat)  # one decode pass per video
    per = 1 if backbone == "clip" else 16
    out = []
    for s in range(0, len(times), batch):
        chunk = frames[s * per:(s + batch) * per]
        if backbone == "clip":
            x = processor(images=chunk, return_tensors="pt").pixel_values.to(device)
            z = _tensor(model.get_image_features(pixel_values=x))
        else:
            clips = [chunk[j:j + 16] for j in range(0, len(chunk), 16)]
            x = processor(clips, return_tensors="pt").pixel_values.to(device)
            z = model(pixel_values=x, output_hidden_states=True).hidden_states[-1].mean(1)
        out.append(z.float().cpu().numpy())
    return np.concatenate(out)


def _complete(path):
    try:
        with np.load(path) as z:
            return "features" in z.files
    except Exception:
        return False


def extract_all(clip_paths, out_dir, fn):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for clip, path in clip_paths.items():
        if _complete(out_dir / f"{clip}.npz"):
            continue
        tmp = out_dir / f"{clip}.tmp.npz"
        save_features(tmp, fn(Path(path)))
        os.replace(tmp, out_dir / f"{clip}.npz")
        done.append(clip)
    return done


@torch.no_grad()
def kinetics_top5(model, processor, path, device):
    _, n, _ = video_meta(path)
    frames = read_frames(path, np.linspace(0, n - 1, 16).astype(int))
    x = processor(frames, return_tensors="pt").pixel_values.to(device)
    p = model(pixel_values=x).logits.softmax(-1)[0]
    v, i = p.topk(5)
    return [(model.config.id2label[int(k)], round(float(s), 3)) for s, k in zip(v, i)]
