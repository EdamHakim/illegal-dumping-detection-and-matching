"""Complaint text features: multilingual CLIP text, or NLLB translation to English then the CLIP text tower."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from matching.data import text_key  # noqa: F401  (re-exported: the notebooks import keys from here)

NLLB_REPO = "facebook/nllb-200-distilled-600M"
NLLB33_REPO = "facebook/nllb-200-3.3B"
NLLB_ENCODERS = {"nllb_clip": NLLB_REPO, "nllb33_clip": NLLB33_REPO}  # encoder name -> translator
NLLB_CODES = {"fr": "fra_Latn", "aeb": "aeb_Arab"}
MCLIP_REPO = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
MCLIP_XLMR_REPO = "M-CLIP/XLM-Roberta-Large-Vit-B-32"


@torch.no_grad()
def translate(texts, lang, model, tokenizer, batch=16):
    if lang == "en":
        return list(texts)
    tokenizer.src_lang = NLLB_CODES[lang]
    bos = tokenizer.convert_tokens_to_ids("eng_Latn")
    out = []
    for i in range(0, len(texts), batch):
        enc = tokenizer(list(texts[i:i + batch]), return_tensors="pt", padding=True, truncation=True).to(model.device)
        gen = model.generate(**enc, forced_bos_token_id=bos, max_new_tokens=200)
        out += tokenizer.batch_decode(gen, skip_special_tokens=True)
    return out


def english_texts(comp, translate_fn):
    """The complaints with an `english` column: English copied, fr and aeb from `translate_fn(texts, lang)`."""
    english = pd.Series(comp.text.to_numpy(), index=comp.key.to_numpy(), dtype=object)
    for lang in ("fr", "aeb"):
        m = (comp.lang == lang).to_numpy()
        if m.any():
            english.loc[comp.key[m].to_numpy()] = translate_fn(list(comp.text[m]), lang)
    return pd.DataFrame({"key": comp.key.to_numpy(), "lang": comp.lang.to_numpy(), "text": comp.text.to_numpy(),
                         "english": english.loc[comp.key].to_numpy()})


@torch.no_grad()
def encode_clip_text(texts, model, processor, device, batch=64):
    out = []
    for i in range(0, len(texts), batch):
        enc = processor(text=list(texts[i:i + batch]), return_tensors="pt", padding=True, truncation=True).to(device)
        z = model.get_text_features(**enc)
        z = getattr(z, "pooler_output", z)
        out.append(torch.nn.functional.normalize(z.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def encode_mclip(texts, st_model, batch=64):
    return np.asarray(st_model.encode(list(texts), batch_size=batch, normalize_embeddings=True), np.float32)


def save_text(path, keys, emb):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, keys=np.array(keys, dtype=str), emb=np.asarray(emb).astype(np.float16))


def load_text(path):
    with np.load(path) as z:
        return dict(zip(z["keys"].tolist(), z["emb"].astype(np.float32)))
