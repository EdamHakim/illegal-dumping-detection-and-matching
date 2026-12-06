import pandas as pd
import pytest

from matching.metrics import chrf, chrf_table
from matching.text import NLLB_ENCODERS, english_texts


def test_english_texts_translates_only_fr_and_aeb():
    comp = pd.DataFrame({"key": ["k1|en", "k1|fr", "k1|aeb"], "lang": ["en", "fr", "aeb"], "text": ["a", "b", "c"]})
    tr = english_texts(comp, lambda t, l: [f"{l}:{x}" for x in t])
    assert tr.english.tolist() == ["a", "fr:b", "aeb:c"]
    assert list(tr.columns) == ["key", "lang", "text", "english"]


def test_nllb_encoders_name_both_translators():
    assert NLLB_ENCODERS == {"nllb_clip": "facebook/nllb-200-distilled-600M", "nllb33_clip": "facebook/nllb-200-3.3B"}


def test_chrf_bounds():
    assert chrf(["the cat"], ["the cat"]) == pytest.approx(100.0)
    assert chrf(["xyz"], ["abc"]) == 0.0
    assert 0 < chrf(["the cat sat"], ["the cat sits"]) < 100


def test_chrf_table_skips_missing_original():
    tr = pd.DataFrame({"key": ["v|true|1|en", "v|true|1|fr", "w|true|1|fr"], "lang": ["en", "fr", "fr"],
                       "english": ["a bag", "a bag", "x"]})
    assert chrf_table(tr)["fr"] == pytest.approx(100.0)
