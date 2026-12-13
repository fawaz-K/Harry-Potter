import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hp_rag import models


@pytest.mark.parametrize("adapter", [models.BGE, models.CrossEncoder])
def test_batch_padding_advice_is_local(adapter, monkeypatch, tmp_path):
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, tokenization_utils_base

    def tokenizer():
        return PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"[PAD]": 0, "a": 1})), pad_token="[PAD]"
        )

    def make_model(*args, **kwargs):
        return SimpleNamespace(tokenizer=tokenizer())

    flags = SimpleNamespace(BGEM3FlagModel=make_model, FlagReranker=make_model)
    monkeypatch.setitem(sys.modules, "FlagEmbedding", flags)
    monkeypatch.setattr(models, "weights", lambda *args: "fixture")
    cfg = SimpleNamespace(root=tmp_path, device="cpu")
    batch = [{"input_ids": [1]}, {"input_ids": [1, 1]}]
    with patch.object(tokenization_utils_base.logger, "warning_advice") as advice:
        padded = adapter(cfg).model.tokenizer.pad(batch)
        advice.assert_not_called()
        assert padded == tokenizer().pad(batch)
        advice.assert_called_once()
