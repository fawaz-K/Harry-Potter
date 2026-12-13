"""Local BGE adapters. Keep large per-token arrays in binary form until upsert."""

import os
import tempfile
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from qdrant_client import models as m

from .chunking import offsets
from .config import digest


def weights(cfg, rerank=False):
    name, rev = (
        (cfg.rerank_model, cfg.rerank_revision) if rerank else (cfg.embed_model, cfg.embed_revision)
    )
    folder = Path(".runtime/models") / name.split("/")[-1] / rev
    if (folder / ("model.safetensors" if rerank else "pytorch_model.bin")).is_file():
        return str(folder.resolve())
    from huggingface_hub import snapshot_download

    return snapshot_download(
        name,
        revision=rev,
        allow_patterns=["*.json", "*.model", "*.pt", "model.safetensors", "pytorch_model.bin"],
        ignore_patterns=["onnx/*"],
    )


@dataclass
class Vector:
    dense: np.ndarray
    sparse: dict
    colbert: np.ndarray

    def __post_init__(self):
        self.dense = np.asarray(self.dense, dtype=np.float32)
        self.colbert = np.asarray(self.colbert, dtype=np.float32)
        sparse = {int(k): float(v) for k, v in self.sparse.items()}
        if (
            len(sparse) != len(self.sparse)
            or any(k < 0 for k in sparse)
            or self.dense.shape != (1024,)
            or self.colbert.ndim != 2
            or self.colbert.shape[1] != 1024
            or not len(self.colbert)
            or not all(
                np.isfinite(x).all() for x in (self.dense, self.colbert, list(sparse.values()))
            )
        ):
            raise ValueError("Invalid BGE-M3 representation")
        self.sparse = sparse

    def named(self):
        return dict(
            dense=self.dense.tolist(),
            sparse=m.SparseVector(indices=list(self.sparse), values=list(self.sparse.values())),
            colbert=self.colbert.tolist(),
        )


def _configure_flag_model(model):
    # FlagEmbedding sorts by token length before padding each batch. The generic
    # single-call advice doesn't apply here. Keep other tokenizer warnings enabled.
    model.tokenizer.deprecation_warnings["Asking-to-pad-a-fast-tokenizer"] = True
    return model


class BGE:
    def __init__(self, cfg):
        self.cfg = cfg
        self.folder = cfg.root / "vectors"
        self.folder.mkdir(exist_ok=True, parents=True)

    @cached_property
    def tokenizer(self):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(weights(self.cfg), use_fast=True)

    @cached_property
    def model(self):
        from FlagEmbedding import BGEM3FlagModel

        model = BGEM3FlagModel(weights(self.cfg), use_fp16=False, devices=self.cfg.device)
        return _configure_flag_model(model)

    def encode(self, texts):
        c = self.cfg
        outputs = []
        for start in range(0, len(texts), c.batch):
            batch = texts[start : start + c.batch]
            if any(
                not t.strip() or len(self.tokenizer(t)["input_ids"]) > c.max_length for t in batch
            ):
                raise ValueError("Empty or overlong BGE input. Refusing truncation.")
            paths = [
                self.folder / (digest([c.embed_model, c.embed_revision, t]) + ".npz") for t in batch
            ]
            missing = {p: t for p, t in zip(paths, batch) if not p.exists()}
            if missing:
                result = self.model.encode(
                    list(missing.values()),
                    batch_size=c.batch,
                    max_length=c.max_length,
                    return_dense=True,
                    return_sparse=True,
                    return_colbert_vecs=True,
                )
                for i, p in enumerate(missing):
                    v = Vector(
                        result["dense_vecs"][i],
                        result["lexical_weights"][i],
                        result["colbert_vecs"][i],
                    )
                    with tempfile.NamedTemporaryFile(dir=self.folder, delete=False) as tmp:
                        np.savez(
                            tmp, d=v.dense, c=v.colbert, k=list(v.sparse), w=list(v.sparse.values())
                        )
                    os.replace(tmp.name, p)
            for p in paths:
                with np.load(p, allow_pickle=False) as z:
                    outputs.append(Vector(z["d"], dict(zip(z["k"], z["w"])), z["c"]))
        return outputs

    def sentence_vectors(self, units):
        # Encode each sentence in full, splitting unusually long units before encoding.
        cap = self.cfg.max_length - 2
        parts = []
        for i, text in enumerate(units):
            while len(toks := offsets(self.tokenizer, text)) > cap:
                end = toks[cap - 1][1]
                parts.append((i, text[:end]))
                text = text[end:]
            if text.strip():
                parts.append((i, text))
        vs = np.zeros((len(units), 1024), np.float32)
        for a in range(0, len(parts), self.cfg.batch):
            batch = parts[a : a + self.cfg.batch]
            for (i, _), v in zip(batch, self.encode([t for _, t in batch]), strict=True):
                vs[i] += v.dense
        return vs / np.maximum(np.linalg.norm(vs, axis=1, keepdims=True), 1e-8)


class CrossEncoder:
    def __init__(self, cfg):
        self.cfg = cfg

    @cached_property
    def model(self):
        from FlagEmbedding import FlagReranker

        model = FlagReranker(weights(self.cfg, True), devices=self.cfg.device, use_fp16=False)
        return _configure_flag_model(model)

    def scores(self, pairs):
        if not pairs:
            return []
        c = self.cfg
        for q, p in pairs:
            if len(self.model.tokenizer(q, p)["input_ids"]) > c.max_length:
                raise ValueError("Rerank pair exceeds token limit")
        scores = np.atleast_1d(
            self.model.compute_score(
                pairs,
                batch_size=c.batch,
                max_length=c.max_length,
                query_max_length=c.max_length,
                normalize=True,
            )
        )
        if len(scores) != len(pairs) or not np.isfinite(scores).all():
            raise ValueError("Reranker output mismatch")
        return scores.tolist()
