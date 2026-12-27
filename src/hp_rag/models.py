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
from .maintenance import trim_vectors
from .performance import add, placement, run_batched, timed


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
    colbert: np.ndarray | None

    def __post_init__(self):
        self.dense = np.asarray(self.dense, dtype=np.float32)
        if self.colbert is not None:
            self.colbert = np.asarray(self.colbert, dtype=np.float32)
        sparse = {int(k): float(v) for k, v in self.sparse.items()}
        if (
            len(sparse) != len(self.sparse)
            or any(k < 0 for k in sparse)
            or self.dense.shape != (1024,)
            or (self.colbert is not None and (
                self.colbert.ndim != 2 or self.colbert.shape[1] != 1024 or not len(self.colbert)
            ))
            or not all(
                np.isfinite(x).all() for x in (self.dense, list(sparse.values()),
                                              *([self.colbert] if self.colbert is not None else []))
            )
        ):
            raise ValueError("Invalid BGE-M3 representation")
        self.sparse = sparse

    def named(self):
        result = dict(
            dense=self.dense.tolist(),
            sparse=m.SparseVector(indices=list(self.sparse), values=list(self.sparse.values())),
        )
        if self.colbert is not None:
            result["colbert"] = self.colbert.tolist()
        return result


def _configure_flag_model(model):
    # FlagEmbedding sorts by token length before padding each batch. The generic
    # single-call advice doesn't apply here. Keep other tokenizer warnings enabled.
    model.tokenizer.deprecation_warnings["Asking-to-pad-a-fast-tokenizer"] = True
    return model


class BGE:
    @cached_property
    def execution(self):
        return placement(self.cfg, "embed")

    def __init__(self, cfg):
        self.cfg = cfg
        self.folder = cfg.root / "vectors" / "queries"
        self.folder.mkdir(exist_ok=True, parents=True)

    @cached_property
    def tokenizer(self):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(weights(self.cfg), use_fast=True)

    @cached_property
    def model(self):
        from FlagEmbedding import BGEM3FlagModel

        device, half = self.execution
        with timed("embed_load_s"):
            model = BGEM3FlagModel(weights(self.cfg), use_fp16=half, devices=device)
        return _configure_flag_model(model)

    def encode_query(self, texts, *, colbert=False):
        return self.encode(texts, colbert=colbert)

    def encode(self, texts, *, colbert=True):
        c = self.cfg
        outputs = []
        bypass = c.cold_vectors or c.workload == "index" or not c.query_cache_mb
        changed = False
        for start in range(0, len(texts), c.batch):
            batch = texts[start : start + c.batch]

            def path(t):
                key = [c.embed_model, c.embed_revision, t]
                if not colbert:
                    key.append("dense-sparse")
                if c.embed_fp16 or c.max_length != 1024:
                    key.extend([c.max_length, self.execution])
                return self.folder / (digest(key) + ".npz")

            paths = [path(t) for t in batch]
            missing = {p: t for p, t in zip(paths, batch) if bypass or not p.exists()}
            add("vector_hits", sum(p not in missing for p in paths))
            add("vector_misses", len(missing))
            if missing:
                with timed("embed_tokenize_s"):
                    if any(
                        not t.strip() or len(self.tokenizer(t)["input_ids"]) > c.max_length
                        for t in missing.values()
                    ):
                        raise ValueError("Empty or overlong BGE input. Refusing truncation.")
                result = run_batched(
                    self,
                    "embed",
                    lambda size: self.model.encode(
                        list(missing.values()),
                        batch_size=size,
                        max_length=c.max_length,
                        return_dense=True,
                        return_sparse=True,
                            return_colbert_vecs=colbert,
                    ),
                    c.batch,
                )
                for i, (p, t) in enumerate(missing.items()):
                    v = Vector(
                        result["dense_vecs"][i],
                        result["lexical_weights"][i],
                        result["colbert_vecs"][i] if colbert else None,
                    )
                    if bypass:
                        # Cold experiments must not replace persistent query vectors.
                        missing[p] = v
                        continue
                    with tempfile.NamedTemporaryFile(dir=self.folder, delete=False) as tmp:
                        np.savez(
                            tmp, d=v.dense, c=v.colbert if colbert else np.empty(0),
                            k=list(v.sparse), w=list(v.sparse.values())
                        )
                    os.replace(tmp.name, path(t))
                    changed = True
                if bypass:
                    outputs.extend(missing[p] for p in paths)
                    continue
                paths = [path(t) if p in missing else p for p, t in zip(paths, batch)]
            for p in paths:
                with np.load(p, allow_pickle=False) as z:
                    outputs.append(Vector(z["d"], dict(zip(z["k"], z["w"])),
                                          z["c"] if colbert else None))
                os.utime(p, None)
        if changed:
            trim_vectors(self.folder, c.query_cache_mb * 2**20, apply=True)
        return outputs

    def dense_only(self, texts):
        """Chunking and summaries require no sparse or token-level outputs."""
        c = self.cfg
        rows = []
        for i in range(0, len(texts), c.batch):
            batch = texts[i : i + c.batch]
            if any(
                not t.strip() or len(self.tokenizer(t)["input_ids"]) > c.max_length for t in batch
            ):
                raise ValueError("Invalid dense input. Refusing truncation.")
            output = run_batched(
                self,
                "embed",
                lambda size: self.model.encode(
                    batch,
                    batch_size=size,
                    max_length=c.max_length,
                    return_dense=True,
                    return_sparse=False,
                    return_colbert_vecs=False,
                ),
                c.batch,
            )
            vectors = np.asarray(output["dense_vecs"], dtype=np.float32)
            if vectors.shape != (len(batch), 1024) or not np.isfinite(vectors).all():
                raise ValueError("Invalid dense output")
            rows.extend(vectors)
        return rows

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
            for (i, _), v in zip(batch, self.dense_only([t for _, t in batch]), strict=True):
                vs[i] += v
        return vs / np.maximum(np.linalg.norm(vs, axis=1, keepdims=True), 1e-8)


class CrossEncoder:
    def __init__(self, cfg):
        self.cfg = cfg

    @cached_property
    def execution(self):
        return placement(self.cfg, "rerank")

    @cached_property
    def model(self):
        from FlagEmbedding import FlagReranker

        device, half = self.execution
        with timed("rerank_load_s"):
            model = FlagReranker(weights(self.cfg, True), devices=device, use_fp16=half)
        return _configure_flag_model(model)

    def scores(self, pairs):
        if not pairs:
            return []
        keys = list(map(tuple, pairs))
        unique = list(dict.fromkeys(keys))
        if len(unique) < len(keys):
            scores = dict(zip(unique, self.scores([list(p) for p in unique]), strict=True))
            return [scores[p] for p in keys]
        c = self.cfg

        def compute(size):
            model = self.model
            with timed("rerank_tokenize_s"):
                for q, p in pairs:
                    if len(model.tokenizer(q, p)["input_ids"]) > c.max_length:
                        raise ValueError("Rerank pair exceeds token limit")
            return model.compute_score(
                pairs,
                batch_size=size,
                max_length=c.max_length,
                query_max_length=c.max_length,
                normalize=True,
            )

        add("pairs_evaluated", len(pairs))
        scores = np.atleast_1d(run_batched(self, "rerank", compute, c.rerank_batch or c.batch))
        if len(scores) != len(pairs) or not np.isfinite(scores).all():
            raise ValueError("Reranker output mismatch")
        return scores.tolist()


def release(adapter):
    """Drop the cached Flag model between mutually exclusive workloads."""
    vars(adapter).pop("execution", None)
    if vars(adapter).pop("model", None) is not None:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
