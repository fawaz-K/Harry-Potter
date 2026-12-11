"""Time local FP32 BGE-M3 on previously indexed passages without modifying the index."""

import json
import os
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from hp_rag.chunking import hierarchy
from hp_rag.config import Settings, digest
from hp_rag.ingest import load
from hp_rag.models import BGE, Vector


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in this Python environment")
    print(torch.__version__, torch.cuda.get_device_name(0), flush=True)
    cfg = Settings(_env_file=None, device="cuda:0", gemini_enabled=False, root=Path("data"))
    version, chapters = load(cfg.root / "corpus/manifest.json")
    texts, references = [], []
    with tempfile.TemporaryDirectory() as scratch:
        encoder = BGE(cfg.model_copy(update={"root": Path(scratch)}))
        for _, children in hierarchy(chapters[0], version, "A", encoder, cfg):
            for child in children:
                text = child["original_text"]
                if len(encoder.tokenizer(text)["input_ids"]) < cfg.child * 0.95:
                    continue
                key = digest([cfg.embed_model, cfg.embed_revision, text])
                path = cfg.root / "vectors" / (key + ".npz")
                if not path.exists():
                    continue
                with np.load(path, allow_pickle=False) as saved:
                    references.append(
                        Vector(saved["d"], dict(zip(saved["k"], saved["w"])), saved["c"])
                    )
                texts.append(text)
                if len(texts) == cfg.batch:
                    break
            if len(texts) == cfg.batch:
                break
        if len(texts) != cfg.batch:
            raise RuntimeError("Need a full batch of cached first-chapter passages")
        bge = encoder.model
        seen = []

        def record_batch(module, args):
            seen.append(int(args[0]["input_ids"].shape[0]))

        hook = bge.model.register_forward_pre_hook(record_batch)
        torch.cuda.reset_peak_memory_stats()
        vectors = encoder.encode(texts)
        param = next(bge.model.parameters())
        if param.device != torch.device("cuda:0") or param.dtype != torch.float32:
            raise RuntimeError("BGE did not run on the requested device in FP32")
        max_errors = np.zeros(3)
        for old, new in zip(references, vectors, strict=True):
            sparse_delta = max(
                (
                    abs(old.sparse.get(k, 0) - new.sparse.get(k, 0))
                    for k in old.sparse.keys() | new.sparse.keys()
                ),
                default=0,
            )
            max_errors = np.maximum(
                max_errors,
                [
                    np.max(np.abs(old.dense - new.dense)),
                    sparse_delta,
                    np.max(np.abs(old.colbert - new.colbert)),
                ],
            )
        if max_errors.max() > 0.001:
            raise RuntimeError(f"Unexpected vector divergence: {max_errors}")
        timings = []
        for _ in range(3):
            torch.cuda.synchronize()
            start = time.perf_counter()
            bge.encode(
                texts,
                batch_size=cfg.batch,
                max_length=cfg.max_length,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=True,
            )
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - start)
        hook.remove()
        if not seen or set(seen) != {cfg.batch}:
            raise RuntimeError(f"Unexpected internal batches: {seen}")
        print(
            json.dumps(
                dict(
                    batch=cfg.batch,
                    dtype=str(param.dtype),
                    device=str(param.device),
                    max_abs_error_dense_sparse_colbert=max_errors.tolist(),
                    peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20),
                    median_batch_seconds=statistics.median(timings),
                    warm_chunks_per_second=cfg.batch / statistics.median(timings),
                )
            )
        )


if __name__ == "__main__":
    main()
