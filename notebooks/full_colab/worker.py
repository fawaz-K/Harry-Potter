"""Read-only adapter for the two published full-corpus snapshots."""
import gc
import json
import sqlite3
import sys
from pathlib import Path
from contextlib import closing
from hp_rag import indexes
from hp_rag.config import Settings
from hp_rag.api import open_assistant
from hp_rag.ingest import load
from hp_rag.storage import build_id
from hp_rag.routing import Auxiliary
from qdrant_client import QdrantClient

NAME = 'hp_semantic__a9093146867620cead3a'
KEYS = {
    'raptor': '2be823e823869866fc092d292d6041b50e5f0de1b80d84ad1f03dc38e15b3253',
    'graph': '44ed4610e7f8ecce0acdbf77f704638cb4cb67a64785df8402a3c54c7892477f',
}


def published_keys(cfg, llm, kind, name):
    # Retrieval must use the original build identity even when inference uses 9B.
    if name != NAME or cfg.index_sample:
        raise ValueError("This export requires the complete original corpus")
    yield KEYS[kind]


def check(cfg):
    version, chapters = load(cfg.root / 'corpus/manifest.json')
    assert build_id(cfg, version) == NAME
    for path in ['parents.sqlite', 'auxiliary.sqlite', NAME+'.fts']:
        with closing(sqlite3.connect((cfg.root/path).resolve().as_uri()+'?mode=ro', uri=True)) as db:
            assert db.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
    with closing(QdrantClient(url=cfg.qdrant_url,timeout=120)) as client:
        assert client.info().version == '1.17.0'
        assert client.count('hp_semantic',exact=True).count == 7530
        assert client.count(NAME,exact=True).count == 7530
        assert any(a.alias_name=='hp_semantic' and a.collection_name==NAME for a in client.get_aliases().aliases)
        vec=client.scroll(NAME,limit=1,with_vectors=True)[0][0].vector
        assert {'dense','sparse','colbert'} <= set(vec)
    aux=Auxiliary(cfg,None,NAME)
    for kind,key in KEYS.items():
        s=aux.indexes[kind]
        assert len(s['leaves'])==7530 and s['meta']['kind']==kind
        assert key in [indexes.publication_key(NAME,s['meta'],0,x) for x in indexes.LAYOUTS[kind]]
        assert s['meta']['settings']['embed_revision']==cfg.embed_revision
    print(f'Checked 7 books, {len(chapters)} chapters, 7530 points, dense/sparse/ColBERT, lexical, parents, RAPTOR and GraphRAG.',flush=True)


def settings(**options):
    return Settings(_env_file=None,offline=True,llm_provider='qwen',qwen_model='qwen3.5:9b-q4_K_M',
        device='cuda:0',embed_fp16=True,rerank_fp16=True,rerank_batch=2,batch=2,
        allow_cpu_fallback=False,local_device='gpu',release_models=True,
        raptor_enabled=True,graph_enabled=True,strategy='enabled',
        local_context=8192,seconds=900,timeout=180,local_timeout=300,parallel_search=False,
        **options)


def answer(cfg,question,thread):
    with open_assistant(cfg) as bot:
        return bot.ask(question,thread)


if __name__=='__main__':
    indexes.read_keys=published_keys
    cfg=settings()
    if sys.argv[1]=='check':
        check(cfg)
    else:
        question,thread=json.loads(sys.stdin.readline())
        result=answer(cfg,question,thread)
        print('HP_RESULT '+json.dumps(result,default=str),flush=True)
