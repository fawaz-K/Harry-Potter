"""Context-managed text entry point for applications."""

from contextlib import ExitStack, contextmanager
from threading import Lock

from qdrant_client import QdrantClient

from .chat import ChatSession
from .config import COLLECTION, Settings
from .conversation import saver
from .ingest import load
from .models import BGE, CrossEncoder
from .orchestration import Assistant
from .performance import pressure
from .providers import Providers
from .storage import Store, build_id

_lock = Lock()
_warm = None


@contextmanager
def adapters(cfg):
    global _warm
    if not cfg.warm_worker or cfg.performance_profile == "benchmark":
        yield BGE(cfg), CrossEncoder(cfg)
        return
    with _lock:
        if _warm and (_warm[0].cfg != cfg or pressure(cfg)):
            _warm = None
        if not _warm:
            _warm = BGE(cfg), CrossEncoder(cfg)
        try:
            yield _warm
        finally:
            if pressure(cfg):
                _warm = None


@contextmanager
def open_assistant(cfg: Settings | None = None, *, stream_callback=None):
    """Reuse a single session for sequential turns. Persists threads in SQLite."""
    cfg = cfg or Settings()
    version, chapters = load(cfg.root / "corpus" / "manifest.json")
    name = build_id(cfg, version)
    with ExitStack() as stack:
        client = QdrantClient(url=cfg.qdrant_url, timeout=cfg.timeout)
        stack.callback(client.close)
        if client.info().version != "1.17.0" or not any(
            a.alias_name == COLLECTION and a.collection_name == name
            for a in client.get_aliases().aliases
        ):
            raise RuntimeError("Expected the current published index on Qdrant 1.17.0")
        store = Store(cfg.root)
        stack.callback(store.db.close)
        checkpoint = saver(cfg)
        stack.callback(checkpoint.conn.close)
        providers = Providers(cfg, stream_callback)
        stack.callback(providers.close)
        model, ranker = stack.enter_context(adapters(cfg))
        yield Assistant(
            cfg,
            chapters,
            name,
            client,
            store,
            model,
            providers,
            ranker,
            checkpoint,
            session=ChatSession(model, ranker),
        )
