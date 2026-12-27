"""Snapshot the published Qdrant collection. Prints the plan unless given --apply."""

import argparse

from qdrant_client import QdrantClient

from hp_rag.config import COLLECTION, Settings


def snapshot(client, apply=False):
    targets = [a.collection_name for a in client.get_aliases().aliases if a.alias_name == COLLECTION]
    if not targets:
        raise RuntimeError("No published index to snapshot")
    result = dict(collection=targets[0], existing=[s.name for s in client.list_snapshots(targets[0])])
    if apply:
        result["created"] = client.create_snapshot(targets[0], wait=True).name
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    cfg = Settings()
    # A full collection takes far longer than a query.
    client = QdrantClient(url=cfg.qdrant_url, timeout=3600)
    try:
        print(snapshot(client, args.apply))
    finally:
        client.close()


if __name__ == "__main__":
    main()
