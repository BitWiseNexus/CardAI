"""
FAISS vector store — local, file-based, zero-infra semantic search.

Responsibilities:
- Embed a composite card text (name + issuer + benefits + description)
- Build and persist a FAISS flat index
- Search the index for top-k semantically similar cards given a query

Three properties this module has to guarantee, learned the hard way:

1. **Atomic persistence.** The index and its metadata are one pickle written
   via os.replace(). They used to be two separate files written in sequence,
   so a search landing between the two writes got a new index with old
   metadata and returned the wrong card (or raised IndexError).
2. **Cheap rebuilds.** Embeddings are cached by content hash, so re-indexing
   after the agent adds three cards costs three embedding calls, not N.
3. **Asymmetric embeddings.** Documents are embedded with
   task_type=RETRIEVAL_DOCUMENT and queries with RETRIEVAL_QUERY, which is
   what gemini-embedding-001 is trained for.
"""

from __future__ import annotations

import hashlib
import logging
import os
import pickle
import threading
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types

from app.models import UNLIMITED

load_dotenv()
log = logging.getLogger("vector_store")

# Lazy import FAISS so the app starts even if faiss-cpu isn't installed yet
try:
    import faiss  # type: ignore
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    log.warning("faiss-cpu not installed — vector search unavailable")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

EMBED_MODEL = "models/gemini-embedding-001"
EMBED_DIM = 3072
EMBED_BATCH_SIZE = 32

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
STORE_PATH = DATA_DIR / "vector_store.pkl"      # index + metadata, written atomically
EMBED_CACHE_PATH = DATA_DIR / "embed_cache.pkl"  # {content_hash: vector}

# Legacy split-file layout (pre-atomic-write). Removed on the next build.
_LEGACY_PATHS = (DATA_DIR / "faiss.index", DATA_DIR / "faiss_metadata.pkl")

_lock = threading.Lock()
_cached_store: tuple[Any, list[dict[str, Any]]] | None = None
_cached_stamp: tuple[int, int] | None = None  # (st_mtime_ns, st_size)


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def _client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY not set — embeddings unavailable")
    return genai.Client(api_key=api_key)


def _embed_raw(texts: list[str], task_type: str) -> list[list[float]]:
    """Call the embedding API, degrading to one-at-a-time if a batch is rejected."""
    client = _client()
    config = genai_types.EmbedContentConfig(
        task_type=task_type,
        output_dimensionality=EMBED_DIM,
    )
    vectors: list[list[float]] = []

    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        try:
            response = client.models.embed_content(
                model=EMBED_MODEL, contents=batch, config=config
            )
            vectors.extend(list(emb.values) for emb in response.embeddings)
        except Exception as exc:  # noqa: BLE001 — some model/SDK combos reject batches
            log.warning("Batch embed of %d text(s) failed (%s) — falling back to single", len(batch), exc)
            for text in batch:
                response = client.models.embed_content(
                    model=EMBED_MODEL, contents=text, config=config
                )
                vectors.append(list(response.embeddings[0].values))

    return vectors


def _normalise(arr: np.ndarray) -> np.ndarray:
    """L2-normalise so inner product == cosine similarity (enables IndexFlatIP)."""
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.where(norms == 0, 1, norms)


def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
    """Embed strings, returning a normalised float32 array of shape (len(texts), EMBED_DIM)."""
    if not texts:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    arr = np.array(_embed_raw(texts, task_type), dtype=np.float32)
    return _normalise(arr)


# ---------------------------------------------------------------------------
# Card → embedding text
# ---------------------------------------------------------------------------

def card_embed_text(card: dict[str, Any]) -> str:
    """
    Build the text that actually gets embedded.

    The description alone was not enough: a query for "HDFC Regalia Gold" only
    matched if the description happened to repeat the card's name, which
    agent-extracted descriptions often don't. Name, issuer and the headline
    benefits are part of what users search for, so they belong in the vector.
    """
    parts: list[str] = [
        f"{card.get('name', '')} — {card.get('issuer', '')}",
        "Indian credit card (INR)" if card.get("region") == "IN" else "US credit card (USD)",
    ]

    if card.get("reward_type"):
        parts.append(f"{card['reward_type']} card")
    if card.get("reward_rate_description"):
        parts.append(str(card["reward_rate_description"]))

    fee = card.get("annual_fee")
    if fee is not None:
        parts.append("no annual fee, lifetime free" if float(fee) == 0 else f"annual fee {fee}")

    if card.get("lounge_access"):
        parts.append("airport lounge access")
    for key, label in (
        ("domestic_lounge_access", "domestic lounge visits"),
        ("international_lounge_access", "international lounge visits"),
    ):
        visits = card.get(key)
        if visits == UNLIMITED:
            parts.append(f"unlimited {label}")
        elif visits:  # 0 means "no allowance" — not worth a token
            parts.append(f"{visits} {label}")
    if card.get("fuel_surcharge_waiver"):
        parts.append("fuel surcharge waiver")
    if card.get("milestone_benefits"):
        parts.append(f"milestone benefits: {card['milestone_benefits']}")

    for column, label in (
        ("travel_multiplier", "travel"), ("dining_multiplier", "dining"),
        ("groceries_multiplier", "groceries"), ("gas_multiplier", "fuel"),
        ("online_shopping_mult", "online shopping"),
    ):
        try:
            rate = float(card.get(column) or 1)
        except (TypeError, ValueError):
            continue
        if rate > 1:
            parts.append(f"{rate:g}x rewards on {label}")

    parts.append(str(card.get("description") or ""))
    return "\n".join(p for p in parts if p and p.strip())


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Atomic persistence
# ---------------------------------------------------------------------------

def _atomic_write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
    os.replace(tmp, path)  # atomic on POSIX and on Windows (same volume)


def _load_embed_cache() -> dict[str, list[float]]:
    if not EMBED_CACHE_PATH.exists():
        return {}
    try:
        cache = pickle.loads(EMBED_CACHE_PATH.read_bytes())
        return cache if isinstance(cache, dict) else {}
    except Exception as exc:  # noqa: BLE001 — a corrupt cache is only a cost problem
        log.warning("Embedding cache unreadable (%s) — starting fresh", exc)
        return {}


# ---------------------------------------------------------------------------
# Index lifecycle
# ---------------------------------------------------------------------------

def build_index(cards: list[dict[str, Any]]) -> int:
    """
    Rebuild the FAISS index from card dicts (as returned by db.get_all_cards).

    Only cards whose embedding text changed since the last build are sent to
    the embedding API; everything else is served from the on-disk vector
    cache. Returns the number of vectors indexed.
    """
    if not FAISS_AVAILABLE:
        raise RuntimeError("faiss-cpu is not installed")

    usable = [c for c in cards if (c.get("name") or c.get("description"))]
    if not usable:
        # Refuse to blow away a good index because of a transient empty read.
        log.warning("build_index called with no usable cards — keeping existing index")
        return 0

    texts = [card_embed_text(c) for c in usable]
    hashes = [_content_hash(t) for t in texts]

    cache = _load_embed_cache()
    missing = [(h, t) for h, t in zip(hashes, texts) if h not in cache]
    # Same card can appear twice in one batch; embed each unique text once
    unique_missing = list(dict(missing).items())

    if unique_missing:
        log.info(
            "Embedding %d new/changed card(s); %d served from cache",
            len(unique_missing), len(usable) - len(unique_missing),
        )
        vectors = embed_texts([t for _, t in unique_missing], task_type="RETRIEVAL_DOCUMENT")
        for (h, _), vec in zip(unique_missing, vectors):
            cache[h] = vec.tolist()
    else:
        log.info("All %d card embedding(s) already cached — no API calls", len(usable))

    matrix = _normalise(np.array([cache[h] for h in hashes], dtype=np.float32))

    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(matrix)

    # Drop cache entries no longer referenced by any card
    cache = {h: cache[h] for h in set(hashes)}

    _atomic_write(EMBED_CACHE_PATH, cache)
    _atomic_write(STORE_PATH, {
        "version": 2,
        "dim": EMBED_DIM,
        "index_bytes": faiss.serialize_index(index).tobytes(),
        "metadata": usable,
    })

    for legacy in _LEGACY_PATHS:
        legacy.unlink(missing_ok=True)

    global _cached_store, _cached_stamp
    with _lock:
        _cached_store = None
        _cached_stamp = None

    log.info("FAISS index built with %d vectors → %s", index.ntotal, STORE_PATH)
    return index.ntotal


def load_index() -> tuple[Any, list[dict[str, Any]]]:
    """
    Load the persisted index, reusing the in-memory copy unless the file changed.

    Re-reading a 3072-dim index from disk on every query was pure waste; the
    stat() check keeps a hot copy while still picking up agent rebuilds.
    """
    global _cached_store, _cached_stamp

    if not FAISS_AVAILABLE:
        raise RuntimeError("faiss-cpu is not installed")
    if not STORE_PATH.exists():
        raise FileNotFoundError(f"No vector store at {STORE_PATH}. Run build_index() first.")

    stat = STORE_PATH.stat()
    stamp = (stat.st_mtime_ns, stat.st_size)

    with _lock:
        if _cached_store is not None and _cached_stamp == stamp:
            return _cached_store

        payload = pickle.loads(STORE_PATH.read_bytes())
        if payload.get("dim") != EMBED_DIM:
            raise ValueError(
                f"Vector store dimension {payload.get('dim')} != {EMBED_DIM}; rebuild required"
            )
        index = faiss.deserialize_index(
            np.frombuffer(payload["index_bytes"], dtype=np.uint8)
        )
        metadata: list[dict[str, Any]] = payload["metadata"]
        if index.ntotal != len(metadata):
            raise ValueError(
                f"Vector store is inconsistent: {index.ntotal} vectors vs {len(metadata)} rows"
            )

        _cached_store = (index, metadata)
        _cached_stamp = stamp
        log.info("Loaded FAISS index with %d vectors", index.ntotal)
        return _cached_store


def index_stats() -> dict[str, Any]:
    """Index size and freshness — surfaced on /health."""
    try:
        index, metadata = load_index()
        return {"vectors": int(index.ntotal), "cards": len(metadata)}
    except Exception as exc:  # noqa: BLE001
        return {"vectors": 0, "cards": 0, "error": str(exc)}


def search(
    query: str,
    top_k: int = 5,
    region: str | None = None,
    min_score: float = 0.0,
) -> list[dict[str, Any]]:
    """
    Embed *query* and return the top_k most similar cards.

    When *region* is given the search over-fetches and filters, so a
    region-locked query gets top_k results from that region rather than
    top_k global results that happen to include one or two.
    """
    index, metadata = load_index()
    if index.ntotal == 0:
        return []

    fetch_k = min(index.ntotal, top_k * 4 if region else top_k)
    query_vec = embed_texts([query], task_type="RETRIEVAL_QUERY")
    distances, indices = index.search(query_vec, fetch_k)

    results: list[dict[str, Any]] = []
    for score, idx in zip(distances[0], indices[0]):
        if idx < 0 or idx >= len(metadata):  # FAISS pads short result sets with -1
            continue
        if score < min_score:
            continue
        card = dict(metadata[idx])
        card["similarity_score"] = float(score)
        results.append(card)

    if region:
        in_region = [c for c in results if (c.get("region") or "US") == region]
        # Fall back to cross-region hits only when the region has nothing
        results = in_region or results

    log.info("Vector search for '%s' returned %d result(s)", query[:60], min(len(results), top_k))
    return results[:top_k]


# ---------------------------------------------------------------------------
# CLI helper: rebuild the index from Supabase
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s — %(message)s")
    from app.db import get_all_cards  # noqa: E402 — conditional import for CLI use

    log.info("Fetching all cards from Supabase to rebuild FAISS index…")
    total = build_index(get_all_cards())
    log.info("Done — %d vectors.", total)
