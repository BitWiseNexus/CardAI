"""
CardAI — FastAPI application entry point.

Endpoints:
  GET  /health          → liveness check + LLM provider / index status
  GET  /api/cache/stats → how many responses are cached (quota audit)
  POST /api/cache/clear → flush the response cache (admin)
  POST /api/chat        → session-aware hybrid RAG chatbot with SSE streaming
  POST /api/ingest      → trigger scraper + upsert + FAISS rebuild (admin)

Pipeline per message:
  1. Local regex router      → intent + region + card type (0 API calls)
  2. Web search agent        → Tavily + LLM extraction, only when the query is
                               about cards AND that (region, card type) slice
                               is stale. Time-boxed and single-flighted.
  3. Hybrid retrieval        → Supabase SQL filter + FAISS vector search
  4. Streaming generation    → multi-provider LLM chain (Groq → Cerebras → Gemini)

Quota-conservation measures
────────────────────────────
1. Local regex router    → 0 LLM calls for intent classification
2. Chit-chat gate        → "hi"/"thanks"/follow-ups never trigger a web search
3. Response cache        → repeated identical queries cost 0 API calls
4. Provider failover     → rate-limited providers are skipped automatically
5. Scoped search cache   → Tavily fires at most once per region+card-type per TTL
6. Embedding cache       → only new/changed cards are re-embedded
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app import db, llm, vector_store
from app.agent import fetch_cards_for_query
from app.models import ChatRequest, SearchQuery
from app.router import classify_intent, format_context_for_prompt, is_chitchat, retrieve

load_dotenv()
log = logging.getLogger("main")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

# How long the whole search-agent step may take before we give up and answer
# from whatever is already in the database.
AGENT_TIMEOUT = float(os.environ.get("SEARCH_AGENT_TIMEOUT", "45"))
GENERATION_MAX_TOKENS = int(os.environ.get("GENERATION_MAX_TOKENS", "4096"))
MAX_SESSIONS = int(os.environ.get("MAX_SESSIONS", "1000"))
MAX_HISTORY_TURNS = 20


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_: FastAPI):
    # Fresh deploys have no vector store on disk (it's gitignored). If the DB
    # already holds cards, build it once at boot so semantic search works
    # immediately. Embeddings are content-cached, so a warm disk costs nothing.
    try:
        vector_store.load_index()
        log.info("Vector store loaded: %s", vector_store.index_stats())
    except Exception:  # noqa: BLE001 — missing/corrupt/outdated store, rebuild from DB
        try:
            cards = await asyncio.to_thread(db.get_all_cards)
            if cards:
                log.info("Building vector store from %d DB card(s)…", len(cards))
                await asyncio.to_thread(vector_store.build_index, cards)
        except Exception as exc:  # noqa: BLE001
            log.warning("Startup index build skipped: %s", exc)
    yield


app = FastAPI(
    title="CardAI",
    description="Real-Time Multi-Region Credit Card Search Agent & Hybrid RAG Chatbot",
    version="1.1.0",
    lifespan=lifespan,
)

ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:3000"
    ).split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    # No cookies or Authorization headers are used; keeping credentials off
    # means a misconfigured origin list can't leak an authenticated session.
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Admin-Key"],
)


def _require_admin(x_admin_key: str | None) -> None:
    """
    Admin endpoints require ADMIN_API_KEY via the X-Admin-Key header.

    Fails closed: if the key isn't configured the endpoint is disabled rather
    than public. Set ALLOW_INSECURE_ADMIN=1 for local development.
    """
    expected = os.environ.get("ADMIN_API_KEY")
    if not expected:
        if os.environ.get("ALLOW_INSECURE_ADMIN") == "1":
            log.warning("Admin endpoint served without a key (ALLOW_INSECURE_ADMIN=1)")
            return
        raise HTTPException(
            status_code=503,
            detail="Admin endpoints are disabled: set ADMIN_API_KEY "
                   "(or ALLOW_INSECURE_ADMIN=1 for local development).",
        )
    if x_admin_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Key header")


# In-memory session store, bounded LRU. Only a fallback: the client normally
# sends its own history, which keeps this process stateless across restarts.
_sessions: OrderedDict[str, list[dict]] = OrderedDict()

# Response cache: {cache_key: full_response_text}, FIFO-capped.
_response_cache: OrderedDict[str, str] = OrderedDict()
RESPONSE_CACHE_MAX = int(os.environ.get("RESPONSE_CACHE_MAX", "500"))

# One in-flight web search per (region, card_type). Without this, N concurrent
# users on a stale slice each fired their own Tavily + extraction + reindex.
_search_locks: dict[tuple[str, str], asyncio.Lock] = {}


def _cache_store(key: str, value: str) -> None:
    if len(_response_cache) >= RESPONSE_CACHE_MAX:
        _response_cache.popitem(last=False)
    _response_cache[key] = value


def _cache_key(user_message: str, region: str | None, history: list[dict]) -> str:
    """
    Cache identity for a reply.

    The history digest matters: keyed on the question alone, a follow-up like
    "what about the second one?" collided across unrelated conversations and
    replayed a stranger's answer. First-turn questions still share a key, which
    is where the cache earns its keep (suggestion chips, common queries).
    """
    recent = "|".join(
        f"{m['role']}:{m['content'][:200]}" for m in history[-4:]
    )
    normalized = f"{region or 'AUTO'}|{user_message.strip().lower()}|{recent}"
    return hashlib.md5(normalized.encode()).hexdigest()


def _session_history(session_id: str) -> list[dict]:
    history = _sessions.get(session_id)
    if history is None:
        history = []
        _sessions[session_id] = history
        if len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)
    else:
        _sessions.move_to_end(session_id)
    return history


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are CardAI, an expert financial advisor for credit cards in the United States and India.

Regional expertise:
- US cards: annual fees in USD, APR ranges, signup bonuses (miles/points/cashback), Priority Pass lounge access
- India cards: joining and annual fees in INR, reward points (not miles), fuel surcharge waivers, domestic + international lounge access, milestone benefits, LTF (lifetime free) cards

Guidelines:
1. Answer ONLY from the provided card data — never invent fees, rewards, or benefits.
2. If a fact is absent from the card data, say "not disclosed" rather than guessing.
   Never describe a card as having no annual fee unless the data explicitly says the fee is none.
3. Always state the currency (USD/INR) alongside any fee or value.
4. For Indian cards, give joining fee and annual fee separately when both are known,
   and mention spend-based waivers where the data records them.
5. Only discuss APR when the data provides one. Most Indian cards in this dataset have no
   APR recorded — do not report 0% interest.
6. Present comparisons as markdown tables with the currency labelled in the header.
7. When comparing across regions, note that they serve different markets and are not directly comparable.
8. End with a "Bottom line:" recommendation.
9. If no relevant cards were found, say so plainly and suggest what the user could specify.
"""

# ---------------------------------------------------------------------------
# Streaming generation via the multi-provider LLM chain
# ---------------------------------------------------------------------------

async def stream_generation(
    user_message: str,
    history: list[dict],
    context_block: str,
    cache_k: str,
) -> AsyncGenerator[str, None]:
    """
    Stream SSE chunks from the LLM provider chain (Groq → Cerebras → Gemini).
    Rate-limited providers fail over automatically inside llm.stream_chat.
    Caches the complete response so duplicate queries are free.
    """
    if cache_k in _response_cache:
        log.info("Cache HIT for query: %s", user_message[:60])
        _response_cache.move_to_end(cache_k)
        yield _sse({"token": _response_cache[cache_k], "cached": True})
        yield "data: [DONE]\n\n"
        return

    messages: list[dict] = [
        {
            "role": "user",
            "content": f"[RETRIEVED CARD DATA — use as factual source]\n\n{context_block}",
        },
        {
            "role": "assistant",
            "content": "Understood. I will base my response on the retrieved card data above "
                       "and will not state any fact it does not contain.",
        },
    ]
    for msg in history[-MAX_HISTORY_TURNS:]:
        messages.append({
            "role": "user" if msg["role"] == "user" else "assistant",
            "content": msg["content"],
        })
    messages.append({"role": "user", "content": user_message})

    accumulated: list[str] = []
    try:
        async for token in llm.stream_chat(
            messages,
            system=SYSTEM_PROMPT,
            temperature=0.3,
            max_tokens=GENERATION_MAX_TOKENS,
        ):
            accumulated.append(token)
            yield _sse({"token": token})

        _cache_store(cache_k, "".join(accumulated))
        yield "data: [DONE]\n\n"
    except Exception as exc:  # noqa: BLE001
        log.error("Generation failed: %s", exc)
        # `partial` tells the client tokens already arrived, so it appends a
        # notice instead of replacing the half-written answer with an error.
        yield _sse({"error": str(exc), "partial": bool(accumulated)})
        yield "data: [DONE]\n\n"


# ---------------------------------------------------------------------------
# Search agent step
# ---------------------------------------------------------------------------

async def _run_search_agent(search_query: SearchQuery) -> int:
    """
    Refresh card data for this query, at most one search per slice at a time.
    Returns the number of fresh cards fetched. Never raises.
    """
    key = (search_query.region.value, search_query.card_type_hint or "_generic")
    lock = _search_locks.setdefault(key, asyncio.Lock())

    async with lock:
        # A concurrent request may have just refreshed this slice; the cache
        # check inside fetch_cards_for_query will then short-circuit.
        try:
            cards = await asyncio.wait_for(
                fetch_cards_for_query(search_query), timeout=AGENT_TIMEOUT
            )
            return len(cards)
        except asyncio.TimeoutError:
            log.warning("Search agent exceeded %.0fs for %s — answering from cache", AGENT_TIMEOUT, key)
        except Exception as exc:  # noqa: BLE001
            log.error("Search agent error (continuing with cached data): %s", exc)
        return 0


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "service": "CardAI",
        "version": app.version,
        "cached_responses": len(_response_cache),
        "active_sessions": len(_sessions),
        "llm_providers": llm.provider_status(),
        "search_agent": bool(os.environ.get("TAVILY_API_KEY")),
        "vector_store": vector_store.index_stats(),
    }


@app.get("/api/cache/stats")
async def cache_stats() -> dict:
    return {
        "cached_entries": len(_response_cache),
        "max_entries": RESPONSE_CACHE_MAX,
        "active_sessions": len(_sessions),
    }


@app.post("/api/cache/clear")
async def cache_clear(x_admin_key: str | None = Header(default=None)) -> dict:
    _require_admin(x_admin_key)
    _response_cache.clear()
    return {"cleared": True}


@app.post("/api/chat")
async def chat(request: ChatRequest) -> StreamingResponse:
    session_id   = request.session_id or "default"
    user_message = request.messages[-1].content
    ui_region    = request.region  # 'US' | 'IN' | 'BOTH' | None

    # The client sends its own transcript, so a server restart, a second
    # instance, or a "New chat" on the frontend can't desync the conversation.
    # The in-memory store is only used when the client sends a bare message.
    client_history = [
        {"role": m.role, "content": m.content}
        for m in request.messages[:-1]
        if m.role in ("user", "assistant") and m.content.strip()
    ]
    history = client_history if client_history else list(_session_history(session_id))

    async def _event_generator() -> AsyncGenerator[str, None]:
        # 1. Classify locally (0 API calls) — done once and reused by retrieval
        decision = classify_intent(user_message, region_override=ui_region)
        cache_k = _cache_key(user_message, ui_region, history)
        cached = cache_k in _response_cache

        # 2. Refresh card data, but only when it can actually help: a cached
        #    answer needs no new data, and "thanks" is not a card question.
        if not cached and decision.is_card_query:
            yield _sse({"stage": "search", "message": "Checking live card data…"})
            fetched = await _run_search_agent(SearchQuery(
                raw_query=user_message,
                region=decision.region,
                card_type_hint=decision.card_type,
                numeric_filters={},
            ))
            if fetched:
                yield _sse({"stage": "search", "message": f"Found {fetched} card(s) — indexing…"})

        # 3. Hybrid retrieval (SQL + FAISS) over the now-fresh database.
        #    A bare "hi" needs no cards, and running it cost an embedding call.
        if is_chitchat(user_message):
            context_block = (
                "The user sent a greeting rather than a question about cards. "
                "Reply briefly, introduce yourself as CardAI, and invite them to "
                "ask about credit cards. Do not list or invent any cards."
            )
        else:
            if not cached:
                yield _sse({"stage": "retrieve", "message": "Searching card database…"})
            try:
                retrieval = await retrieve(
                    user_message, region_override=ui_region, decision=decision
                )
                context_block = format_context_for_prompt(retrieval)
            except Exception as exc:  # noqa: BLE001
                log.error("Retrieval failed: %s", exc)
                context_block = (
                    "The card database is temporarily unavailable. Tell the user you "
                    "cannot look up card data right now and do not answer from memory."
                )

        if not cached:
            yield _sse({"stage": "generate", "message": "Writing answer…"})

        # 4. Stream generation through the provider chain
        collected: list[str] = []
        async for chunk in stream_generation(user_message, history, context_block, cache_k):
            if chunk != "data: [DONE]\n\n":
                try:
                    payload = json.loads(chunk[6:].strip())
                    if "token" in payload:
                        collected.append(payload["token"])
                except (json.JSONDecodeError, ValueError):
                    pass
            yield chunk

        # Server-side history is a best-effort backstop; the client's copy is
        # authoritative, so an aborted stream can't corrupt the conversation.
        full_response = "".join(collected)
        if full_response:
            stored = _session_history(session_id)
            stored.append({"role": "user", "content": user_message})
            stored.append({"role": "assistant", "content": full_response})
            del stored[: max(0, len(stored) - MAX_HISTORY_TURNS * 2)]

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Admin: ingest
# ---------------------------------------------------------------------------

class IngestRequest(BaseModel):
    url: str
    rebuild_index: bool = True


@app.post("/api/ingest")
async def ingest(req: IngestRequest, x_admin_key: str | None = Header(default=None)) -> dict:
    _require_admin(x_admin_key)
    try:
        from scripts.scraper import scrape  # deferred to avoid circular import
    except ImportError as exc:
        # Playwright is a dev-only dependency; production uses the search agent
        raise HTTPException(
            status_code=501,
            detail="Static scraper unavailable (playwright not installed). "
                   "Card data is ingested automatically by the web search agent.",
        ) from exc

    start  = time.perf_counter()
    result = await scrape(req.url)

    if result.errors and not result.cards:
        raise HTTPException(status_code=502, detail=f"Scrape failed: {result.errors}")

    # These are blocking DB / embedding calls — keep them off the event loop
    # so a long ingest doesn't stall every concurrent chat request.
    upserted = await asyncio.to_thread(db.upsert_cards, result.cards)

    indexed = 0
    if req.rebuild_index:
        all_cards = await asyncio.to_thread(db.get_all_cards)
        indexed = await asyncio.to_thread(vector_store.build_index, all_cards)

    return {
        "scraped_cards":  len(result.cards),
        "upserted_rows":  len(upserted),
        "indexed_vectors": indexed,
        "elapsed_seconds": round(time.perf_counter() - start, 2),
        "errors":         result.errors,
    }
