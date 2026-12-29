"""
PostgreSQL / Supabase connector.

Handles:
- A cached Supabase client
- Upserting CreditCard records (resiliently — one bad row can't drop a batch)
- Executing dynamic filter queries built by the RAG router
- The search agent's per-(region, card_type) cache ledger

The canonical DDL lives in docs/schema.sql; run scripts/migrate.py to apply it.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from dotenv import load_dotenv
from supabase import create_client, Client

from app.models import CreditCard, Region

load_dotenv()
log = logging.getLogger("db")

CARDS_TABLE = "credit_cards"
SEARCH_CACHE_TABLE = "search_cache"
GENERIC_CARD_TYPE = "_generic"

_client: Client | None = None
_client_lock = threading.Lock()

# When the search_cache table is missing we fall back to the data_fetched_at
# heuristic rather than probing it on every request. The suppression is a
# cooldown, not a permanent latch: a server started before docs/schema.sql was
# applied used to disable the ledger for its whole lifetime, so searches kept
# running against the coarse region-wide TTL and never recorded themselves.
_search_cache_retry_after: float = 0.0
SEARCH_CACHE_RETRY_SECONDS = 300.0


def _search_cache_usable() -> bool:
    return time.monotonic() >= _search_cache_retry_after


def _suppress_search_cache(exc: Exception) -> None:
    global _search_cache_retry_after
    first_time = _search_cache_usable()
    _search_cache_retry_after = time.monotonic() + SEARCH_CACHE_RETRY_SECONDS
    if first_time:
        log.warning(
            "search_cache unavailable (%s) — using the data_fetched_at fallback and "
            "retrying in %.0fs. Apply docs/schema.sql (python -m scripts.migrate) "
            "to enable per-card-type caching.", exc, SEARCH_CACHE_RETRY_SECONDS,
        )


def get_client() -> Client:
    """Return a cached, authenticated Supabase client. Raises if env vars are missing."""
    global _client
    if _client is not None:
        return _client

    with _client_lock:
        if _client is None:
            url = os.environ.get("SUPABASE_URL")
            # The anon key is public by design, so RLS treats this backend like
            # any stranger when it is used. Writes need the service-role key,
            # which bypasses RLS and must never reach the frontend.
            key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
            if not key:
                key = os.environ.get("SUPABASE_ANON_KEY")
                if key:
                    log.warning(
                        "SUPABASE_SERVICE_ROLE_KEY not set — using the anon key. "
                        "Writes fail once row-level security is enabled."
                    )
            if not url or not key:
                raise EnvironmentError(
                    "SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set in your .env file."
                )
            _client = create_client(url, key)
    return _client


# ---------------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------------

def _card_to_row(card: CreditCard) -> dict[str, Any]:
    """
    Flatten a CreditCard into a DB row.

    None values are written as SQL NULL on purpose: "fee not disclosed" must
    not become "fee is zero", which is how the bot ended up calling paid cards
    free.
    """
    m = card.reward_multipliers
    return {
        "name": card.name,
        "issuer": card.issuer,
        "annual_fee": card.annual_fee,
        "regular_apr_low": card.regular_apr_low,
        "regular_apr_high": card.regular_apr_high,
        "signup_bonus": card.signup_bonus,
        "signup_bonus_value_usd": card.signup_bonus_value_usd,
        "signup_bonus_value_local": card.signup_bonus_value_local,
        "travel_multiplier": m.travel,
        "dining_multiplier": m.dining,
        "groceries_multiplier": m.groceries,
        "gas_multiplier": m.gas,
        "online_shopping_mult": m.online_shopping,
        "other_multiplier": m.other,
        "lounge_access": card.lounge_access,
        "foreign_transaction_fee": card.foreign_transaction_fee,
        "credit_score_required": card.credit_score_required,
        "source_url": card.source_url,
        "description": card.description,
        "region": card.region.value,
        "currency": card.currency,
        "reward_type": card.reward_type,
        "reward_rate_description": card.reward_rate_description,
        "fuel_surcharge_waiver": card.fuel_surcharge_waiver,
        "domestic_lounge_access": card.domestic_lounge_access,
        "international_lounge_access": card.international_lounge_access,
        "milestone_benefits": card.milestone_benefits,
        "joining_fee": card.joining_fee,
        "fuel_multiplier": m.fuel,
        "utilities_multiplier": m.utilities,
        "emi_multiplier": m.emi_transactions,
        "data_fetched_at": datetime.now(timezone.utc).isoformat(),
    }


_known_columns: set[str] | None = None


def known_columns() -> set[str] | None:
    """
    Columns that actually exist on credit_cards, discovered once from a sample row.

    Lets the app run against a database where docs/schema.sql hasn't been
    applied yet: newer fields are dropped from the write instead of failing the
    whole upsert with "column does not exist". Returns None if it can't tell,
    in which case we write everything and let the per-row retry sort it out.
    """
    global _known_columns
    if _known_columns is not None:
        return _known_columns
    try:
        response = get_client().table(CARDS_TABLE).select("*").limit(1).execute()
        if response.data:
            _known_columns = set(response.data[0].keys())
            return _known_columns
    except Exception as exc:  # noqa: BLE001
        log.debug("Could not introspect columns: %s", exc)
    return None


def upsert_cards(cards: list[CreditCard], chunk_size: int = 25) -> list[dict[str, Any]]:
    """
    Upsert CreditCards into Supabase, conflicting on (name, issuer).

    Batches are retried row-by-row on failure. A single card violating a CHECK
    constraint used to reject the entire batch, so an eight-card search
    silently persisted nothing and left the cache stale — which made the agent
    re-run the same failing search on every subsequent message.
    """
    if not cards:
        return []

    client = get_client()
    rows = [_card_to_row(c) for c in cards]

    columns = known_columns()
    if columns:
        missing = set(rows[0]) - columns
        if missing:
            log.warning(
                "credit_cards is missing %s — dropping from the write. "
                "Apply docs/schema.sql (python -m scripts.migrate) to store these.",
                ", ".join(sorted(missing)),
            )
            rows = [{k: v for k, v in row.items() if k in columns} for row in rows]

    rows = _preserve_known_values(rows)
    upserted: list[dict[str, Any]] = []

    for start in range(0, len(rows), chunk_size):
        chunk = rows[start : start + chunk_size]
        try:
            response = client.table(CARDS_TABLE).upsert(chunk, on_conflict="name,issuer").execute()
            upserted.extend(response.data or [])
        except Exception as exc:  # noqa: BLE001 — isolate the offending row(s)
            log.warning("Batch upsert of %d row(s) failed (%s) — retrying individually", len(chunk), exc)
            for row in chunk:
                try:
                    response = (
                        client.table(CARDS_TABLE).upsert(row, on_conflict="name,issuer").execute()
                    )
                    upserted.extend(response.data or [])
                except Exception as row_exc:  # noqa: BLE001
                    log.error("Dropping card '%s' (%s): %s", row.get("name"), row.get("issuer"), row_exc)

    log.info("Upserted %d/%d card(s) to Supabase", len(upserted), len(rows))
    return upserted


# Columns a re-extraction may legitimately leave blank without meaning
# "this value was withdrawn". Not included: description and source_url, which
# every extraction always produces and which should track the latest source.
_PRESERVE_IF_MISSING = (
    "annual_fee", "joining_fee", "regular_apr_low", "regular_apr_high",
    "signup_bonus", "signup_bonus_value_usd", "signup_bonus_value_local",
    "foreign_transaction_fee", "credit_score_required", "reward_type",
    "reward_rate_description", "milestone_benefits",
    "domestic_lounge_access", "international_lounge_access",
)


def _preserve_known_values(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Don't let a NULL from a fresh extraction erase a fact already on record.

    Upserts overwrite the whole row, so a search whose source page happened not
    to quote the annual fee replaced a known $550 with NULL, and the card went
    from "costs $550" to "not disclosed". A later search re-learning the value
    would fix it, but in the meantime the answer got worse. Only fields the new
    extraction left empty are back-filled; anything it did state wins.
    """
    names = [r["name"] for r in rows if r.get("name")]
    if not names:
        return rows

    try:
        response = (
            get_client()
            .table(CARDS_TABLE)
            .select("*")
            .in_("name", names)
            .execute()
        )
    except Exception as exc:  # noqa: BLE001 — merging is an improvement, not a requirement
        log.warning("Could not read existing rows to merge (%s) — writing as-is", exc)
        return rows

    existing = {
        (row.get("name"), row.get("issuer")): row for row in (response.data or [])
    }
    if not existing:
        return rows

    filled = 0
    for row in rows:
        prior = existing.get((row.get("name"), row.get("issuer")))
        if not prior:
            continue
        for column in _PRESERVE_IF_MISSING:
            if row.get(column) is None and prior.get(column) is not None:
                row[column] = prior[column]
                filled += 1
        # A benefit previously recorded as present shouldn't silently vanish
        for column in ("lounge_access", "fuel_surcharge_waiver"):
            if prior.get(column) and not row.get(column):
                row[column] = True

    if filled:
        log.info("Preserved %d known value(s) the new extraction left blank", filled)
    return rows


def _typed(value: str) -> Any:
    """Coerce a filter value string to the type PostgREST expects."""
    lowered = value.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    if lowered in ("null", "none"):
        return "null"
    try:
        return float(value)
    except ValueError:
        return value


def query_cards_by_filter(
    where_clause: str,
    limit: int = 20,
    order_by: str | None = None,
    order_desc: bool = False,
) -> list[dict[str, Any]]:
    """
    Run a filter query built by the intent router.

    *where_clause* is a comma-separated list of PostgREST "column.op.value"
    triples, e.g. "annual_fee.lte.100,lounge_access.eq.true".

    *order_by* matters more than it looks: without it Postgres returns rows in
    arbitrary order, so "the cheapest card under ₹5000" was answered from an
    arbitrary five rows. NULLs always sort last so unknown fees never win a
    "cheapest" query.
    """
    client = get_client()
    query = client.table(CARDS_TABLE).select("*")

    for condition in where_clause.split(","):
        condition = condition.strip()
        if not condition:
            continue
        parts = condition.split(".", 2)
        if len(parts) != 3:
            log.warning("Skipping malformed filter condition: %s", condition)
            continue
        col, op, val = parts
        query = query.filter(col, op, _typed(val))

    if order_by:
        try:
            query = query.order(order_by, desc=order_desc, nullsfirst=False)
        except TypeError:  # older postgrest-py without nullsfirst
            query = query.order(order_by, desc=order_desc)

    try:
        response = query.limit(limit).execute()
    except Exception as exc:  # noqa: BLE001
        log.error("Supabase query failed for filter '%s': %s", where_clause, exc)
        raise

    log.info("SQL query returned %d row(s) for filter: %s", len(response.data), where_clause)
    return response.data


def get_all_cards(limit: int | None = None, page_size: int = 1000) -> list[dict[str, Any]]:
    """
    Fetch every card, paginating past PostgREST's default row cap.

    The old hard limit of 500 silently truncated the FAISS index once the
    table grew past it.
    """
    client = get_client()
    rows: list[dict[str, Any]] = []
    offset = 0

    while True:
        end = offset + page_size - 1
        response = (
            client.table(CARDS_TABLE)
            .select("*")
            .order("id", desc=False)
            .range(offset, end)
            .execute()
        )
        batch = response.data or []
        rows.extend(batch)
        if len(batch) < page_size or (limit is not None and len(rows) >= limit):
            break
        offset += page_size

    return rows[:limit] if limit is not None else rows


def hydrate_cards(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Refresh a list of card dicts from the database, preserving order.

    Vector hits come from the FAISS metadata snapshot, which is only as current
    as the last index build. Re-reading them keeps semantic results consistent
    with SQL results. Non-card keys added by the caller (similarity_score) are
    carried over. Falls back to the input on any failure — stale data still
    beats no data.
    """
    ids = [c["id"] for c in cards if c.get("id") is not None]
    if not ids:
        return cards

    try:
        response = get_client().table(CARDS_TABLE).select("*").in_("id", ids).execute()
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not refresh vector hits from DB (%s) — using snapshot", exc)
        return cards

    live = {row["id"]: row for row in (response.data or [])}
    refreshed: list[dict[str, Any]] = []
    for card in cards:
        row = live.get(card.get("id"))
        if row is None:
            continue  # deleted since the index was built — don't cite it
        merged = dict(row)
        if "similarity_score" in card:
            merged["similarity_score"] = card["similarity_score"]
        refreshed.append(merged)
    return refreshed


def count_cards_by_region() -> dict[str, int]:
    """Row counts per region — surfaced on /health."""
    client = get_client()
    counts: dict[str, int] = {}
    for region in (Region.US, Region.IN):
        response = (
            client.table(CARDS_TABLE)
            .select("id", count="exact")
            .eq("region", region.value)
            .limit(1)
            .execute()
        )
        counts[region.value] = response.count or 0
    return counts


# ---------------------------------------------------------------------------
# Search-agent cache ledger
# ---------------------------------------------------------------------------

def _normalise_card_type(card_type: str | None) -> str:
    return (card_type or GENERIC_CARD_TYPE).strip().lower() or GENERIC_CARD_TYPE


def is_search_stale(
    region: Region | str,
    card_type: str | None = None,
    hours: int = 24,
    empty_retry_hours: int = 6,
) -> bool:
    """
    True if this (region, card_type) slice hasn't been searched recently.

    Scoping the TTL to the card type fixes two opposite failures of the old
    region-wide check:

    - One "fuel cards India" search marked *all* of India fresh for 24h, so a
      travel query minutes later never fetched travel data.
    - A search that extracted zero cards stored nothing, so the region stayed
      permanently stale and fired Tavily on literally every message. Empty
      results are now recorded too, with a shorter retry window.
    """
    region_value = region.value if isinstance(region, Region) else region
    slice_type = _normalise_card_type(card_type)

    if _search_cache_usable():
        try:
            response = (
                get_client()
                .table(SEARCH_CACHE_TABLE)
                .select("fetched_at,cards_found")
                .eq("region", region_value)
                .eq("card_type", slice_type)
                .limit(1)
                .execute()
            )
            rows = response.data or []
            if not rows:
                log.info("Search cache MISS region=%s type=%s", region_value, slice_type)
                return True

            fetched_at = _parse_ts(rows[0].get("fetched_at"))
            if fetched_at is None:
                return True

            ttl = hours if (rows[0].get("cards_found") or 0) > 0 else empty_retry_hours
            age_hours = (datetime.now(timezone.utc) - fetched_at).total_seconds() / 3600
            stale = age_hours >= ttl
            log.info(
                "Search cache region=%s type=%s age=%.1fh ttl=%dh → %s",
                region_value, slice_type, age_hours, ttl, "STALE" if stale else "fresh",
            )
            return stale
        except Exception as exc:  # noqa: BLE001
            _suppress_search_cache(exc)

    return _is_region_stale_fallback(region_value, hours)


def mark_search_complete(region: Region | str, card_type: str | None, cards_found: int) -> None:
    """Record a completed search so the TTL starts, even when it found nothing."""
    if not _search_cache_usable():
        return
    region_value = region.value if isinstance(region, Region) else region
    try:
        get_client().table(SEARCH_CACHE_TABLE).upsert(
            {
                "region": region_value,
                "card_type": _normalise_card_type(card_type),
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "cards_found": cards_found,
            },
            on_conflict="region,card_type",
        ).execute()
    except Exception as exc:  # noqa: BLE001 — never break the chat over bookkeeping
        _suppress_search_cache(exc)


def _parse_ts(raw: Any) -> datetime | None:
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _is_region_stale_fallback(region_value: str, hours: int) -> bool:
    """Pre-search_cache behaviour: is any card in this region fresh enough?"""
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    try:
        response = (
            get_client()
            .table(CARDS_TABLE)
            .select("id", count="exact")
            .eq("region", region_value)
            .gte("data_fetched_at", cutoff)
            .limit(1)
            .execute()
        )
        fresh = response.count if response.count is not None else len(response.data)
        return fresh == 0
    except Exception as exc:  # noqa: BLE001
        log.error("Cache staleness check failed (treating as stale): %s", exc)
        return True
