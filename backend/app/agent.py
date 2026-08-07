"""
Web Search Agent for credit card data.

For each user query:
1. Formulates targeted search queries for the card type + region
2. Calls Tavily search API to get live web results
3. Feeds results to the LLM chain for structured extraction into CreditCard objects
4. Upserts into Supabase and refreshes the FAISS index
5. Returns the fresh CreditCard objects

Design rules:
- **Cache-first, scoped per (region, card_type).** A region-wide TTL meant one
  fuel-card search marked all of India fresh for a day.
- **Always close the loop.** Every attempt calls db.mark_search_complete, even
  when it extracts nothing, so a persistently failing slice backs off instead
  of re-searching on every single message.
- **Never crash the chat.** Every failure path logs and returns [].
- **Never invent numbers.** Unknown fees are None, not 0. See app/models.py.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from datetime import datetime
from typing import Any

from dotenv import load_dotenv
from pydantic import ValidationError

from app import db, llm, vector_store
from app.models import CreditCard, Region, SearchQuery

load_dotenv()
log = logging.getLogger("agent")

CACHE_TTL_HOURS = int(os.environ.get("CARD_CACHE_TTL_HOURS", "24"))
EMPTY_RETRY_HOURS = int(os.environ.get("CARD_EMPTY_RETRY_HOURS", "6"))
TAVILY_MAX_RESULTS = 5
TAVILY_BATCH_SIZE = 2      # parallel searches per batch
TAVILY_BATCH_DELAY = 0.5   # seconds between batches (rate-limit courtesy)
TAVILY_TIMEOUT = 20.0      # seconds per search


# ---------------------------------------------------------------------------
# Search query construction
# ---------------------------------------------------------------------------

SEARCH_TEMPLATES: dict[str, list[str]] = {
    "travel_IN": [
        "best travel credit cards India {year} annual fee lounge access reward points",
        "top travel cards India comparison HDFC Regalia Axis Atlas miles points benefits",
    ],
    "travel_US": [
        "best travel credit cards USA {year} annual fee airport lounge signup bonus",
        "top travel rewards cards comparison Chase Amex Capital One miles cashback",
    ],
    "no_fee_IN": [
        "best lifetime free LTF credit cards India {year} no annual fee",
        "zero annual fee credit cards India HDFC ICICI Axis SBI benefits cashback",
    ],
    "no_fee_US": [
        "best no annual fee credit cards USA {year} cashback rewards",
        "Chase Freedom vs Discover it no annual fee comparison {year}",
    ],
    "dining_IN": [
        "best dining credit cards India {year} restaurant rewards discount",
    ],
    "dining_US": [
        "best dining credit cards USA {year} restaurant cashback points",
    ],
    "fuel_IN": [
        "best fuel credit cards India {year} fuel surcharge waiver cashback petrol",
    ],
    "fuel_US": [
        "best gas credit cards USA {year} gas station cashback rewards",
    ],
    "cashback_IN": [
        "best cashback credit cards India {year} flat cashback online shopping",
    ],
    "cashback_US": [
        "best cashback credit cards USA {year} flat rate rotating categories",
    ],
    "lounge_IN": [
        "credit cards India unlimited domestic lounge access {year} Priority Pass",
    ],
    "lounge_US": [
        "best credit cards USA airport lounge access {year} Priority Pass Centurion",
    ],
    "lifestyle_IN": [
        "best lifestyle credit cards India {year} shopping movies milestone benefits",
    ],
    "lifestyle_US": [
        "best everyday rewards credit cards USA {year} groceries online shopping",
    ],
    "business_IN": [
        "best business credit cards India {year} corporate expenses rewards",
    ],
    "business_US": [
        "best business credit cards USA {year} signup bonus cashback",
    ],
}

_GENERIC_TEMPLATES: dict[str, list[str]] = {
    "IN": [
        "best credit cards India {year} comparison annual fee rewards benefits",
        "top HDFC ICICI Axis SBI credit cards {year} features fees",
    ],
    "US": [
        "best credit cards USA {year} comparison annual fee rewards benefits",
        "top Chase Amex Citi Capital One credit cards {year} features fees",
    ],
}


def _build_search_queries(search_query: SearchQuery) -> list[str]:
    """
    Generates 2-3 targeted search queries from the user's intent.
    Falls back to generic region templates when no card type was detected.
    """
    year = datetime.now().year
    region = search_query.region.value
    key = f"{search_query.card_type_hint}_{region}" if search_query.card_type_hint else None

    templates = SEARCH_TEMPLATES.get(key or "", []) or _GENERIC_TEMPLATES[region]
    queries = [t.format(year=year) for t in templates]

    # Ground the search in the user's own words as a final query
    suffix = "India" if search_query.region == Region.IN else "USA"
    user_q = f"{search_query.raw_query} credit card {suffix} {year}"
    if user_q not in queries:
        queries.append(user_q)

    return queries[:3]


# ---------------------------------------------------------------------------
# Tavily web search
# ---------------------------------------------------------------------------

async def _search_web(queries: list[str], region: Region) -> tuple[list[str], list[str]]:
    """
    Runs Tavily searches in parallel batches. Returns (raw text snippets, source urls).
    Every search is individually timed out so one slow call can't stall the chat.
    """
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        log.warning("TAVILY_API_KEY not set — web search agent disabled")
        return [], []

    from tavily import AsyncTavilyClient  # deferred so app starts without the package

    client = AsyncTavilyClient(api_key=api_key)

    async def _one(query: str) -> dict[str, Any]:
        try:
            return await asyncio.wait_for(
                client.search(
                    query=query,
                    search_depth="advanced",
                    include_answer=True,
                    max_results=TAVILY_MAX_RESULTS,
                    country="india" if region == Region.IN else "united states",
                ),
                timeout=TAVILY_TIMEOUT,
            )
        except asyncio.TimeoutError:
            log.error("Tavily search timed out after %.0fs for '%s'", TAVILY_TIMEOUT, query)
            return {}
        except Exception as exc:  # noqa: BLE001
            log.error("Tavily search failed for '%s': %s", query, exc)
            return {}

    responses: list[dict[str, Any]] = []
    for i in range(0, len(queries), TAVILY_BATCH_SIZE):
        batch = queries[i : i + TAVILY_BATCH_SIZE]
        responses.extend(await asyncio.gather(*[_one(q) for q in batch]))
        if i + TAVILY_BATCH_SIZE < len(queries):
            await asyncio.sleep(TAVILY_BATCH_DELAY)

    snippets: list[str] = []
    urls: list[str] = []
    for resp in responses:
        if not resp:
            continue
        if resp.get("answer"):
            snippets.append(f"[Search summary] {resp['answer']}")
        for result in resp.get("results", []):
            content = result.get("content") or ""
            url = result.get("url") or ""
            title = result.get("title") or ""
            if content:
                snippets.append(f"[{title}] ({url})\n{content}")
            if url:
                urls.append(url)

    log.info("Tavily returned %d snippet(s) from %d quer(ies)", len(snippets), len(queries))
    return snippets, urls


# ---------------------------------------------------------------------------
# LLM extraction
# ---------------------------------------------------------------------------

EXTRACTION_PROMPT = """\
You are a precise financial data extraction engine.

Below are web search results about {region_label} credit cards.
Extract ALL distinct credit card products you can identify.

Return ONLY a valid JSON array. Each element must follow this exact schema:
[
  {{
    "name": "string — the card's official product name only",
    "issuer": "string — bank name (e.g. {issuer_examples})",
    "annual_fee": number or null,
    "joining_fee": number or null,
    "regular_apr_low": number or null,
    "regular_apr_high": number or null,
    "signup_bonus": "string — welcome benefit description, or null",
    "signup_bonus_value_local": number or null,
    "reward_multipliers": {{
      "travel": number, "dining": number, "groceries": number, "gas": number,
      "online_shopping": number, "other": number,
      "fuel": number, "utilities": number, "emi_transactions": number
    }},
    "lounge_access": boolean,
    "foreign_transaction_fee": number or null,
    "credit_score_required": "Excellent | Good | Fair | Poor | null",
    "source_url": "string — the URL the card info came from",
    "description": "string — 2-4 sentence qualitative summary covering perks, ideal user, and differentiators",
    "region": "{region}",
    "currency": "{currency}",
    "reward_type": "cashback | points | miles | null",
    "reward_rate_description": "string like '5 reward points per ₹150' or null",
    "fuel_surcharge_waiver": boolean,
    "domestic_lounge_access": number of free domestic lounge visits per quarter, "unlimited", or null,
    "international_lounge_access": number of free international lounge visits per year, "unlimited", or null,
    "milestone_benefits": "string like '₹1000 voucher on ₹1L annual spend' or null"
  }}
]

CRITICAL RULES — read carefully:
- **Use null, never 0, for anything the sources do not state.** A 0 annual fee
  means the card is genuinely free for life. If the fee is not mentioned, the
  value is null. Writing 0 for an unknown fee is a serious factual error.
- Only write 0 when a source explicitly says the card is free / lifetime free /
  has no annual fee / has zero forex markup.
- Fees are in {currency}, quoted exclusive of tax. APRs are annual percentages;
  if a source gives a monthly rate (e.g. "3.5% per month"), multiply by 12.
- "name" must be the product name alone. Strip site furniture such as
  "Full Details", "Review", "Apply Now", star ratings like "(4.8)", and any
  "- Best cards of {year}" suffix.
- Reward multipliers default to 1.0 when there is no accelerated category.
- Only include cards with a name, an issuer, and at least one concrete fact.
- Do NOT invent data not present in the search results.
- Do NOT wrap the output in markdown fences or add commentary.
- If no cards are found, return an empty array [].

SEARCH RESULTS:
{raw_text}
"""

MAX_EXTRACTION_CHARS = 60_000
# Cap the input per LLM call so the JSON array it has to write back fits inside
# the response token budget. Overflowing produced truncated JSON, which failed
# to parse and threw away the entire search.
EXTRACTION_CHUNK_CHARS = 22_000
EXTRACTION_MAX_TOKENS = 16_000

# Site furniture the extractor keeps dragging into card names
_NAME_NOISE = re.compile(
    r"\s*(?:[-–—|:]\s*)?(?:"
    r"full\s+details?|details?|reviews?|review\s+\d{4}|apply\s+(?:now|online)|"
    r"features?\s*(?:&|and)\s*benefits?|benefits?\s*(?:&|and)\s*features?|"
    r"eligibility|how\s+to\s+apply|check\s+offers?|know\s+more|read\s+more|"
    r"best\s+cards?\s+(?:of\s+)?\d{4}|\d{4}\s+edition|compare|charges"
    r")\s*$",
    re.IGNORECASE,
)
_NAME_RATING = re.compile(r"\s*[\(\[]\s*\d(?:\.\d)?\s*(?:/\s*5)?\s*(?:stars?)?\s*[\)\]]", re.IGNORECASE)
_NAME_TRAILING_PUNCT = re.compile(r"^[\s\-–—:|,.]+|[\s\-–—:|,]+$")


def normalise_card_name(raw: str) -> str:
    """
    Clean a card name extracted from a web page.

    Real example that reached production: "IDFC FIRST Bank Select (4.8) Full
    Details". Because upserts conflict on (name, issuer), every scraped
    variant of a name became a separate row, so the table slowly filled with
    near-duplicates of the same card.
    """
    name = re.sub(r"\s+", " ", raw or "").strip()
    name = _NAME_RATING.sub("", name)
    # Noise can stack: "… Review | Full Details"
    for _ in range(3):
        cleaned = _NAME_NOISE.sub("", name)
        if cleaned == name:
            break
        name = cleaned
    name = _NAME_TRAILING_PUNCT.sub("", name)
    return re.sub(r"\s+", " ", name).strip()


# Words that carry no product identity once the issuer is known
_GENERIC_NAME_WORDS = {
    "credit", "card", "cards", "bank", "the", "a", "an", "of", "ltd", "limited",
}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _identity_key(name: str, issuer: str) -> tuple[str, str]:
    """
    Dedup key ignoring punctuation, the "Credit Card" suffix, and word order.

    Word order matters: "Amazon Pay ICICI Bank Credit Card" and "ICICI Amazon
    Pay Credit Card" are one product that had become two rows. Issuer tokens
    are stripped from the name so the same card named with and without its
    bank prefix collapses, and the remaining tokens are sorted.
    """
    issuer_tokens = {t for t in re.split(r"[^a-z0-9]+", issuer.lower()) if t}
    tokens = {
        t for t in re.split(r"[^a-z0-9]+", name.lower())
        if t and t not in _GENERIC_NAME_WORDS and t not in issuer_tokens
    }
    # Fall back to the raw slug if stripping left nothing distinctive
    product = "-".join(sorted(tokens)) or _slug(name)
    return product, _slug(issuer)


def _loads_tolerant(text: str) -> list[Any]:
    """
    Parse a JSON array, salvaging a truncated response.

    A response cut off at the token limit used to raise and discard every card
    in the batch. Trimming back to the last complete object recovers the ones
    the model did finish.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    closes = [i for i, ch in enumerate(text) if ch == "}"]
    for cut in reversed(closes[-80:]):
        candidate = text[: cut + 1].rstrip().rstrip(",") + "]"
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list) and parsed:
            log.warning("Salvaged %d card(s) from truncated LLM JSON", len(parsed))
            return parsed

    raise ValueError(f"Unparseable JSON from LLM: {text[:300]}")


def _parse_cards_json(raw_response: str, region: Region, fallback_url: str) -> list[CreditCard]:
    """Extract and validate card objects from the LLM's JSON output."""
    clean = re.sub(r"^```(?:json)?\s*", "", raw_response.strip(), flags=re.MULTILINE)
    clean = re.sub(r"```$", "", clean.strip())

    # Tolerate prose around the array — grab the outermost [...]
    start = clean.find("[")
    if start == -1:
        raise ValueError(f"No JSON array found in LLM output: {clean[:300]}")
    end = clean.rfind("]")
    clean = clean[start : end + 1] if end > start else clean[start:]

    data = _loads_tolerant(clean)

    cards: list[CreditCard] = []
    for raw_card in data:
        if not isinstance(raw_card, dict):
            continue

        name = normalise_card_name(str(raw_card.get("name") or ""))
        if len(name) < 3:
            continue
        raw_card["name"] = name

        raw_card.setdefault("region", region.value)
        raw_card.setdefault("currency", "INR" if region == Region.IN else "USD")
        if not raw_card.get("source_url"):
            raw_card["source_url"] = fallback_url

        # A card with no usable prose is dead weight in the vector index.
        # Synthesise one from the facts rather than dropping the card.
        if len(str(raw_card.get("description") or "").strip()) < 10:
            raw_card["description"] = _synthesise_description(raw_card)

        try:
            cards.append(CreditCard(**raw_card))
        except ValidationError as exc:
            log.warning("Card validation failed — skipping %s: %s", raw_card.get("name"), exc)

    return cards


def _synthesise_description(raw_card: dict[str, Any]) -> str:
    """Build a minimal description so a fact-only card still embeds usefully."""
    bits = [f"{raw_card.get('name')} is a credit card issued by {raw_card.get('issuer')}."]
    if raw_card.get("reward_type"):
        bits.append(f"It earns {raw_card['reward_type']}.")
    if raw_card.get("lounge_access"):
        bits.append("It includes airport lounge access.")
    if raw_card.get("milestone_benefits"):
        bits.append(f"Milestone benefits: {raw_card['milestone_benefits']}.")
    return " ".join(bits)


def _chunk_snippets(snippets: list[str], budget: int = EXTRACTION_CHUNK_CHARS) -> list[str]:
    """Group snippets into chunks that each fit one extraction call."""
    chunks: list[str] = []
    current: list[str] = []
    size = 0

    for snippet in snippets:
        snippet = snippet[:budget]
        if current and size + len(snippet) > budget:
            chunks.append("\n\n---\n\n".join(current))
            current, size = [], 0
        current.append(snippet)
        size += len(snippet)

    if current:
        chunks.append("\n\n---\n\n".join(current))
    return chunks


async def _extract_cards_from_results(
    raw_results: list[str], region: Region, source_urls: list[str]
) -> list[CreditCard]:
    """
    Send search results to the LLM chain for structured extraction.

    Results are chunked so each call's JSON response fits comfortably inside
    the token budget, and chunks run concurrently.
    """
    if not raw_results:
        return []

    total_chars = 0
    capped: list[str] = []
    for snippet in raw_results:
        if total_chars >= MAX_EXTRACTION_CHARS:
            break
        capped.append(snippet[: MAX_EXTRACTION_CHARS - total_chars])
        total_chars += len(capped[-1])

    is_india = region == Region.IN
    fallback_url = source_urls[0] if source_urls else "https://tavily.com/search"
    chunks = _chunk_snippets(capped)

    async def _extract(chunk: str) -> list[CreditCard]:
        prompt = EXTRACTION_PROMPT.format(
            region_label="Indian" if is_india else "US",
            region=region.value,
            currency="INR" if is_india else "USD",
            issuer_examples="HDFC Bank, ICICI Bank, Axis Bank, SBI Cards" if is_india
            else "Chase, American Express, Citi, Capital One",
            year=datetime.now().year,
            raw_text=chunk,
        )
        try:
            response = await llm.complete(
                prompt, temperature=0.0, max_tokens=EXTRACTION_MAX_TOKENS
            )
            return _parse_cards_json(response, region, fallback_url)
        except Exception as exc:  # noqa: BLE001 — one bad chunk shouldn't sink the rest
            log.error("Card extraction failed for one chunk: %s", exc)
            return []

    results = await asyncio.gather(*[_extract(c) for c in chunks])
    cards = [card for batch in results for card in batch]
    log.info(
        "Extracted %d valid card(s) for region %s from %d chunk(s)",
        len(cards), region.value, len(chunks),
    )
    return cards


# ---------------------------------------------------------------------------
# Dedup + persistence
# ---------------------------------------------------------------------------

def _merge(base: CreditCard, other: CreditCard) -> CreditCard:
    """Fill gaps in *base* from *other*; known values always beat None."""
    merged = base.model_dump()
    for field, value in other.model_dump().items():
        if merged.get(field) is None and value is not None:
            merged[field] = value
    # Prefer the richer description and the more complete name
    if len(other.description) > len(base.description):
        merged["description"] = other.description
    if len(other.name) > len(base.name):
        merged["name"] = other.name
    merged["lounge_access"] = base.lounge_access or other.lounge_access
    merged["fuel_surcharge_waiver"] = base.fuel_surcharge_waiver or other.fuel_surcharge_waiver
    return CreditCard(**merged)


def _dedupe_cards(cards: list[CreditCard]) -> list[CreditCard]:
    """
    Collapse duplicates by normalised (name, issuer), merging their facts.

    Different search results describe the same card with different gaps, so
    merging recovers more than keeping whichever copy happened to come first.
    """
    unique: dict[tuple[str, str], CreditCard] = {}
    for card in cards:
        key = _identity_key(card.name, card.issuer)
        unique[key] = _merge(unique[key], card) if key in unique else card
    return list(unique.values())


async def _store_cards(cards: list[CreditCard]) -> int:
    """Upsert into Supabase and refresh the FAISS index (both off the event loop)."""
    if not cards:
        return 0
    try:
        stored = await asyncio.to_thread(db.upsert_cards, cards)
        all_cards = await asyncio.to_thread(db.get_all_cards)
        # Only new/changed descriptions are embedded — see vector_store.build_index
        await asyncio.to_thread(vector_store.build_index, all_cards)
        log.info("Stored %d card(s); index now covers %d", len(stored), len(all_cards))
        return len(stored)
    except Exception as exc:  # noqa: BLE001
        log.error("Failed to store cards / rebuild index: %s", exc)
        return 0


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

async def fetch_cards_for_query(search_query: SearchQuery) -> list[CreditCard]:
    """
    Main entry point. Checks the (region, card_type) cache, searches if stale.
    Never raises — the chat must keep working even if search/extraction fails.
    """
    region = search_query.region
    card_type = search_query.card_type_hint

    try:
        stale = await asyncio.to_thread(
            db.is_search_stale, region, card_type, CACHE_TTL_HOURS, EMPTY_RETRY_HOURS
        )
    except Exception as exc:  # noqa: BLE001
        log.error("Cache check crashed (assuming stale): %s", exc)
        stale = True

    if not stale:
        return []

    if not os.environ.get("TAVILY_API_KEY"):
        log.warning("Cache stale but TAVILY_API_KEY missing — serving existing data only")
        return []

    cards: list[CreditCard] = []
    stored = 0
    try:
        queries = _build_search_queries(search_query)
        log.info("Search agent firing %d quer(ies): %s", len(queries), queries)

        snippets, urls = await _search_web(queries, region)
        if snippets:
            cards = _dedupe_cards(await _extract_cards_from_results(snippets, region, urls))
            stored = await _store_cards(cards)
    except Exception as exc:  # noqa: BLE001
        log.error("Search agent failed (chat continues with cached data): %s", exc)
    finally:
        # Record the attempt either way. Without this, a slice that extracts
        # nothing stays stale forever and re-searches on every message.
        try:
            await asyncio.to_thread(db.mark_search_complete, region, card_type, stored)
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not record search attempt: %s", exc)

    return cards if stored else []
