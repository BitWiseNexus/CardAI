"""
One-off repair for card rows written before name normalisation existed.

Two problems accumulated in the table:

1. **Site furniture in names.** The extractor pulled page titles verbatim, e.g.
   "IDFC FIRST Bank Select (4.8) Full Details".
2. **Duplicate products.** Upserts conflict on (name, issuer), so every naming
   variant forked a new row — "Amazon Pay ICICI Bank Credit Card" and
   "ICICI Amazon Pay Credit Card" are the same card twice.

This script normalises names, groups rows by a punctuation-insensitive identity
key, merges each group's facts into the most complete row, and deletes the rest.
Newly extracted cards are already cleaned by app/agent.py; this only fixes history.

Usage:
    python -m scripts.cleanup_cards            # dry run — prints the plan
    python -m scripts.cleanup_cards --apply    # actually write
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from app import db, vector_store  # noqa: E402
from app.agent import _identity_key, normalise_card_name  # noqa: E402

# Columns whose value is worth carrying over from a duplicate
_MERGEABLE = (
    "annual_fee", "joining_fee", "regular_apr_low", "regular_apr_high",
    "signup_bonus", "signup_bonus_value_usd", "signup_bonus_value_local",
    "foreign_transaction_fee", "credit_score_required", "reward_type",
    "reward_rate_description", "milestone_benefits", "domestic_lounge_access",
    "international_lounge_access", "source_url",
)
_BOOL_OR = ("lounge_access", "fuel_surcharge_waiver")
_MULTIPLIERS = (
    "travel_multiplier", "dining_multiplier", "groceries_multiplier",
    "gas_multiplier", "online_shopping_mult", "other_multiplier",
    "fuel_multiplier", "utilities_multiplier", "emi_multiplier",
)


def _completeness(row: dict[str, Any]) -> tuple[int, int]:
    """Rank rows so the richest one survives a merge."""
    known = sum(1 for c in _MERGEABLE if row.get(c) is not None)
    return known, len(row.get("description") or "")


def _merge_group(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[int]]:
    """Return (surviving row, ids to delete)."""
    rows = sorted(rows, key=_completeness, reverse=True)
    winner = dict(rows[0])

    for other in rows[1:]:
        for column in _MERGEABLE:
            if winner.get(column) is None and other.get(column) is not None:
                winner[column] = other[column]
        for column in _BOOL_OR:
            winner[column] = bool(winner.get(column)) or bool(other.get(column))
        for column in _MULTIPLIERS:
            try:
                winner[column] = max(float(winner.get(column) or 1), float(other.get(column) or 1))
            except (TypeError, ValueError):
                pass
        if len(other.get("description") or "") > len(winner.get("description") or ""):
            winner["description"] = other["description"]

    # Keep the best-sourced row's own name rather than the longest string:
    # "SBI Card PRIME" is the official product name, "SBI Prime Credit Card"
    # is just a longer paraphrase of it.
    winner["name"] = normalise_card_name(winner["name"]) or winner["name"]
    return winner, [r["id"] for r in rows[1:]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="write changes (default is a dry run)")
    args = parser.parse_args()

    cards = db.get_all_cards()
    print(f"Loaded {len(cards)} card(s)")

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for card in cards:
        key = _identity_key(normalise_card_name(card["name"]), card.get("issuer") or "")
        groups.setdefault(key, []).append(card)

    renames: list[tuple[dict[str, Any], str]] = []
    merges: list[tuple[dict[str, Any], list[int]]] = []

    for rows in groups.values():
        if len(rows) > 1:
            winner, dead_ids = _merge_group(rows)
            merges.append((winner, dead_ids))
        else:
            row = rows[0]
            cleaned = normalise_card_name(row["name"])
            if cleaned and cleaned != row["name"]:
                renames.append((row, cleaned))

    print(f"\n{len(renames)} name(s) to clean:")
    for row, cleaned in renames:
        print(f"  {row['name']!r}\n    -> {cleaned!r}")

    print(f"\n{len(merges)} duplicate group(s) to merge:")
    for winner, dead_ids in merges:
        print(f"  keep id={winner['id']} {winner['name']!r}  (delete ids {dead_ids})")

    if not renames and not merges:
        print("\nNothing to do.")
        return

    if not args.apply:
        print("\nDry run — re-run with --apply to write these changes.")
        return

    client = db.get_client()

    for row, cleaned in renames:
        client.table(db.CARDS_TABLE).update({"name": cleaned}).eq("id", row["id"]).execute()
    print(f"\nRenamed {len(renames)} row(s)")

    deleted = 0
    for winner, dead_ids in merges:
        payload = {k: v for k, v in winner.items() if k not in ("id", "created_at", "updated_at")}
        client.table(db.CARDS_TABLE).update(payload).eq("id", winner["id"]).execute()
        # Delete losers only after the survivor holds the merged facts
        for dead_id in dead_ids:
            client.table(db.CARDS_TABLE).delete().eq("id", dead_id).execute()
            deleted += 1
    print(f"Merged {len(merges)} group(s), deleted {deleted} duplicate row(s)")

    print("\nRebuilding the vector index…")
    total = vector_store.build_index(db.get_all_cards())
    print(f"Done — index now holds {total} vectors.")


if __name__ == "__main__":
    main()
