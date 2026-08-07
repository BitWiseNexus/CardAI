"""
Migration runner — applies docs/schema.sql to the Supabase Postgres instance.

The SQL is read from docs/schema.sql rather than duplicated here, so the
schema has exactly one source of truth. Every statement in it is idempotent.

Connects directly to Postgres (PostgREST cannot run DDL).
Requires SUPABASE_DB_PASSWORD in .env (Supabase Dashboard → Settings → Database).

Usage:
    python -m scripts.migrate
    python -m scripts.migrate --reset-unknown-fees   # see below
    python -m scripts.migrate --print                # dump SQL, don't connect

--reset-unknown-fees repairs rows written under the old "unknown = 0" rule by
nulling annual_fee on Indian cards that claim a zero fee without any
lifetime-free wording. Those zeros were extraction placeholders, and they made
the bot advertise fee-charging cards as free. US rows are left alone because a
genuine $0 card (Chase Freedom Unlimited, etc.) is common there.

If the direct connection fails (some Supabase projects are IPv6-only),
copy the printed SQL into the Supabase SQL Editor instead.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

# The schema contains ≠, ₹ and em-dashes; a cp1252 Windows console dies on them.
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

BACKEND_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_ROOT / ".env")

SCHEMA_PATH = BACKEND_ROOT / "docs" / "schema.sql"
PENDING_SQL_PATH = BACKEND_ROOT / "docs" / "migration_to_run.sql"

# Supabase pooler hostnames vary by project region and vintage; the direct host
# is often IPv6-only, which many home ISPs can't reach. Try the lot.
POOLER_REGIONS = (
    "ap-south-1", "us-east-1", "us-east-2", "us-west-1",
    "eu-central-1", "eu-west-1", "ap-southeast-1",
)
POOLER_PREFIXES = ("aws-1", "aws-0")

RESET_UNKNOWN_FEES_SQL = """
UPDATE credit_cards
   SET annual_fee = NULL
 WHERE region = 'IN'
   AND annual_fee = 0
   AND COALESCE(name, '')        !~* '(lifetime free|ltf)'
   AND COALESCE(description, '') !~* '(lifetime free|ltf|no annual fee|zero annual fee|free for life)';

UPDATE credit_cards
   SET joining_fee = NULL
 WHERE region = 'IN'
   AND joining_fee = 0
   AND COALESCE(description, '') !~* '(lifetime free|ltf|no joining fee|zero joining fee)';

-- Force the search agent to re-fetch every slice with the corrected extractor
DELETE FROM search_cache;
"""


def _load_sql(reset_unknown_fees: bool) -> str:
    if not SCHEMA_PATH.exists():
        print(f"[FAILED] schema not found at {SCHEMA_PATH}")
        sys.exit(1)
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    if reset_unknown_fees:
        sql += "\n" + RESET_UNKNOWN_FEES_SQL
    return sql


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset-unknown-fees", action="store_true",
                        help="null placeholder zero fees on Indian cards and clear the search cache")
    parser.add_argument("--print", dest="print_only", action="store_true",
                        help="print the SQL and exit without connecting")
    args = parser.parse_args()

    sql = _load_sql(args.reset_unknown_fees)

    if args.print_only:
        print(sql)
        return

    supabase_url = os.environ.get("SUPABASE_URL", "")
    password = os.environ.get("SUPABASE_DB_PASSWORD", "")

    project_ref_match = re.match(r"https://([a-z0-9]+)\.supabase\.co", supabase_url)
    if not project_ref_match or not password:
        _hand_off(sql, "SUPABASE_URL or SUPABASE_DB_PASSWORD is missing from .env")

    project_ref = project_ref_match.group(1)

    import psycopg2

    candidates = [
        # Direct connection (often IPv6-only, but authoritative when reachable)
        dict(host=f"db.{project_ref}.supabase.co", port=5432,
             user="postgres", password=password, dbname="postgres"),
    ]
    for prefix in POOLER_PREFIXES:
        for region in POOLER_REGIONS:
            for port in (5432, 6543):  # session pooler, then transaction pooler
                candidates.append(dict(
                    host=f"{prefix}-{region}.pooler.supabase.com", port=port,
                    user=f"postgres.{project_ref}", password=password, dbname="postgres",
                ))

    tried_hosts: set[str] = set()
    for params in candidates:
        label = f"{params['host']}:{params['port']}"
        try:
            conn = psycopg2.connect(connect_timeout=6, **params)
        except Exception as exc:  # noqa: BLE001
            reason = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
            # Only report the first failure per host to keep the log readable
            if params["host"] not in tried_hosts:
                tried_hosts.add(params["host"])
                print(f"  {label}: {reason}")
            continue

        print(f"Connected to {label}")
        try:
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute(sql)
        finally:
            conn.close()
        print("[OK] migration applied successfully.")
        if args.reset_unknown_fees:
            print("[OK] placeholder fees cleared; the agent will re-fetch on the next query.")
        PENDING_SQL_PATH.unlink(missing_ok=True)
        return

    _hand_off(sql, "no reachable Postgres endpoint (the direct host is usually IPv6-only)")


def _hand_off(sql: str, reason: str) -> None:
    """
    Write the SQL out and tell the user to paste it into the SQL Editor.

    Printing it used to crash on Windows: the schema contains ≠ and ₹, which
    a cp1252 console cannot encode.
    """
    PENDING_SQL_PATH.parent.mkdir(parents=True, exist_ok=True)
    PENDING_SQL_PATH.write_text(sql, encoding="utf-8")
    print(f"\n[FAILED] Could not apply the migration: {reason}.")
    print(f"The SQL has been written to:\n  {PENDING_SQL_PATH}")
    print("\nPaste its contents into the Supabase SQL Editor:")
    print("  https://supabase.com/dashboard → your project → SQL Editor → New query")
    print("Every statement is idempotent, so it is safe to run more than once.")
    sys.exit(1)


if __name__ == "__main__":
    main()
