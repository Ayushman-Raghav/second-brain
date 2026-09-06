"""
Seed a Postgres database with synthetic users/documents/document_access rows
for testing the Postgres connector's ingestion and RBAC enforcement at scale.

Usage:
    python scripts/seed_postgres_demo.py --count 1000

Requires DATABASE_URL (in .env or the environment) pointing at a Postgres
instance. Re-running this script wipes and re-seeds the three tables below
so counts stay predictable across runs at different --count values.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import psycopg2

from app.config import settings

NUM_USERS = 75

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    owner_id INTEGER REFERENCES users(id),
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS document_access (
    document_id INTEGER REFERENCES documents(id),
    user_id INTEGER REFERENCES users(id),
    PRIMARY KEY (document_id, user_id)
);
"""

_TOPICS = [
    "quarterly roadmap", "incident postmortem", "onboarding checklist",
    "architecture review", "customer feedback summary", "budget proposal",
    "security audit", "release notes", "hiring plan", "vendor comparison",
]
_ADJECTIVES = ["updated", "draft", "final", "revised", "internal", "confidential", "preliminary"]
_SENTENCES = [
    "This document covers the current status and next steps.",
    "Please review before the end of the week and leave comments.",
    "The team agreed on the approach outlined in section two.",
    "Metrics improved compared to the previous cycle.",
    "Further discussion is needed before this is finalized.",
    "Action items have been assigned to the relevant owners.",
]


def _random_title(doc_id: int) -> str:
    return f"{random.choice(_ADJECTIVES).capitalize()} {random.choice(_TOPICS)} #{doc_id}"


def _random_body() -> str:
    return " ".join(random.sample(_SENTENCES, k=random.randint(2, 3)))


def seed(conn, count: int) -> dict:
    cur = conn.cursor()
    cur.execute(_SCHEMA)
    conn.commit()

    # Wipe existing demo data so re-runs at a different --count stay predictable.
    cur.execute("DELETE FROM document_access")
    cur.execute("DELETE FROM documents")
    cur.execute("DELETE FROM users")
    conn.commit()

    user_ids: list[int] = []
    for i in range(1, NUM_USERS + 1):
        cur.execute("INSERT INTO users (name) VALUES (%s) RETURNING id", (f"user_{i}",))
        user_ids.append(cur.fetchone()[0])
    conn.commit()

    owner_only = shared = org_wide = 0
    access_rows = 0

    for doc_num in range(1, count + 1):
        owner_id = random.choice(user_ids)
        title = _random_title(doc_num)
        body = _random_body()
        cur.execute(
            "INSERT INTO documents (title, body, owner_id) VALUES (%s, %s, %s) RETURNING id",
            (title, body, owner_id),
        )
        doc_id = cur.fetchone()[0]

        grantees = {owner_id}
        roll = random.random()
        if roll < 0.70:
            owner_only += 1
        elif roll < 0.95:
            candidates = [u for u in user_ids if u != owner_id]
            grantees.update(random.sample(candidates, k=min(random.randint(2, 3), len(candidates))))
            shared += 1
        else:
            grantees.update(user_ids)
            org_wide += 1

        for uid in grantees:
            cur.execute(
                "INSERT INTO document_access (document_id, user_id) VALUES (%s, %s) "
                "ON CONFLICT DO NOTHING",
                (doc_id, uid),
            )
            access_rows += 1

        if doc_num % 200 == 0:
            conn.commit()

    conn.commit()

    return {
        "documents": count,
        "access_rows": access_rows,
        "owner_only": owner_only,
        "shared": shared,
        "org_wide": org_wide,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed Postgres with synthetic RBAC-scale demo data")
    parser.add_argument("--count", type=int, default=1000, help="Number of documents to generate")
    args = parser.parse_args()

    if not settings.database_url:
        print("DATABASE_URL is not set. Set it in .env or the environment.", file=sys.stderr)
        sys.exit(1)

    conn = psycopg2.connect(settings.database_url)
    try:
        stats = seed(conn, args.count)
    finally:
        conn.close()

    total = stats["documents"]
    print("Seed complete.")
    print(f"  Users:            {NUM_USERS}")
    print(f"  Documents:        {stats['documents']}")
    print(f"  Access rows:      {stats['access_rows']}")
    print(f"  Owner-only:       {stats['owner_only']}  ({stats['owner_only'] / total:.1%})")
    print(f"  Shared (2-3):     {stats['shared']}  ({stats['shared'] / total:.1%})")
    print(f"  Org-wide (all):   {stats['org_wide']}  ({stats['org_wide'] / total:.1%})")


if __name__ == "__main__":
    main()
