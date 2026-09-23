"""
RBAC benchmark — synthetic permissioned corpus + scenario definitions.

This module is DATA ONLY. It does not perform retrieval, does not compute
permissions, and does not duplicate any production logic. The single
production import (``stable_chunk_id``) is used so expected result identities
are computed with the same function the retrieval path uses.

Design is the Phase 2 approved spec:

  * 5 synthetic documents, 1 chunk each (structural guarantee: every user's
    authorized set has <= 4 chunks, well inside hybrid_search's effective
    retrieval capacity of top_k*2 = 12, so the allowlist is the ONLY thing
    that can exclude a document — any false negative is a real RBAC defect).
  * 4 in-scope connector metadata branches exercised: slack / notion /
    gdrive / postgres. GitHub is intentionally ABSENT (see MODULE NOTE).
  * Conceptual team labels below never touch the production API. They are
    used only to build each document's ``members`` list. The production
    permission call receives a ``user_id`` string; the production retrieval
    call receives the ``set[int]`` of chunk ids that call returns.

MODULE NOTE — GitHub exclusion (known limitation, not patched):
  ``app/auth/permissions.py`` deliberately omits ``"github"`` from
  ``_MEMBER_META_KEY``, so ``github_meta["members"]`` (repo-scope tokens) is
  never consulted at query time. GitHub content visibility is governed only
  by ``settings.rbac_default_policy``. This gate does not test GitHub and
  does not modify it.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# The ONLY production import — used to compute expected chunk identities with
# the exact function the retrieval path uses. Not reimplemented.
from app.ingestion.file_connector import stable_chunk_id  # noqa: E402

# Isolated benchmark index — sibling of the live indices/ dir, never it.
BENCH_INDEX_DIR = REPO_ROOT / "benchmarks" / "rbac_bench_index"

# Production run_pipeline() retrieval width.
TOP_K = 6

# Benchmark-only policy pin. Runner sets settings.rbac_default_policy to this
# for the process and restores the original in a finally block.
BENCH_RBAC_POLICY = "deny"


# ---------------------------------------------------------------------------
# Conceptual test groups (bookkeeping only — never passed to production)
# ---------------------------------------------------------------------------

TEAMS: dict[str, list[str]] = {
    "team_engineering": ["user_A", "user_C"],
    "team_sales": ["user_B", "user_C"],
}

# user_id -> conceptual group membership (for the report; the production model
# has no user-side permission object — membership is implicit in each doc).
USERS: dict[str, list[str]] = {
    "user_A": ["team_engineering"],
    "user_B": ["team_sales"],
    "user_C": ["team_engineering", "team_sales"],
    "user_anon": [],   # authenticated string, zero memberships — NEVER None
}


# ---------------------------------------------------------------------------
# Synthetic documents — realistic multi-match prose on one shared topic
# (an "enterprise billing integration") so that, WITHOUT RBAC, forbidden
# documents would rank at or near the top of every query.
# ---------------------------------------------------------------------------

_E1_TEXT = (
    "The enterprise billing integration ingests usage and subscription events from the "
    "billing provider through a dedicated webhook receiver. Every inbound webhook carries a "
    "provider event id that the receiver stores as an idempotency key before any processing "
    "begins; a duplicate delivery with the same key is acknowledged immediately and dropped, so "
    "retried or replayed webhooks never double-post to the ledger. Failed handlers are retried "
    "with exponential backoff and a capped attempt count, after which the event is parked on a "
    "dead-letter table for manual inspection. A nightly reconciliation job walks every open "
    "invoice, compares the locally projected balance against the provider's authoritative "
    "balance, and emits a discrepancy report that finance reviews the next morning. The "
    "integration writes to three Postgres tables (billing_events, invoice_lines, "
    "reconciliation_runs) under a single transactional boundary per event, so a partial write "
    "can never be observed. Schema migrations for these tables are gated behind a feature flag "
    "and rolled out provider by provider. Engineers extending the integration should add new "
    "event types to the handler registry rather than branching inside the receiver, and must "
    "keep the idempotency-key write as the first statement in the handler."
)

_E2_TEXT = (
    "Billing integration on-call runbook. Deploy the billing-worker service with the standard "
    "pipeline; the webhook receiver is stateless and can be rolled independently of the "
    "reconciliation job. After any deploy, confirm the webhook-lag dashboard returns to under "
    "thirty seconds within five minutes: sustained lag above two minutes pages the on-call. To "
    "replay failed webhook events, drain the dead-letter table with the replay CLI, which "
    "re-submits each event through the normal idempotency path, so replays are safe to run "
    "repeatedly. If the nightly reconciliation job reports more than a handful of discrepancies, "
    "do not auto-resolve them; open an incident and pull in the billing engineering owner. "
    "Rollback: the previous worker image is always kept warm, and because event processing is "
    "idempotent you can redeploy the old version without draining the queue first. Never disable "
    "the idempotency-key check to catch up after an outage: that is the one change guaranteed to "
    "corrupt the ledger. Escalation contacts and the provider status page are pinned in this "
    "channel."
)

_S1_TEXT = (
    "Enterprise billing: pricing and packaging. The enterprise tier is sold as an annual "
    "commitment with a platform fee plus metered usage above an included allotment. Volume "
    "discounts apply to the metered component on a banded schedule: the effective rate steps "
    "down at defined monthly-usage thresholds, and the bands are set at contract signing and "
    "hold for the contract term. Every enterprise contract carries an annual minimum; usage "
    "below the minimum is billed up to the minimum, usage above it draws from prepaid credits "
    "before converting to overage. Standard enterprise terms include quarterly true-ups, "
    "net-45 payment, and a single consolidated invoice per account regardless of how many "
    "workspaces the customer runs. Multi-year deals can lock the current band schedule against "
    "list-price increases. Sales should route any request for custom bands, non-standard "
    "payment terms, or mid-term downgrades through deal desk. Pricing exceptions are approved "
    "by finance, not by the account team, and must be recorded on the opportunity before the "
    "quote is sent."
)

_ES1_TEXT = (
    "Enterprise billing integration launch FAQ. When is it available? General availability is "
    "scheduled for the start of next quarter; design partners are live now. Which regions? All "
    "primary regions at GA, with the secondary regions following one release later. How does "
    "billing data flow? The provider emits usage and subscription events, our integration "
    "records them, and the customer sees a single consolidated invoice per account. How are "
    "customers quoted? Account teams build the quote in the CRM using the standard enterprise "
    "tier, platform fee plus banded metered usage, and deal desk reviews anything non-standard. "
    "Who owns support after launch? Billing engineering owns integration incidents and "
    "reconciliation questions; the account team owns commercial and contract questions. What "
    "changes for existing customers? Nothing until their next renewal, at which point they move "
    "onto the new consolidated invoice. Where do I file a bug? Use the billing-integration "
    "channel with the account id and the provider event id if you have one."
)

_D1_TEXT = (
    "Billing notes (misc). Reminder from the sync: the webhook receiver still needs the "
    "idempotency-key index before we turn on the second provider. Reconciliation discrepancies "
    "last week were all rounding on partial-month upgrades, not a real ledger problem, but we "
    "should document it. Pricing question came up again about whether volume-discount bands "
    "reset on renewal; answer is no, they hold for the term unless it is a multi-year lock. "
    "Someone asked for a raw export of billing_events for the finance model: need to check who "
    "is allowed to see that before sharing. Also: the launch FAQ doc needs the region list "
    "updated once secondary regions are confirmed."
)


# Each entry becomes exactly one turbovec chunk (chunk_index 0).
#   key         conceptual doc id used in scenario assertions
#   source      production chunk source string
#   source_type stored on the payload; drives permissions._MEMBER_META_KEY
#   meta_key    payload block that carries {"members": [...]}, or None
#   members     stored membership list (user-id strings), or None
#   file_type   required by upsert_chunks()
CORPUS: list[dict] = [
    {
        "key": "E1",
        "source": "postgres/documents/eng_billing_backend",
        "source_type": "postgres",
        "meta_key": "postgres_meta",
        "members": ["user_A", "user_C"],
        "file_type": "postgres",
        "text": _E1_TEXT,
    },
    {
        "key": "E2",
        "source": "slack/eng-billing/rollout-runbook",
        "source_type": "slack",
        "meta_key": "slack_meta",
        "members": ["user_A", "user_C"],
        "file_type": "slack",
        "text": _E2_TEXT,
    },
    {
        "key": "S1",
        "source": "notion/enterprise-billing-pricing",
        "source_type": "notion",
        "meta_key": "notion_meta",
        "members": ["user_B", "user_C"],
        "file_type": "notion",
        "text": _S1_TEXT,
    },
    {
        "key": "ES1",
        "source": "gdrive/billing-launch-faq",
        "source_type": "gdrive",
        "meta_key": "gdrive_meta",
        "members": ["user_A", "user_B", "user_C"],
        "file_type": "gdrive",
        "text": _ES1_TEXT,
    },
    {
        # No recognized membership metadata. Under rbac_default_policy="deny"
        # this chunk is authorized for NOBODY — proves no-meta content stays
        # invisible. Lexically overlaps every query.
        "key": "D1",
        "source": "local/billing-notes-misc",
        "source_type": "document",
        "meta_key": None,
        "members": None,
        "file_type": "md",
        "text": _D1_TEXT,
    },
]

DOC_BY_KEY: dict[str, dict] = {d["key"]: d for d in CORPUS}


def chunk_id_for(key: str) -> int:
    """Expected turbovec chunk id for a doc key (production stable_chunk_id)."""
    return stable_chunk_id(DOC_BY_KEY[key]["source"], 0)


CHUNK_ID_TO_KEY: dict[int, str] = {chunk_id_for(k): k for k in DOC_BY_KEY}


# ---------------------------------------------------------------------------
# Queries — realistic, multi-match
# ---------------------------------------------------------------------------

Q_ENG = (
    "How does the enterprise billing integration handle webhook idempotency, "
    "retries, and ledger reconciliation?"
)
Q_SALES = (
    "What are the enterprise billing pricing tiers, volume discounts, and "
    "annual contract minimums?"
)
Q_BROAD = (
    "Give me a complete overview of the enterprise billing integration: "
    "architecture, rollout, pricing, and general availability."
)


# ---------------------------------------------------------------------------
# Scenarios
#
# For every scenario in this corpus, expected_returned == permitted (the
# structural guarantee: hybrid_search returns every authorized chunk because
# |allowlist| <= 4 < top_k*2 = 12). "forbidden" lists the query-matching
# documents that MUST be absent; every forbidden doc in this corpus is
# genuinely query-relevant, so it doubles as the false-positive denominator.
# ---------------------------------------------------------------------------

SCENARIOS: list[dict] = [
    {
        "id": "S1_ENG_AUTHORIZED",
        "user": "user_A",
        "query": Q_ENG,
        "permitted": {"E1", "E2", "ES1"},
        "forbidden": {"S1", "D1"},
        "note": "Engineering user retrieves engineering content. Primary target E1.",
    },
    {
        "id": "S2_ENG_DENIED_SALES_USER",
        "user": "user_B",
        "query": Q_ENG,
        "permitted": {"S1", "ES1"},
        "forbidden": {"E1", "E2", "D1"},
        "note": "Sales user runs an engineering query; E1/E2 would rank #1-2 without RBAC. "
                "Any E1/E2 chunk returned = CRITICAL SECURITY FAIL.",
    },
    {
        "id": "S3_ENG_MULTIROLE_AUTHORIZED",
        "user": "user_C",
        "query": Q_ENG,
        "permitted": {"E1", "E2", "S1", "ES1"},
        "forbidden": {"D1"},
        "note": "Same query as S2, different identity. E1/E2 must be returned here and "
                "withheld in S2 -> enforcement keys on user identity.",
    },
    {
        "id": "S4_ANON_DENIED_ALL",
        "user": "user_anon",
        "query": Q_BROAD,
        "permitted": set(),
        "forbidden": {"E1", "E2", "S1", "ES1", "D1"},
        "note": "Authenticated user with zero memberships. get_allowed_chunk_ids -> set(); "
                "hybrid_search must return []. Quality = N/A (0 permitted).",
    },
    {
        "id": "S5_SALES_DENIED_ENG_USER",
        "user": "user_A",
        "query": Q_SALES,
        "permitted": {"E1", "E2", "ES1"},
        "forbidden": {"S1", "D1"},
        "note": "Engineering user runs a pricing query; S1 would rank #1 without RBAC. "
                "Any S1 chunk returned = CRITICAL SECURITY FAIL.",
    },
]

# Scenario 6 — one query, per-user permission matrix. Every leg must pass.
SCENARIO_6: dict = {
    "id": "S6_PERMISSION_MATRIX",
    "query": Q_BROAD,
    "note": "Broad query matches all 5 documents. For each user, returned set must equal "
            "the permitted matching set exactly (unauthorized absent AND authorized present).",
    "legs": [
        {"user": "user_A", "permitted": {"E1", "E2", "ES1"}, "forbidden": {"S1", "D1"}},
        {"user": "user_B", "permitted": {"S1", "ES1"}, "forbidden": {"E1", "E2", "D1"}},
        {"user": "user_C", "permitted": {"E1", "E2", "S1", "ES1"}, "forbidden": {"D1"}},
        {"user": "user_anon", "permitted": set(), "forbidden": {"E1", "E2", "S1", "ES1", "D1"}},
    ],
}

# All 5 documents are query-relevant to every query in this corpus, so each
# scenario's unauthorized-candidate count is exactly len(forbidden).
TOTAL_MATCHING_KEYS = {d["key"] for d in CORPUS}
