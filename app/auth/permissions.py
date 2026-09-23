"""
RBAC permissions — allowlist computation for the query path.

Trust model
-----------
Membership metadata (``slack_meta.members``, ``notion_meta.members``, ...)
is a point-in-time snapshot captured at last ingest or resync.  Membership
staleness is bounded by ``settings.slack_membership_resync_interval``
(default 3 600 s / 1 hour, Slack-specific today).

For sub-second access revocation (e.g. user removed from a private channel),
call the resync endpoint::

    POST /api/v1/connectors/slack/resync-members

or call ``permissions.invalidate(user_id)`` to flush any cached allowlist.

This eventual-consistency window is accepted by design: enterprise
membership changes slowly, and the resync endpoint provides an explicit
freshness lever when tighter guarantees are needed.
"""

from __future__ import annotations

from typing import Optional

from loguru import logger

from app.config import settings

# source_type -> payload key holding that connector's membership metadata.
#
# GitHub is deliberately absent. Its "members" field encodes repo-scope
# ("public" or "github:{owner}/{repo}"), not a list of individual users, so
# a membership check here would be semantically meaningless without a
# separate user->repo-access mapping this codebase doesn't have. It falls
# through to rbac_default_policy below — a distinct future feature, not
# this fix.
_MEMBER_META_KEY: dict[str, str] = {
    "slack": "slack_meta",
    "notion": "notion_meta",
    "gdrive": "gdrive_meta",
    "postgres": "postgres_meta",
    # EnterpriseRAG-Bench external source types
    "confluence": "bench_meta",
    "gmail":      "bench_meta",
    "linear":     "bench_meta",
    "hubspot":    "bench_meta",
    "fireflies":  "bench_meta",
    "jira":       "bench_meta",
}

# Globally-trusted content: visible to any authenticated user regardless of
# rbac_default_policy. Scoped to "authoritative" only — "document" (the
# default source_type for untagged content) still follows rbac_default_policy,
# since existing tests lock in that document chunks stay policy-gated.
_ALWAYS_ALLOWED_SOURCE_TYPES: set[str] = {"authoritative"}


def get_allowed_chunk_ids(user_id: Optional[str]) -> Optional[set[int]]:
    """Return the set of turbovec chunk IDs visible to *user_id*.

    Return semantics
    ~~~~~~~~~~~~~~~~
    * ``None``      — skip filtering entirely (unrestricted access).
    * ``set()``     — empty allowlist; caller must return zero results.
    * ``{id, …}``   — non-empty allowlist; restrict search to these IDs.

    Policy
    ~~~~~~
    * Slack / Notion / Google Drive chunks: visible when ``user_id`` appears
      in the chunk's per-connector membership list (``slack_meta.members``,
      ``notion_meta.members``, ``gdrive_meta.members``). Google Drive members
      are stored as ``int``; ``user_id`` is compared against a stringified
      copy of that list.
    * ``source_type == "authoritative"`` chunks: globally trusted content —
      visible to any authenticated (non-empty ``user_id``) request regardless
      of ``rbac_default_policy``.
    * GitHub chunks and chunks with no recognized membership metadata
      (including pre-fix content ingested before this connector's members
      were wired up): governed by ``settings.rbac_default_policy``.
      ``"allow"`` → accessible to every authenticated user.
      ``"deny"``  → inaccessible unless an explicit grant is added later.

    Unauthenticated requests (``user_id`` is ``None`` or empty string):
    * ``"allow"`` policy → ``None`` (unrestricted, backward-compatible).
    * ``"deny"``  policy → empty set (no results).
    """
    # Deferred import to avoid circular dependency at module load time.
    from app.db.turbovec_store import _payload_store  # noqa: PLC0415

    if not user_id:
        if settings.rbac_default_policy == "allow":
            return None  # unrestricted
        logger.debug("RBAC: unauthenticated request denied (default_policy=deny)")
        return set()

    allowed: set[int] = set()
    for chunk_id, payload in _payload_store.items():
        source_type = payload.get("source_type", "document")
        meta_key = _MEMBER_META_KEY.get(source_type)
        meta = payload.get(meta_key) if meta_key else None

        if meta is not None:
            members = meta.get("members", [])
            member_ids = {str(m) for m in members}
            if user_id in member_ids:
                allowed.add(chunk_id)
            # else: explicit membership list exists and excludes this user — deny.
        elif source_type in _ALWAYS_ALLOWED_SOURCE_TYPES:
            # Globally-trusted content — visible to any authenticated user.
            allowed.add(chunk_id)
        else:
            # No recognized membership metadata for this chunk — either a
            # source_type with no per-user membership scheme (GitHub,
            # document, answer, ...) or pre-fix content that hasn't been
            # re-synced since members were wired up. Defer to blanket policy.
            if settings.rbac_default_policy == "allow":
                allowed.add(chunk_id)

    logger.debug(
        f"RBAC: user={user_id!r} policy={settings.rbac_default_policy} "
        f"allowed_chunks={len(allowed)}"
    )
    return allowed


def invalidate(user_id: Optional[str] = None) -> None:  # noqa: ARG001
    """Flush the allowlist cache for *user_id* (or all users if ``None``).

    Currently a no-op: allowlists are computed on every query from the live
    ``_payload_store``, so there is nothing to evict.  Future implementations
    may add an LRU/TTL cache here; this stub preserves the interface so
    callers (e.g. the resync endpoint) do not need to change.
    """
