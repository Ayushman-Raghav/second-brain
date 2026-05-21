"""
RBAC permissions — allowlist computation for the query path.

Trust model
-----------
``slack_meta.members`` is a point-in-time snapshot captured at last ingest
or resync.  Membership staleness is bounded by
``settings.slack_membership_resync_interval`` (default 3 600 s / 1 hour).

For sub-second access revocation (e.g. user removed from a private channel),
call the resync endpoint::

    POST /api/v1/connectors/slack/resync-members

or call ``permissions.invalidate(user_id)`` to flush any cached allowlist.

This eventual-consistency window is accepted by design: enterprise Slack
membership changes slowly, and the resync endpoint provides an explicit
freshness lever when tighter guarantees are needed.
"""

from __future__ import annotations

from typing import Optional

from loguru import logger

from app.config import settings


def get_allowed_chunk_ids(user_id: Optional[str]) -> Optional[set[int]]:
    """Return the set of turbovec chunk IDs visible to *user_id*.

    Return semantics
    ~~~~~~~~~~~~~~~~
    * ``None``      — skip filtering entirely (unrestricted access).
    * ``set()``     — empty allowlist; caller must return zero results.
    * ``{id, …}``   — non-empty allowlist; restrict search to these IDs.

    Policy
    ~~~~~~
    * Slack chunks: visible when ``user_id`` appears in the chunk's
      ``slack_meta.members`` list.
    * Non-Slack chunks: governed by ``settings.rbac_default_policy``.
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

        if source_type == "slack":
            members: list[str] = (payload.get("slack_meta") or {}).get("members", [])
            if user_id in members:
                allowed.add(chunk_id)
        else:
            if settings.rbac_default_policy == "allow":
                allowed.add(chunk_id)
            # "deny" → non-Slack chunk not added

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
