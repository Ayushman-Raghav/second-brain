"""Graph context provider for the Planner agent.

Loads graphify-out/graph.json at startup and exposes a context string
for any query by matching search terms against node labels.  Pure dict
lookups — no LLM calls, <10 ms per query.  Degrades gracefully when
graph files are missing.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    pass


class GraphContext:
    def __init__(self, graph_path: str, report_path: str) -> None:
        self.available = False
        self._nodes: dict[str, dict] = {}       # id → node dict
        self._label_to_id: dict[str, str] = {}  # norm_label → id
        self._adjacency: dict[str, list[str]] = defaultdict(list)  # id → [neighbor labels]
        self._report: str = ""

        self._load(graph_path, report_path)

    # ── Loading ──────────────────────────────────────────────────────────────

    def _load(self, graph_path: str, report_path: str) -> None:
        gp = Path(graph_path)
        rp = Path(report_path)

        if not gp.exists():
            logger.warning(f"GraphContext: graph file not found at {gp}")
            return
        if not rp.exists():
            logger.warning(f"GraphContext: report file not found at {rp}")
            return

        try:
            data = json.loads(gp.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning(f"GraphContext: failed to parse graph.json — {exc}")
            return

        try:
            for node in data.get("nodes", []):
                nid = node["id"]
                self._nodes[nid] = node
                norm = node.get("norm_label", node.get("label", "")).lower()
                self._label_to_id[norm] = nid
                raw_label = node.get("label", "").lower()
                if raw_label != norm:
                    self._label_to_id[raw_label] = nid

            for link in data.get("links", []):
                src = link.get("source")
                tgt = link.get("target")
                if src in self._nodes and tgt in self._nodes:
                    src_label = self._nodes[tgt].get("label", tgt)
                    tgt_label = self._nodes[src].get("label", src)
                    self._adjacency[src].append(src_label)
                    self._adjacency[tgt].append(tgt_label)
        except Exception as exc:
            logger.warning(f"GraphContext: error indexing graph — {exc}")
            return

        try:
            self._report = rp.read_text(encoding="utf-8")
        except Exception as exc:
            logger.warning(f"GraphContext: failed to read report — {exc}")
            return

        self.available = True
        logger.info(
            f"GraphContext loaded: {len(self._nodes)} nodes, "
            f"{sum(len(v) for v in self._adjacency.values()) // 2} edges"
        )

    # ── Query ─────────────────────────────────────────────────────────────────

    def _find_node_id(self, term: str) -> str | None:
        term_lower = term.lower().strip()
        if term_lower in self._label_to_id:
            return self._label_to_id[term_lower]
        for norm, nid in self._label_to_id.items():
            if term_lower in norm or norm in term_lower:
                return nid
        return None

    def get_context(self, search_terms: list[str], max_nodes: int = 5) -> str:
        """Return a compact context string for the given search terms.

        Returns an empty string when the graph is unavailable or no
        matching nodes are found — the planner proceeds normally either way.
        """
        if not self.available or not search_terms:
            return ""

        seen_ids: set[str] = set()
        lines: list[str] = []

        for term in search_terms:
            if len(seen_ids) >= max_nodes:
                break
            nid = self._find_node_id(term)
            if nid is None or nid in seen_ids:
                continue
            seen_ids.add(nid)

            node = self._nodes[nid]
            label = node.get("label", nid)
            neighbors = self._adjacency.get(nid, [])
            edge_count = len(neighbors)

            if neighbors:
                neighbor_sample = ", ".join(neighbors[:5])
                lines.append(f"- {label} ({edge_count} edges): connected to {neighbor_sample}")
            else:
                lines.append(f"- {label} (0 edges)")

        if not lines:
            return ""

        return "Knowledge graph context:\n" + "\n".join(lines)
