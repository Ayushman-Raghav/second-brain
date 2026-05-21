---
source: notion/367cadf5-ffbf-80f7-bdf2-e0b35003eea7
page_id: 367cadf5-ffbf-80f7-bdf2-e0b35003eea7
title: Second Brain Project
url: https://www.notion.so/Second-Brain-Project-367cadf5ffbf80f7bdf2e0b35003eea7
created_time: 2026-05-21T10:47:00.000Z
last_edited: 2026-05-21T13:51:00.000Z
author: 367d872b-594c-8126-9aa2-0002a83b36ba
members:
  - 367d872b-594c-8126-9aa2-0002a83b36ba
  - 367cadf5-ffbf-811e-802c-0027520cc417
---

# Second Brain Project Notes

## Architecture Decisions

We chose turbovec over Qdrant because RBAC is enforced inside the SIMD search kernel.
Documents outside a user's permission set are never scored or seen by the LLM.
turbovec also compresses vectors to 4-bit, giving 8x memory reduction.

## Agent Pipeline

The system uses three agents in sequence:

- Planner: expands the user query into a retrieval plan with success criteria

- Generator: builds a grounded response against the plan

- Evaluator: checks grounding, hallucination, and completeness with hard thresholds

## Models

All three agents run on Groq using llama-3.3-70b-versatile.
Groq free tier gives 100K tokens per day which is enough for development.

## Connectors Built

- Slack connector: syncs messages from a channel into .raw/slack/

- Notion connector: syncs pages from a workspace into .raw/notion/

## Next Steps

- Build the model router for cost optimisation

- Add observability and full pipeline traces

- Enterprise hardening: SSO, audit logs

## Connectors Built

### Slack Connector

The Slack connector syncs messages from a single channel into .raw/slack/ as markdown files.
Each file has YAML frontmatter with: source, channel, channel_id, timestamp, thread_ts,
message_ts, author, and members list for RBAC. The sync() method fetches messages,
writes new files, and deletes stale files for messages removed from Slack.

### Notion Connector

The Notion connector fetches pages from a Notion workspace via the Notion API.
Each page is written as a markdown file into .raw/notion/ with YAML frontmatter containing:
source, page_id, title, url, created_time, last_edited, author, and members for RBAC.
The sync() method handles stale file cleanup automatically.

Both connectors follow the same pattern: sync to raw files, then ingest via the
/api/v1/ingest/directory endpoint to push chunks into the turbovec vector store.

## Next Steps

The remaining roadmap items are:

1. Model router — routes queries to small, medium, or large LLMs based on complexity
and token budget to reduce Groq API costs

1. Observability dashboard — real-time dashboard showing pass rate, confidence scores,
avg attempts, grounding and hallucination scores per query (now complete)

1. Google Drive connector — third connector to prove the pattern generalises beyond
Slack and Notion

1. Enterprise hardening — SSO integration, audit logs, per-user RBAC enforcement,
rate limiting, and production deployment configuration

1. Agent workflows and automation — multi-step agentic tasks triggered by queries,
such as summarising a channel or generating weekly reports
