---
source: notion/367cadf5-ffbf-80f7-bdf2-e0b35003eea7
page_id: 367cadf5-ffbf-80f7-bdf2-e0b35003eea7
title: The Notion Basics
url: https://www.notion.so/The-Notion-Basics-367cadf5ffbf80f7bdf2e0b35003eea7
created_time: 2026-05-21T10:47:00.000Z
last_edited: 2026-05-21T10:49:00.000Z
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
