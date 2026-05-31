# Feature 002 — Conversation Intelligence (vertical slice)

> Drop this in second-brain at `specs/002-conversation-intelligence/spec.md`, then run the Spec-Kit flow (`/plan` → `/tasks`) and implement. It is deliberately scoped to a single weekend.

## One-line goal

One conversation goes in (transcript text, or an audio file), and a single structured object comes out: **action items, objections raised, and a drafted follow-up** — each grounded in a quote from the source. Runs locally on the existing Ollama setup.

## Why this slice

It is the smallest end-to-end proof of the sales-conversation-capture venture, and it reuses the second-brain backbone rather than rebuilding it: the connector interface, the `chunker → embedder → store` ingestion path, and the `planner / generator / evaluator` agent loop all already exist. The only genuinely new capability is the ASR front end. Treat OpenJarvis `speech/faster_whisper.py` as the reference implementation for that piece — read it, don't depend on it.

## In scope

1. **Conversation connector** — `app/connectors/conversation.py`, following the existing `slack.py` connector pattern. Accepts either `transcript: str` or `audio_path: str`.
2. **Local ASR adapter** — `app/ingestion/transcribe.py`. Wraps `faster-whisper`. Audio path → transcript text (+ segments if cheap). If the model is not installed, raise a clear error; the `transcript` path must still work so the slice is never blocked on model downloads.
3. **Reuse ingestion** — feed the transcript through the existing `chunker` → `embedder` → vector store so the conversation becomes retrievable like any other document. This is what proves the connector pattern, not new storage.
4. **Extraction flow** — `app/agents/conversation_extractor.py`. Uses the existing agent loop: `generator` produces the structured object; `evaluator` verifies every item carries a supporting quote from the transcript; one retry on failure, then return best effort with a `grounded: false` flag.
5. **API endpoint** — `POST /conversations/analyze` in the existing API routes. Returns the `ConversationAnalysis` JSON.

## Explicitly OUT of scope (do not build these)

- No live WhatsApp / Slack / messaging ingestion — that is the platform-API risk and is deferred on purpose.
- No speaker diarization in v1. Single undifferentiated transcript is fine.
- No real-time / streaming. Batch only.
- No UI, no dashboard, no multi-conversation analytics.
- No new vector store, no new LLM engine, no new top-level dependency beyond `faster-whisper`.

## Data model

```
ConversationAnalysis:
  conversation_id: str
  source: "text" | "audio"
  transcript_chars: int
  grounded: bool
  action_items: list[ActionItem]
  objections:   list[Objection]
  follow_up_draft: str

ActionItem:  { text: str, owner: str | None, source_quote: str }   # source_quote <= 15 words, verbatim
Objection:   { text: str, source_quote: str }                      # source_quote <= 15 words, verbatim
```

## Acceptance criteria

1. `POST /conversations/analyze` with `{ "transcript": "..." }` returns a valid `ConversationAnalysis`; `follow_up_draft` is non-empty.
2. With `{ "audio_path": "..." }` and `faster-whisper` installed, it transcribes then analyzes; without the model, it returns a clear, actionable error.
3. Every `action_item` and `objection` includes a `source_quote` of ≤15 words copied verbatim from the transcript. The evaluator rejects and retries once if any item lacks one.
4. The conversation is chunked, embedded, and retrievable through the existing `searcher`.
5. One unit test with a fixture transcript that runs fully offline (mock the LLM using the existing test pattern in `specs/001`). Green test = done.

## Suggested task breakdown (let `/tasks` refine)

- T1: `ConversationAnalysis` / `ActionItem` / `Objection` Pydantic models.
- T2: `conversation.py` connector (text path first, audio path second).
- T3: `transcribe.py` ASR adapter with graceful no-model behaviour.
- T4: wire transcript into existing chunker/embedder/store.
- T5: `conversation_extractor.py` using generator + evaluator with the grounding/retry rule.
- T6: `POST /conversations/analyze` route.
- T7: offline unit test + a sample transcript fixture.

## Guardrails for the implementer

- Work on a branch: `feat/002-conversation-intelligence`. Keep the diff small.
- Honour `.specify/memory/constitution.md`.
- Reuse existing modules; if you find yourself adding a second vector store or a new engine, stop — that is out of scope.
- Stop when the five acceptance criteria pass. Do not gold-plate.
