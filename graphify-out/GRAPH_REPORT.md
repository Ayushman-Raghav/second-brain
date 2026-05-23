# Graph Report - .  (2026-05-23)

## Corpus Check
- 123 files · ~58,535 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 736 nodes · 1297 edges · 71 communities (54 shown, 17 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 77 edges (avg confidence: 0.74)
- Token cost: 124,272 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Core API & Ingestion|Core API & Ingestion]]
- [[_COMMUNITY_Evaluation & Benchmarks|Evaluation & Benchmarks]]
- [[_COMMUNITY_External Connectors|External Connectors]]
- [[_COMMUNITY_GitHub Ingestion & Chunking|GitHub Ingestion & Chunking]]
- [[_COMMUNITY_Orchestration Pipeline|Orchestration Pipeline]]
- [[_COMMUNITY_Memory Guardrails|Memory Guardrails]]
- [[_COMMUNITY_Data Models & Observability|Data Models & Observability]]
- [[_COMMUNITY_Constitutional Principles|Constitutional Principles]]
- [[_COMMUNITY_Agent Loop Core|Agent Loop Core]]
- [[_COMMUNITY_RBAC Permissions|RBAC Permissions]]
- [[_COMMUNITY_Win32 Install Scripts|Win32 Install Scripts]]
- [[_COMMUNITY_Spec Kit PS Utilities|Spec Kit PS Utilities]]
- [[_COMMUNITY_Spec Kit Setup Scripts|Spec Kit Setup Scripts]]
- [[_COMMUNITY_turbovec & Connectors Docs|turbovec & Connectors Docs]]
- [[_COMMUNITY_Claude Skills Manifests|Claude Skills Manifests]]
- [[_COMMUNITY_Spec Kit Git Commands|Spec Kit Git Commands]]
- [[_COMMUNITY_Generator Module|Generator Module]]
- [[_COMMUNITY_Branch Naming (Bash)|Branch Naming (Bash)]]
- [[_COMMUNITY_Integration Config JSON|Integration Config JSON]]
- [[_COMMUNITY_Workflow Registry|Workflow Registry]]
- [[_COMMUNITY_Feature Creation (PS)|Feature Creation (PS)]]
- [[_COMMUNITY_Spec Kit Feature Config|Spec Kit Feature Config]]
- [[_COMMUNITY_Trace Store|Trace Store]]
- [[_COMMUNITY_Spec Kit Templates|Spec Kit Templates]]
- [[_COMMUNITY_Branch Utilities (PS)|Branch Utilities (PS)]]
- [[_COMMUNITY_LLM Config & API Keys|LLM Config & API Keys]]
- [[_COMMUNITY_Observability Routes|Observability Routes]]
- [[_COMMUNITY_Benchmark Findings Docs|Benchmark Findings Docs]]
- [[_COMMUNITY_Git Common (Bash)|Git Common (Bash)]]
- [[_COMMUNITY_pywin32 Test Runner|pywin32 Test Runner]]
- [[_COMMUNITY_Model Router|Model Router]]
- [[_COMMUNITY_Git Common (PS)|Git Common (PS)]]
- [[_COMMUNITY_Auto-commit (Bash)|Auto-commit (Bash)]]
- [[_COMMUNITY_Init Repo (Bash)|Init Repo (Bash)]]
- [[_COMMUNITY_Constitution Template|Constitution Template]]
- [[_COMMUNITY_Feature Directory Config|Feature Directory Config]]
- [[_COMMUNITY_Recall@K Metric|Recall@K Metric]]
- [[_COMMUNITY_Citation Validity Metric|Citation Validity Metric]]
- [[_COMMUNITY_Token Faithfulness Metric|Token Faithfulness Metric]]
- [[_COMMUNITY_Unsupported Token Metric|Unsupported Token Metric]]
- [[_COMMUNITY_Spec Kit Core Manifest|Spec Kit Core Manifest]]
- [[_COMMUNITY_Spec Kit Checklist Template|Spec Kit Checklist Template]]
- [[_COMMUNITY_Notion Basics Doc|Notion Basics Doc]]
- [[_COMMUNITY_Platform Ownership|Platform Ownership]]
- [[_COMMUNITY_Groq API Key Setup|Groq API Key Setup]]
- [[_COMMUNITY_Feature User Stories|Feature User Stories]]

## God Nodes (most connected - your core abstractions)
1. `_ingest_file()` - 22 edges
2. `_make_repo()` - 21 edges
3. `_connector()` - 21 edges
4. `SlackConnector` - 19 edges
5. `upsert_chunks()` - 19 edges
6. `hybrid_search()` - 19 edges
7. `run_pipeline()` - 18 edges
8. `get_allowed_chunk_ids()` - 18 edges
9. `NotionConnector` - 17 edges
10. `BenchmarkRunner` - 16 edges

## Surprising Connections (you probably didn't know these)
- `RetrievalContract Schema (specs/001)` --semantically_similar_to--> `RetrievalContract (Planner Output)`  [INFERRED] [semantically similar]
  specs/001-agentic-harness-loop/data-model.md → data/sample_docs/data-model.md
- `RBAC Enforced Inside Retrieval Kernel` --semantically_similar_to--> `Principle I: Permissions Before Retrieval`  [INFERRED] [semantically similar]
  README.md → .specify/memory/constitution.md
- `Observability Dashboard` --semantically_similar_to--> `Principle VI: Observability Is First-Class`  [INFERRED] [semantically similar]
  README.md → .specify/memory/constitution.md
- `Evaluator Retry Loop (max 3 attempts)` --semantically_similar_to--> `Principle V: Bounded Retries`  [INFERRED] [semantically similar]
  README.md → .specify/memory/constitution.md
- `Implementation Plan: Agentic Harness Loop (specs/001)` --semantically_similar_to--> `Implementation Plan: Agentic Harness Loop`  [INFERRED] [semantically similar]
  specs/001-agentic-harness-loop/plan.md → data/sample_docs/plan.md

## Hyperedges (group relationships)
- **Three-Agent Pipeline over Hybrid Retrieval with Groq LLM** — readme_three_agent_pipeline, readme_hybrid_retrieval, readme_groq_llm [EXTRACTED 1.00]
- **Spec Kit Git Extension Hooks Drive Full SDD Workflow** — speckit_git_extension, speckit_extensions_yml, speckit_workflow_full_sdd [EXTRACTED 1.00]
- **turbovec Enforces RBAC and Atomicity for Safe Index Updates** — readme_turbovec, readme_rbac_inside_retrieval, readme_atomic_checkpoint [EXTRACTED 1.00]
- **In-Memory Pipeline Data Flow (RetrievalContract â†’ RankedChunk â†’ GeneratorResponse â†’ EvaluationVerdict â†’ PipelineResponse)** — data_model_retrieval_contract, data_model_ranked_chunk, data_model_generator_response, data_model_evaluation_verdict, data_model_pipeline_response [EXTRACTED 1.00]
- **Spec Kit SDD Workflow (specify â†’ plan â†’ tasks â†’ implement)** — spec_template_feature_specification, plan_template_implementation_plan, tasks_template_task_list, speckit_workflow_full_sdd_cycle [EXTRACTED 1.00]
- **Memory Guardrails + Retrieval Trust Triad (Source Tagging, Composite Confidence, Authoritative Boost)** — memory_retrieval_source_tagging, memory_retrieval_composite_confidence, memory_retrieval_authoritative_source_boost [EXTRACTED 0.95]

## Communities (71 total, 17 thin omitted)

### Community 0 - "Core API & Ingestion"
Cohesion: 0.05
Nodes (72): use_tmp_dir(), ask_stream(), AskRequest, ingest_directory(), _ingest_file(), ingest_uploaded_file(), IngestDirRequest, Stream generator tokens via Server-Sent Events.      Planner and retrieval run f (+64 more)

### Community 1 - "Evaluation & Benchmarks"
Cohesion: 0.05
Nodes (29): _avg(), build_report(), get_benchmarks(), _load(), Benchmark report: reads benchmarks.jsonl and returns per-metric averages, per-co, Return benchmark report: per-metric averages, complexity-tier breakdown, trend., BenchmarkResult, BenchmarkRunner (+21 more)

### Community 2 - "External Connectors"
Cohesion: 0.06
Nodes (38): GitHubSyncRequest, notion_resync_members(), notion_sync(), NotionResyncMembersRequest, NotionSyncRequest, Fetch messages from a Slack channel and write raw files to .raw/slack/.      Aft, Re-fetch channel members and flush the RBAC allowlist cache.      Call after add, Fetch pages from a Notion workspace and write raw files to .raw/notion/.      Af (+30 more)

### Community 3 - "GitHub Ingestion & Chunking"
Cohesion: 0.11
Nodes (38): Chunk, ChunkMetadata, GitHubConnector, ingest(), GitHub connector — READMEs, merged PRs, and recent commit messages.  Ingests thr, Return one Chunk per merged PR (newest first, up to max_prs)., Return one Chunk per non-merge commit in the last days_back days., Ingest GitHub content for one or more repos.      Errors for individual repos ar (+30 more)

### Community 4 - "Orchestration Pipeline"
Cohesion: 0.10
Nodes (39): _file_answer(), _post_stream_eval(), Run evaluator, guardrails, benchmarks, and persistence after streaming ends., Streaming variant of run_pipeline.      Yields raw generator tokens as they arri, run_streaming_pipeline(), github_sync(), Ingest README, merged PRs, and recent commits from GitHub repositories.      Chu, health() (+31 more)

### Community 5 - "Memory Guardrails"
Cohesion: 0.10
Nodes (38): Enum, CompositeConfidence, ConfidenceGate, DecayEngine, KnowledgePromotion, Advance a chunk one stage through: generated → evaluated → approved → authoritat, Weighted composite of five independent confidence signals (each 0.0–1.0)., Return True iff the chunk passes its ingestion quality threshold. (+30 more)

### Community 6 - "Data Models & Observability"
Cohesion: 0.07
Nodes (34): Generator Padding â€” Omission Over Synthesis Rule, Confidence Chart (last 20 queries), Second Brain Observability Dashboard, Recent Traces Table, EvaluationVerdict (Evaluator Output), GeneratorResponse (Generator Output), PipelineResponse (Orchestrator Output / POST /ask body), RankedChunk (Retrieval Output) (+26 more)

### Community 7 - "Constitutional Principles"
Cohesion: 0.10
Nodes (34): Principle V: Bounded Retries, Principle VII: Cost-Aware By Default, Principle II: Grounded Over Fluent, Principle IV: Hard-Threshold Evaluation, Principle VI: Observability Is First-Class, Principle I: Permissions Before Retrieval, Second Brain Constitution v2.0.0, Principle III: Separation of Generation and Evaluation (+26 more)

### Community 8 - "Agent Loop Core"
Cohesion: 0.14
Nodes (26): run_evaluator(), _hot_cache_path(), read_hot_cache(), write_hot_cache(), run_pipeline(), run_planner(), _mock_client(), test_evaluator_grounding_fail() (+18 more)

### Community 9 - "RBAC Permissions"
Cohesion: 0.16
Nodes (24): get_allowed_chunk_ids(), RBAC permissions — allowlist computation for the query path.  Trust model ------, Return the set of turbovec chunk IDs visible to *user_id*.      Return semantics, _ingest_chunks_for_search(), RBAC permissions tests.  Unit tests exercise get_allowed_chunk_ids logic against, Ingest two Slack chunks (member_a only) + one doc chunk via turbovec., Insert a single Slack chunk and return its integer chunk ID., Insert a non-Slack document chunk and return its integer chunk ID. (+16 more)

### Community 10 - "Win32 Install Scripts"
Cohesion: 0.17
Nodes (19): CopyTo(), create_shortcut(), fixup_dbi(), get_root_hkey(), get_shortcuts_folder(), get_special_folder_path(), get_system_dir(), install() (+11 more)

### Community 11 - "Spec Kit PS Utilities"
Cohesion: 0.23
Nodes (11): Find-FeatureDirByPrefix(), Find-SpecifyRoot(), Get-CurrentBranch(), Get-FeatureDirFromBranchPrefixOrExit(), Get-FeaturePathsEnv(), Get-Python3Command(), Get-RepoRoot(), Get-SpecKitEffectiveBranchName() (+3 more)

### Community 12 - "Spec Kit Setup Scripts"
Cohesion: 0.13
Nodes (14): files, .specify/scripts/powershell/check-prerequisites.ps1, .specify/scripts/powershell/common.ps1, .specify/scripts/powershell/create-new-feature.ps1, .specify/scripts/powershell/setup-plan.ps1, .specify/scripts/powershell/setup-tasks.ps1, .specify/templates/checklist-template.md, .specify/templates/constitution-template.md (+6 more)

### Community 13 - "turbovec & Connectors Docs"
Cohesion: 0.16
Nodes (14): Corpus Gaps Resolution, Notion Connector, RBAC Logic in turbovec (not connectors), Slack Connector, turbovec Vector Store (app/db/turbovec_store.py), Authoritative Source Boost (1.3x in SIMD Kernel), System Config: Embeddings (all-MiniLM-L6-v2, 384-dim), System Config: turbovec Engine (+6 more)

### Community 14 - "Claude Skills Manifests"
Cohesion: 0.14
Nodes (13): files, .claude/skills/speckit-analyze/SKILL.md, .claude/skills/speckit-checklist/SKILL.md, .claude/skills/speckit-clarify/SKILL.md, .claude/skills/speckit-constitution/SKILL.md, .claude/skills/speckit-implement/SKILL.md, .claude/skills/speckit-plan/SKILL.md, .claude/skills/speckit-specify/SKILL.md (+5 more)

### Community 15 - "Spec Kit Git Commands"
Cohesion: 0.21
Nodes (13): CLAUDE.md Project Instructions, speckit.git.commit Command, speckit.git.feature Command, speckit.git.initialize Command, speckit.git.remote Command, speckit.git.validate Command, Spec Kit Extensions Config (extensions.yml), Spec Kit Feature Directory Config (+5 more)

### Community 16 - "Generator Module"
Cohesion: 0.35
Nodes (9): _format_chunks(), Stream generator tokens as they arrive, then yield a METADATA sentinel.      Eve, run_generator(), run_generator_stream(), _mock_client(), test_generator_happy_path(), test_generator_insufficient_context(), test_generator_respects_token_budget() (+1 more)

### Community 17 - "Branch Naming (Bash)"
Cohesion: 0.20
Nodes (3): _extract_highest_number(), get_highest_from_branches(), create-new-feature.sh script

### Community 18 - "Integration Config JSON"
Cohesion: 0.20
Nodes (9): invoke_separator, script, default_integration, installed_integrations, integration, integration_settings, claude, integration_state_schema (+1 more)

### Community 19 - "Workflow Registry"
Cohesion: 0.20
Nodes (9): schema_version, description, installed_at, name, source, updated_at, version, workflows (+1 more)

### Community 20 - "Feature Creation (PS)"
Cohesion: 0.39
Nodes (7): ConvertTo-CleanBranchName(), Get-BranchName(), Get-HighestNumberFromBranches(), Get-HighestNumberFromNames(), Get-HighestNumberFromRemoteRefs(), Get-HighestNumberFromSpecs(), Get-NextBranchNumber()

### Community 21 - "Spec Kit Feature Config"
Cohesion: 0.22
Nodes (8): ai, ai_skills, branch_numbering, context_file, here, integration, script, speckit_version

### Community 22 - "Trace Store"
Cohesion: 0.25
Nodes (7): get_stats(), get_traces(), log_trace(), In-memory observability trace store.  Stores the last MAX_ENTRIES pipeline resul, Extract and store one pipeline result. Drops the oldest when full., Return the most recent *limit* traces, newest first., Return aggregate stats across all stored traces.

### Community 23 - "Spec Kit Templates"
Cohesion: 0.32
Nodes (8): Constitution Check Gate, Implementation Plan Template, Feature Specification Template, User Story with Priority and Independent Test, Full SDD Cycle Workflow, Review Gate (approve/reject), MVP First Incremental Delivery Strategy, Task List Template

### Community 24 - "Branch Utilities (PS)"
Cohesion: 0.46
Nodes (7): ConvertTo-CleanBranchName(), Get-BranchName(), Get-HighestNumberFromBranches(), Get-HighestNumberFromNames(), Get-HighestNumberFromRemoteRefs(), Get-HighestNumberFromSpecs(), Get-NextBranchNumber()

### Community 27 - "Observability Routes"
Cohesion: 0.40
Nodes (4): get_stats(), get_traces(), Return the most recent pipeline traces, newest first., Return aggregate stats across all stored pipeline traces.

### Community 28 - "Benchmark Findings Docs"
Cohesion: 0.40
Nodes (5): 8B Evaluator False Negatives, Groq Daily Token Quota Limitation, Model Router for Quota Optimization, Planner Over-classification Fix, System Config: Groq LLM Provider (Tiered Models)

### Community 31 - "pywin32 Test Runner"
Cohesion: 0.60
Nodes (4): find_and_run(), main(), A test runner for pywin32, run_test()

### Community 32 - "Model Router"
Cohesion: 0.67
Nodes (3): ModelAssignment, Route agents to models based on query complexity.      Planner is always SMALL r, route()

## Knowledge Gaps
- **75 isolated node(s):** `feature_directory`, `ai`, `ai_skills`, `branch_numbering`, `context_file` (+70 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **17 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `ingest()` connect `GitHub Ingestion & Chunking` to `External Connectors`?**
  _High betweenness centrality (0.062) - this node is a cross-community bridge._
- **Why does `run_pipeline()` connect `Agent Loop Core` to `Core API & Ingestion`, `Orchestration Pipeline`, `Memory Guardrails`, `RBAC Permissions`, `Generator Module`?**
  _High betweenness centrality (0.035) - this node is a cross-community bridge._
- **Why does `run_benchmarks()` connect `Orchestration Pipeline` to `Agent Loop Core`, `Evaluation & Benchmarks`?**
  _High betweenness centrality (0.028) - this node is a cross-community bridge._
- **Are the 30 inferred relationships involving `str` (e.g. with `slack_sync()` and `slack_resync_members()`) actually correct?**
  _`str` has 30 INFERRED edges - model-reasoned connections that need verification._
- **Are the 5 inferred relationships involving `SlackConnector` (e.g. with `SlackSyncRequest` and `ResyncMembersRequest`) actually correct?**
  _`SlackConnector` has 5 INFERRED edges - model-reasoned connections that need verification._
- **What connects `feature_directory`, `ai`, `ai_skills` to the rest of the system?**
  _174 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Core API & Ingestion` be split into smaller, more focused modules?**
  _Cohesion score 0.0526006464883926 - nodes in this community are weakly interconnected._