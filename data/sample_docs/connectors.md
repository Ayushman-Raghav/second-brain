# Connectors

## Currently Active Connectors

### Slack Connector
- File: app/ingestion/slack_connector.py
- Status: Active
- Ingests: Messages, threads
- Permission model: Slack workspace membership 
  mapped to turbovec allowlist entries
- Users only retrieve messages from channels 
  they are members of

### Notion Connector
- File: app/ingestion/notion_connector.py
- Status: Active
- Ingests: Pages, databases
- Permission model: Notion page membership 
  resolved at ingestion time

## Planned Connectors (Not Yet Built)
- Google Drive connector
- Git / GitHub connector

## Adding a New Connector
1. Create app/ingestion/your_connector.py
2. Implement ingest() returning List[Chunk] 
   with source, content, members, metadata
3. Register in orchestrator.py
4. RBAC logic lives in turbovec, not in connectors