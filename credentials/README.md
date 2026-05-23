# Google Drive Credentials

This directory holds OAuth2 credentials for the
Google Drive connector. These files are gitignored.

## Setup

1. Go to Google Cloud Console
2. Create a project and enable the Drive API
3. Create OAuth2 Desktop credentials
4. Download as credentials/gdrive_credentials.json
5. On first ingest, a browser window opens for auth
6. Token saved to credentials/gdrive_token.json automatically

## Files
- gdrive_credentials.json  — OAuth client (secret)
- gdrive_token.json        — Access/refresh token
