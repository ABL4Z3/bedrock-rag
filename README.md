# AWS Bedrock RAG — Railway deployment

Quick steps to deploy on Railway:

1. Create a new Railway project and link your GitHub repository `ABL4Z3/bedrock-rag`.
2. In Railway project settings, add the required environment variables (do NOT commit secrets):
   - `AWS_ACCESS_KEY_ID`
   - `AWS_SECRET_ACCESS_KEY`
   - `AWS_REGION` (e.g. `eu-north-1`)
   - `KNOWLEDGE_BASE_ID`
   - `MODEL_ARN`
   - `S3_BUCKET`
   - `DATA_SOURCE_ID`
3. Railway uses `Procfile` to run the app. The service listens on the port provided in `$PORT`.
4. Railway will install dependencies from `requirements.txt` and use `runtime.txt` for Python version.
5. After deployment, check logs in the Railway dashboard and ensure ingestion/Bedrock access works.

Local testing:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Security:

- Do NOT commit `.env` or credentials. Use Railway environment variables or a secrets manager.
- Rotate any exposed credentials immediately.
