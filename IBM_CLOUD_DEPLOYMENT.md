# IBM Cloud Deployment

MATLP_AI can be packaged as a single container and deployed to IBM Cloud Code Engine. The container serves the React app and FastAPI API from one HTTPS endpoint.

## Before deploying

- IBM Cloud account with Code Engine access and an IBM Cloud CLI login.
- A PostgreSQL database reachable from Code Engine. The application requires PostgreSQL in production; IBM Cloud Databases for PostgreSQL is a separately priced service.
- Production secrets stored in Code Engine secrets, never in Git or the container image: `DATABASE_URL`, `JWT_SECRET_KEY`, and `IBM_CLOUD_API_KEY`.
- `WATSONX_PROJECT_ID`, `WATSONX_URL`, and `WATSONX_MODEL_ID` for live IBM Granite inference.
- A persistent storage plan for uploaded files and the Chroma vector index. Code Engine container filesystems are not a durable document store.

## Container

The root `Dockerfile` builds the frontend and Python backend into one image. The API serves the SPA when `frontend/dist` is present. It listens on port 8080 and applies Alembic migrations before starting.

Build locally after Docker is available:

```sh
docker build -t matlp-ai:latest .
docker run --rm -p 8080:8080 --env-file .env matlp-ai:latest
```

Do not use a development `.env` for a public deployment. Configure Code Engine environment variables and secrets with production values instead. Set `APP_ENV=production`, `APP_HOST=0.0.0.0`, `PORT=8080`, `APP_PORT=8080`, `REQUIRE_AUTHENTICATION=true`, `REFRESH_COOKIE_SECURE=true`, and `CORS_ALLOWED_ORIGINS` to the deployed site origin.

## Persistence and capacity

The application writes uploaded files, generated exports, voice audio, and ChromaDB data below `STORAGE_ROOT` / `CHROMA_PERSIST_DIR`. These paths must be backed by durable storage before accepting real user uploads. Do not bundle local `backend/data` into the image. The RAG embedding model and Python dependencies require substantial memory and image storage; provision adequate Code Engine capacity and check current account quotas and pricing before deployment.

The image entrypoint runs database migrations at startup. Keep the Code Engine app at one active instance during initial deployment until migration behavior and the shared storage arrangement are verified.
