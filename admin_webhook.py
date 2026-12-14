"""Backward-compatible entrypoint exposing the unified GenRAG FastAPI app."""

from api.deps import get_current_admin
from api.main import app
from api.routers.admin import WebhookPayload, process_admin_webhook

__all__ = ["app", "get_current_admin", "WebhookPayload", "process_admin_webhook"]

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
