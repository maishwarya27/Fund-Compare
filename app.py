"""Root WSGI entrypoint so Render/Gunicorn defaults (`gunicorn app:app`) resolve cleanly."""

from src.server import app

__all__ = ["app"]
