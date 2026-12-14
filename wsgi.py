"""WSGI entrypoint for production servers (Gunicorn / Render / Railway)."""

from src.app import create_app

app = create_app()
