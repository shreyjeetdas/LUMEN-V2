"""Serve the built frontend after the existing API routes in the container."""

from fastapi.staticfiles import StaticFiles

from app.main import app

app.mount("/", StaticFiles(directory="../web", html=True))
