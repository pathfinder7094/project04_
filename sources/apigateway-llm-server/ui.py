"""T-137: the web page, built by Vite + Astryx into web/dist, under one same-origin CSP (ADR-058).

The page is static HTML that loads its hashed script and stylesheet from /ui/assets and gets its data only through
fetch(), rendered as text. Only files the build wrote are served."""

import json
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse, HTMLResponse

DIST = Path(__file__).parent / "web" / "dist"
CSP = "; ".join((
    "default-src 'none'", "script-src 'self'", "style-src 'self'", "font-src 'self'", "img-src 'self' data:",
    "connect-src 'self'", "base-uri 'none'", "form-action 'none'", "frame-ancestors 'none'",
))
NOSNIFF = {"X-Content-Type-Options": "nosniff"}

MANIFEST: dict[str, dict] = json.loads((DIST / ".vite" / "manifest.json").read_text(encoding="utf-8"))
PAGES = {entry.removesuffix(".html"): (DIST / entry).read_text(encoding="utf-8") for entry in MANIFEST if entry.endswith(".html")}
ASSETS = {path.name: path for path in (DIST / "assets").iterdir()}


def page(name: str) -> HTMLResponse:
    return HTMLResponse(PAGES[name], headers={"Content-Security-Policy": CSP, **NOSNIFF, "Cache-Control": "no-cache"})


def asset(name: str) -> FileResponse:
    path = ASSETS.get(name)
    if path is None:
        raise HTTPException(status_code=404)
    return FileResponse(path, headers={**NOSNIFF, "Cache-Control": "public, max-age=31536000, immutable"})
