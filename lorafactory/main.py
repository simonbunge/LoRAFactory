"""One local service. Both transports dispatch registered commands."""

import argparse
import asyncio
import contextlib
import errno
import json
import logging
import os
import secrets
import sys
import tempfile
import threading
from pathlib import Path

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from mcp.server.fastmcp import FastMCP
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .runner import reconcile, run_once
from .schemas import model, public_actions
from .store import Conflict, Store, redact

STATIC = Path(__file__).parent / "static"
log = logging.getLogger("lorafactory")
_WINDOWS = sys.platform == "win32"


@contextlib.contextmanager
def owner(store):
    with (store.root / ".owner").open("a+b") as f:
        if _WINDOWS:
            import msvcrt

            # All processes lock the same byte, including on a new workspace.
            f.seek(0, os.SEEK_END)
            if f.tell() == 0:
                f.write(b"\0")
                f.flush()
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise RuntimeError(
                        "Another scheduler owns this data directory"
                    ) from exc
                raise
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(
                    "Another scheduler owns this data directory"
                ) from exc
            yield


def dispatch(store, stop):
    while not stop.is_set():
        try:
            if run_once(store, stop):
                continue
        except Exception:
            log.exception("Dispatch failed")
        stop.wait(0.35)


def tick(store):
    from . import catalog

    reconcile(store)
    if hasattr(catalog, "tick"):
        catalog.tick(store)


def create_app(root, schedule=True, mcp_token=None, scopes=None):
    store = Store(root)
    session = secrets.token_urlsafe(32)
    token = mcp_token or os.getenv("LORAFACTORY_MCP_TOKEN")
    scopes = scopes or os.getenv("LORAFACTORY_MCP_SCOPES", "read").split(",")
    mcp = FastMCP("LoRAFactory", stateless_http=True, json_response=True)

    def register(name, scope):
        def tool(
            params: model(name), request_key: str | None = None
        ) -> dict[str, object]:
            return store.command(
                name, params.model_dump(exclude_unset=True), "mcp", scopes, request_key
            )

        mcp.tool(
            name=name,
            description=f"{name.replace('_', ' ').capitalize()} ({scope}). Pass the command fields in params. Use request_key for idempotent writes.",
        )(tool)

    for name, scope in public_actions().items():
        if scope in scopes or "*" in scopes:
            register(name, scope)
    transport = mcp.streamable_http_app()

    @contextlib.asynccontextmanager
    async def lifespan(app):
        async with mcp.session_manager.run():
            if not schedule:
                yield
                return
            with owner(store):
                reconcile(store, True)
                scheduler = BackgroundScheduler(timezone="UTC")
                scheduler.add_job(
                    tick,
                    "interval",
                    seconds=15,
                    args=[store],
                    coalesce=True,
                    max_instances=1,
                )
                scheduler.start()
                stop = threading.Event()
                workers = [
                    threading.Thread(target=dispatch, args=(store, stop), daemon=True)
                    for _ in range(3)
                ]
                for worker in workers:
                    worker.start()
                try:
                    tick(store)
                    yield
                finally:
                    stop.set()
                    scheduler.shutdown()
                    for worker in workers:
                        worker.join(10)

    app = FastAPI(title="LoRAFactory", lifespan=lifespan)
    app.state.store = store
    from .workers import attach

    attach(app, store)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )

    @app.middleware("http")
    async def auth(request: Request, call_next):
        path = request.url.path
        if path.startswith("/mcp"):
            if not token or not secrets.compare_digest(
                request.headers.get("authorization", "").encode(),
                ("Bearer " + token).encode(),
            ):
                return JSONResponse({"detail": "MCP bearer required"}, 401)
        elif path.startswith("/api"):
            origin = request.headers.get("origin")
            if request.cookies.get("lf_session") != session or (
                origin and origin != str(request.base_url).rstrip("/")
            ):
                return JSONResponse(
                    {"detail": "Open the local application to establish a session"}, 403
                )
        response = await call_next(request)
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/")
    def index():
        response = FileResponse(
            STATIC / "index.html", headers={"Cache-Control": "no-store"}
        )
        response.set_cookie("lf_session", session, httponly=True, samesite="strict")
        return response

    @app.get("/api/state")
    def state():
        return store.command("state", {})

    @app.get("/api/events")
    async def events(request: Request, after: int = 0):
        async def stream():
            cursor = int(request.headers.get("last-event-id") or after)
            while not await request.is_disconnected():
                for event in await asyncio.to_thread(store.events, cursor):
                    cursor = event["id"]
                    yield f"id: {cursor}\ndata: {json.dumps(event)}\n\n"
                await asyncio.sleep(0.7)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    @app.post("/api/{action}")
    def command(action: str, request: Request, p: dict = Body(...)):
        if action not in public_actions():
            raise HTTPException(404, "Unknown operation")
        try:
            return store.command(
                action,
                model(action).model_validate(p).model_dump(exclude_unset=True),
                key=request.headers.get("idempotency-key"),
            )
        except Conflict as exc:
            raise HTTPException(409, redact(exc))
        except PermissionError as exc:
            raise HTTPException(403, redact(exc))
        except (KeyError, ValueError, OSError, TypeError, RuntimeError) as exc:
            raise HTTPException(400, redact(exc))

    app.mount("/static", StaticFiles(directory=STATIC))
    app.mount("/", transport)
    return app


def main():
    parser = argparse.ArgumentParser(description="Run LoRAFactory on loopback")
    parser.add_argument("--data-dir", type=Path, default=Path.home() / ".lorafactory")
    parser.add_argument(
        "--isolated",
        action="store_true",
        help="Use a new persistent temporary workspace",
    )
    parser.add_argument("--port", type=int, default=8790)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--backup", type=Path, help="Copy stopped workspace to a new backup directory"
    )
    mode.add_argument(
        "--restore",
        type=Path,
        help="Restore trusted backup to its original, missing path",
    )
    args = parser.parse_args()
    if args.backup or args.restore:
        from .maintenance import backup, restore

        if args.isolated:
            parser.error("Specify the workspace using --data-dir")
        if args.backup:
            backup(args.data_dir, args.backup)
        else:
            restore(args.data_dir, args.restore)
        return
    root = (
        Path(tempfile.mkdtemp(prefix="lorafactory-"))
        if args.isolated
        else args.data_dir
    )
    print(f"LoRAFactory data at {root.resolve()}", flush=True)
    import uvicorn

    uvicorn.run(create_app(root), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
