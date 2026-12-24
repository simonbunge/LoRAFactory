"""One local service. Both transports dispatch registered commands."""

import argparse
import asyncio
import contextlib
import json
import logging
import os
import secrets
import sys
import tempfile
import threading
from contextvars import ContextVar
from pathlib import Path

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from mcp.server.fastmcp import FastMCP
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import accounts, engine_installs, engines, users
from .retirement import MESSAGE, RETIRED_ACTIONS
from .runner import reconcile, run_once
from .schemas import model, public_actions
from .store import Conflict, Store, redact

STATIC = Path(__file__).parent / "static"
log = logging.getLogger("lorafactory")
_WINDOWS = sys.platform == "win32"


def owner(store):
    from .ownership import owner as lock

    return lock(store, _WINDOWS)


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
    engine_installs.reconcile(store)
    if hasattr(catalog, "tick"):
        catalog.tick(store)


def verification_origin(value):
    """Validate an advertised administrator portal origin."""
    from urllib.parse import urlsplit

    try:
        url = urlsplit(value)
        port = url.port
    except ValueError as exc:
        raise ValueError("Invalid administrator portal origin") from exc
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.path not in ("", "/")
        or url.query
        or url.fragment
        or "?" in value
        or "#" in value
        or (port is not None and not 0 < port < 65536)
        or any(c.isspace() for c in value)
        or (
            url.scheme == "http"
            and url.hostname not in ("127.0.0.1", "::1", "localhost")
        )
    ):
        raise ValueError("Use an HTTPS origin or a loopback HTTP origin")
    return value.rstrip("/")


def worker_app(store, owner_port, verification_uri=None):
    """Only worker protocol routes, with no owner cookie, MCP or documentation."""
    from .workers import attach

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    origin = (
        verification_origin(verification_uri)
        if verification_uri
        else f"http://127.0.0.1:{owner_port}"
    )
    app.state.verification_uri = origin + "/#users"
    attach(app, store)
    return app


@contextlib.contextmanager
def listener(store, settings, name="worker"):
    if settings is None or not getattr(settings, name + "_port", None):
        yield
        return
    from time import monotonic, sleep

    import uvicorn

    config = uvicorn.Config(
        worker_app(store, settings.port, getattr(settings, "verification_origin", None))
        if name == "worker"
        else create_app(
            store.root,
            schedule=False,
            portal=True,
            portal_host=settings.user_origin_host,
        ),
        host=getattr(settings, name + "_host"),
        port=getattr(settings, name + "_port"),
        ssl_certfile=getattr(settings, name + "_cert"),
        ssl_keyfile=getattr(settings, name + "_key"),
        proxy_headers=False,
        access_log=False,
    )
    # Fail at startup on a bad certificate or occupied port.
    config.load()
    sock = config.bind_socket()
    server = uvicorn.Server(config)
    thread = threading.Thread(
        target=server.run, kwargs={"sockets": [sock]}, daemon=True
    )
    thread.start()
    try:
        deadline = monotonic() + 10
        while not server.started:
            if not thread.is_alive() or monotonic() >= deadline:
                raise RuntimeError(f"{name} listener could not start")
            sleep(0.02)
        yield
    finally:
        server.should_exit = True
        thread.join(10)
        sock.close()


def create_app(
    root,
    schedule=True,
    mcp_token=None,
    scopes=None,
    worker_listener=None,
    portal=False,
    portal_host=None,
):
    if portal and schedule:
        raise ValueError("The user portal cannot own a scheduler")
    store = Store(root)
    users.initialize(store)
    session = secrets.token_urlsafe(32)
    token = mcp_token or os.getenv("LORAFACTORY_MCP_TOKEN")
    scopes = scopes or os.getenv("LORAFACTORY_MCP_SCOPES", "read").split(",")
    principal = ContextVar("authenticated_principal", default=None)
    security = None
    if portal and portal_host:
        from mcp.server.transport_security import TransportSecuritySettings

        security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*", portal_host + ":*"],
            allowed_origins=[
                "https://" + portal_host + ":*",
                "http://127.0.0.1:*",
                "http://localhost:*",
            ],
        )
    mcp = FastMCP(
        "LoRAFactory",
        stateless_http=True,
        json_response=True,
        transport_security=security,
    )

    def register(name, scope):
        def tool(
            params: model(name), request_key: str | None = None
        ) -> dict[str, object]:
            actor = principal.get()
            if not actor:
                raise PermissionError("Missing MCP identity")
            return store.command(
                name,
                params.model_dump(exclude_unset=True),
                actor,
                ("*",) if portal else scopes,
                request_key,
            )

        mcp.tool(
            name=name,
            description=f"{name.replace('_', ' ').capitalize()} ({scope}). Pass the command fields in params. Use request_key for idempotent writes.",
        )(tool)

    for name, scope in public_actions().items():
        if portal or scope in scopes or "*" in scopes:
            register(name, scope)
    transport = mcp.streamable_http_app()

    @contextlib.asynccontextmanager
    async def lifespan(app):
        async with mcp.session_manager.run():
            if not schedule:
                try:
                    yield
                finally:
                    if not portal:
                        engines.shutdown(store)
                return
            with (
                owner(store),
                listener(store, worker_listener),
                listener(store, worker_listener, "user"),
            ):
                reconcile(store, True)
                engines.reconcile(store)
                engine_installs.reconcile(store)
                scheduler = BackgroundScheduler(timezone="UTC")
                scheduler.add_job(
                    tick,
                    "interval",
                    seconds=15,
                    args=[store],
                    coalesce=True,
                    max_instances=1,
                )
                from . import campaigns

                scheduler.add_job(
                    campaigns.tick,
                    "interval",
                    seconds=2,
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
                    engines.shutdown(store)

    app = FastAPI(title="LoRAFactory", lifespan=lifespan)
    app.state.store = store
    if not portal:
        from .workers import attach

        attach(app, store)
        app.add_middleware(
            TrustedHostMiddleware,
            allowed_hosts=["localhost", "127.0.0.1", "testserver"],
        )
    else:

        @app.post("/account/login")
        def login(request: Request, p: dict):
            credential = p.get("token", "")
            try:
                actor = accounts.authenticate(store, credential)
            except PermissionError:
                raise HTTPException(401, "Invalid or revoked access token")
            response = JSONResponse(accounts.profile(store, actor))
            response.set_cookie(
                "lf_member",
                credential,
                httponly=True,
                samesite="strict",
                secure=request.url.scheme == "https",
            )
            return response

        @app.post("/account/logout")
        def logout():
            response = JSONResponse({"signed_out": True})
            response.delete_cookie("lf_member")
            return response

    def credentials(request):
        header = request.headers.get("authorization", "")
        if header:
            return (
                header.removeprefix("Bearer ") if header.startswith("Bearer ") else ""
            )
        return request.cookies.get("lf_member", "") if portal else ""

    @app.middleware("http")
    async def auth(request: Request, call_next):
        path = request.url.path
        actor = None
        if path.startswith(("/account", "/api", "/mcp")):
            origin = request.headers.get("origin")
            if origin and origin != str(request.base_url).rstrip("/"):
                return JSONResponse({"detail": "Unexpected origin"}, 403)
        if path.startswith("/mcp"):
            if portal:
                try:
                    actor = accounts.authenticate(
                        store,
                        request.headers.get("authorization", "").removeprefix(
                            "Bearer "
                        ),
                    )
                except PermissionError:
                    return JSONResponse({"detail": "User bearer required"}, 401)
            elif not token or not secrets.compare_digest(
                request.headers.get("authorization", "").encode(),
                ("Bearer " + token).encode(),
            ):
                return JSONResponse({"detail": "MCP bearer required"}, 401)
            else:
                actor = "mcp"
        elif path.startswith("/api"):
            if portal or request.headers.get("authorization"):
                try:
                    actor = accounts.authenticate(store, credentials(request))
                except PermissionError:
                    return JSONResponse(
                        {"detail": "Sign in with an active account"}, 401
                    )
            elif request.cookies.get("lf_session") == session:
                actor = "owner"
            else:
                return JSONResponse(
                    {"detail": "Open the local application to establish a session"}, 403
                )
        request.state.actor = actor
        ctx = principal.set(actor)
        try:
            response = await call_next(request)
        finally:
            principal.reset(ctx)
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        if not path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/")
    def index(request: Request):
        if portal:
            try:
                accounts.authenticate(store, credentials(request))
            except PermissionError:
                return HTMLResponse(
                    (STATIC / "signin.html").read_text(encoding="utf-8")
                )
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        for name in (
            "users",
            "fleet",
            "workloads",
            "execution",
            "approvals",
            "campaigns",
        ):
            html = html.replace(
                f"<!-- {name} -->",
                (STATIC / f"{name}.html").read_text(encoding="utf-8"),
            )
        response = HTMLResponse(html, headers={"Cache-Control": "no-store"})
        if not portal:
            response.set_cookie("lf_session", session, httponly=True, samesite="strict")
        return response

    @app.get("/api/state")
    def state(request: Request):
        actor = request.state.actor
        return {
            **store.command("state", {}, actor=actor),
            "account": accounts.profile(store, actor),
            "portal": portal,
        }

    @app.get("/api/events")
    async def events(request: Request, after: int = 0):
        async def stream():
            cursor = int(request.headers.get("last-event-id") or after)
            while not await request.is_disconnected():
                actor = request.state.actor
                if portal or actor != "owner":
                    try:
                        if accounts.authenticate(store, credentials(request)) != actor:
                            return
                    except PermissionError:
                        return
                events = await asyncio.to_thread(
                    store.command, "events", {"after": cursor}, actor
                )
                for event in events["items"]:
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
        if action in RETIRED_ACTIONS:
            raise HTTPException(410, MESSAGE)
        if action not in public_actions():
            raise HTTPException(404, "Unknown operation")
        try:
            return store.command(
                action,
                model(action).model_validate(p).model_dump(exclude_unset=True),
                actor=request.state.actor,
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
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument(
        "--isolated",
        action="store_true",
        help="Use a new persistent temporary workspace",
    )
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--worker-port", type=int, help="Optional worker-only listener")
    parser.add_argument(
        "--worker-host",
        default="127.0.0.1",
        help="Bind address for the worker-only listener",
    )
    parser.add_argument("--worker-cert", help="TLS certificate chain in PEM format")
    parser.add_argument("--worker-key", help="TLS private key in PEM format")
    parser.add_argument(
        "--verification-origin",
        help="Public HTTPS account portal origin for device approval, or loopback HTTP",
    )
    parser.add_argument(
        "--user-port",
        type=int,
        help="Optional authenticated account portal and MCP listener",
    )
    parser.add_argument("--user-host", default="127.0.0.1")
    parser.add_argument(
        "--user-origin-host", help="DNS hostname allowed for user MCP over TLS"
    )
    parser.add_argument("--user-cert", help="User portal certificate chain")
    parser.add_argument("--user-key", help="User portal TLS private key")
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
    if args.data_dir is None and not args.isolated:
        try:
            args.data_dir = Path.home() / ".lorafactory"
        except RuntimeError:
            parser.error(
                "No home directory available. Supply --data-dir or --isolated."
            )
    if args.verification_origin:
        try:
            args.verification_origin = verification_origin(args.verification_origin)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.user_origin_host and args.user_port and args.user_cert:
        try:
            args.verification_origin = verification_origin(
                f"https://{args.user_origin_host}:{args.user_port}"
            )
        except ValueError as exc:
            parser.error(str(exc))
    if args.user_origin_host and (
        not args.user_cert or any(c in args.user_origin_host for c in "/:* ")
    ):
        parser.error("Specify an exact TLS portal hostname without a port or scheme")
    if args.user_cert and not args.user_origin_host:
        args.user_origin_host = args.user_host
    ports = {args.port}
    for label in ("worker", "user"):
        port, host, cert, key = (
            getattr(args, label + "_" + field)
            for field in ("port", "host", "cert", "key")
        )
        if bool(cert) != bool(key):
            parser.error(f"Supply both --{label}-cert and --{label}-key")
        if port is None:
            if cert or host != "127.0.0.1":
                parser.error(f"Specify --{label}-port to enable this listener")
            continue
        if host not in ("127.0.0.1", "::1", "localhost") and not cert:
            parser.error(
                f"Non-loopback connections require --{label}-cert and --{label}-key"
            )
        if not 0 < port < 65536 or port in ports:
            parser.error(f"Choose a separate valid {label} port")
        ports.add(port)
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

    uvicorn.run(
        create_app(root, worker_listener=args),
        host="127.0.0.1",
        port=args.port,
    )


if __name__ == "__main__":
    main()
