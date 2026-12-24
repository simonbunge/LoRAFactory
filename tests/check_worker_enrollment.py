"""Verify TLS user and worker listeners with a separate enrolled process."""

import datetime
import ipaddress
import os
import queue
import re
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from lorafactory.device_auth import load_token
from lorafactory.runner import stop_child


def temporary_certificate(root):
    """Issue a loopback-only certificate for this disposable workspace."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(
            x509.SubjectAlternativeName(
                [
                    x509.DNSName("localhost"),
                    x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
                ]
            ),
            critical=False,
        )
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = root / "server.pem", root / "server-key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return cert_path, key_path


def main():
    # Reserve all three at once so the OS cannot return the same port twice.
    listeners = [socket.socket() for _ in range(3)]
    try:
        for listener in listeners:
            listener.bind(("127.0.0.1", 0))
        owner_port, user_port, worker_port = [s.getsockname()[1] for s in listeners]
    finally:
        for listener in listeners:
            listener.close()
    owner_url = f"http://127.0.0.1:{owner_port}"
    user_url = f"https://127.0.0.1:{user_port}"
    worker_url = f"https://127.0.0.1:{worker_port}"
    with tempfile.TemporaryDirectory(prefix="lorafactory-worker-enrollment-") as tmp:
        root = Path(tmp)
        cert_path, key_path = temporary_certificate(root)
        trusted = ssl.create_default_context(cafile=str(cert_path))
        executable = os.path.abspath(sys.executable)
        center = subprocess.Popen(
            [
                executable,
                "-m",
                "lorafactory.main",
                "--port",
                str(owner_port),
                "--user-port",
                str(user_port),
                "--verification-origin",
                user_url,
                "--user-cert",
                str(cert_path),
                "--user-key",
                str(key_path),
                "--worker-port",
                str(worker_port),
                "--worker-cert",
                str(cert_path),
                "--worker-key",
                str(key_path),
                "--data-dir",
                str(root / "center"),
            ],
            cwd=root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        worker = None
        try:
            with (
                httpx.Client(base_url=owner_url, trust_env=False, timeout=15) as owner,
                httpx.Client(
                    base_url=user_url, trust_env=False, verify=trusted, timeout=15
                ) as user,
                httpx.Client(
                    base_url=worker_url, trust_env=False, verify=trusted, timeout=15
                ) as remote,
            ):
                for _ in range(150):
                    if center.poll() is not None:
                        raise RuntimeError("Coordinator exited during startup")
                    try:
                        owner.get("/").raise_for_status()
                        break
                    except httpx.ConnectError:
                        time.sleep(0.1)
                else:
                    raise TimeoutError("Coordinator did not start")
                # HTTPS certificate verification must reject a client without the CA.
                try:
                    httpx.get(user_url, trust_env=False, timeout=15)
                except httpx.ConnectError:
                    pass
                else:
                    raise AssertionError("An untrusted certificate was accepted")
                assert remote.get("/").status_code == 404
                assert remote.get("/api/state").status_code == 404
                assert user.get("/api/state").status_code == 401
                user.cookies.set("lf_session", owner.cookies["lf_session"])
                assert user.get("/api/state").status_code == 401
                assert user.post("/device/authorize", json={}).status_code != 200
                contributor = (
                    owner.post("/api/user_save", json={"name": "Test contributor"})
                    .raise_for_status()
                    .json()
                )
                account_token = (
                    owner.post("/api/account_issue", json={"id": contributor["id"]})
                    .raise_for_status()
                    .json()["token"]
                )
                login = user.post("/account/login", json={"token": account_token})
                login.raise_for_status()
                assert login.json()["role"] == "user"
                assert "secure" in login.headers["set-cookie"].lower()
                assert (
                    user.get("/api/state").json()["account"]["id"] == contributor["id"]
                )
                assert (
                    user.post("/api/user_save", json={"name": "Denied"}).status_code
                    == 403
                )
                assert (
                    remote.post(
                        "/worker/physical-worker/heartbeat",
                        json={},
                        headers={"Authorization": "Bearer " + account_token},
                    ).status_code
                    == 403
                )
                env = dict(os.environ)
                env.pop("LORAFACTORY_WORKER_TOKEN", None)
                worker = subprocess.Popen(
                    [
                        executable,
                        "-m",
                        "lorafactory.workers",
                        "physical-worker",
                        "--url",
                        worker_url,
                        "--data-dir",
                        str(root / "worker"),
                        "--ca-file",
                        str(cert_path),
                        "--enroll",
                        "--once",
                    ],
                    cwd=root,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                lines = queue.Queue()
                threading.Thread(
                    target=lambda: lines.put(worker.stdout.readline()), daemon=True
                ).start()
                try:
                    line = lines.get(timeout=25)
                except queue.Empty as exc:
                    raise TimeoutError("Worker did not present a device code") from exc
                assert f"administrator to open {user_url}/#users" in line
                match = re.search(r"enter ([A-Z2-9]{4}-[A-Z2-9]{4})", line)
                if not match:
                    raise RuntimeError("Worker did not present a valid device code")
                code = match[1]
                review = (
                    owner.post("/api/device_review", json={"code": code})
                    .raise_for_status()
                    .json()
                )
                assert review["identity"] == "physical-worker"
                owner.post(
                    "/api/device_approve",
                    json={"code": code, "user_id": contributor["id"]},
                ).raise_for_status()
                stdout, stderr = worker.communicate(timeout=60)
                if worker.returncode:
                    raise RuntimeError("Worker check-in failed: " + stderr[-6000:])
                token = load_token(root / "worker", "physical-worker", worker_url)
                assert token
                assert (
                    user.get(
                        "/api/state", headers={"Authorization": "Bearer " + token}
                    ).status_code
                    == 401
                )
                inventory = (
                    owner.post("/api/workers", json={}).raise_for_status().json()
                )
                enrolled = next(
                    row
                    for row in inventory["workers"]
                    if row["id"] == "physical-worker"
                )
                assert (
                    enrolled["status"] == "online"
                    and enrolled["user_id"] == contributor["id"]
                )
                owner.post(
                    "/api/device_revoke", json={"identity": "physical-worker"}
                ).raise_for_status()
                response = remote.post(
                    "/worker/physical-worker/heartbeat",
                    json={},
                    headers={"Authorization": "Bearer " + token},
                )
                assert response.status_code == 403
                owner.post(
                    "/api/account_revoke", json={"id": contributor["id"]}
                ).raise_for_status()
                assert user.get("/api/state").status_code == 401
            print(
                "TLS user and worker listeners, separate enrollment, credentials, and revocation passed."
            )
        finally:
            if worker and worker.poll() is None:
                stop_child(worker)
            stop_child(center)


if __name__ == "__main__":
    main()
