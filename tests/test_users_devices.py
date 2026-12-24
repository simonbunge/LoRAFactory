"""User attribution and worker enrollment remain explicit and replay-safe."""

import base64
import os
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lorafactory import device_auth, users
from lorafactory.store import Store


@pytest.fixture
def workspace(tmp_path):
    store = Store(tmp_path / "center")
    users.initialize(store)
    app = FastAPI()
    device_auth.attach(app, store)
    with TestClient(app, base_url="http://localhost:8790") as client:
        yield store, client


def user(store, name="Alice"):
    return users.handle(store, "user_save", {"name": name})


def request_device(client, identity="remote-1"):
    response = client.post(
        "/device/authorize", json={"identity": identity, "name": "Test worker"}
    )
    assert response.is_success, response.text
    return response.json()


def test_verification_uri_can_point_to_owner_screen(workspace):
    _, client = workspace
    client.app.state.verification_uri = "https://center.example/#users"
    assert request_device(client)["verification_uri"] == "https://center.example/#users"


@pytest.mark.parametrize(
    "origin",
    [
        "http://example.com",
        "https://user:password@example.com",
        "https://example.com/path",
        "https://example.com/?q=1",
        "https://example.com/#users",
        "https://example.com/#",
        "https://example.com/?",
        "https://example.com:99999",
    ],
)
def test_verification_origin_rejects_unsafe_addresses(origin):
    from lorafactory.main import verification_origin

    with pytest.raises(ValueError):
        verification_origin(origin)


@pytest.mark.parametrize(
    "origin",
    ["https://example.com:8791", "http://127.0.0.1:8791/", "http://[::1]:8791"],
)
def test_verification_origin_accepts_portal(origin):
    from lorafactory.main import verification_origin

    assert verification_origin(origin) == origin.rstrip("/")


def test_profiles_require_safe_image_and_keep_id_on_edit(workspace):
    store, _ = workspace
    image = (
        "data:image/png;base64,"
        + base64.b64encode(b"\x89PNG\r\n\x1a\nfixture").decode()
    )
    created = users.handle(store, "user_save", {"name": "Alice", "picture": image})
    assert created["picture"] == image
    updated = users.handle(store, "user_save", {"id": created["id"], "name": "Alice B"})
    assert updated["id"] == created["id"] and updated["picture"] == image
    users.handle(
        store, "user_save", {"id": created["id"], "name": "Alice", "picture": None}
    )
    assert store.get(created["id"])["picture"] is None
    for bad in (
        "data:image/svg+xml;base64,PHN2Zz4=",
        "data:image/png;base64,ZmFrZQ==",
        "data:image/png;base64,###",
        "x" * (device_auth.LIFETIME * 400),
    ):
        with pytest.raises(ValueError):
            users.handle(store, "user_save", {"name": "Bad", "picture": bad})
    users.handle(store, "user_local_set", {"id": created["id"]})
    assert users.owner_id(store, "local") == created["id"]
    users.handle(store, "user_disable", {"id": created["id"]})
    assert users.owner_id(store, "local") is None
    assert not store.get(created["id"])["enabled"]
    users.handle(store, "user_enable", {"id": created["id"]})
    assert store.get(created["id"])["enabled"]


def test_approval_is_code_bound_and_token_is_single_use(workspace):
    store, client = workspace
    contributor = user(store)
    pending = request_device(client)
    assert pending["verification_uri"].endswith("/#users")
    code, device = pending["user_code"], pending["device_code"]
    assert (
        device_auth.handle(store, "device_review", {"code": code})["identity"]
        == "remote-1"
    )
    assert (
        client.post("/device/token", json={"device_code": device}).json()["error"]
        == "authorization_pending"
    )
    with pytest.raises(ValueError):
        device_auth.handle(store, "device_approve", {"code": code, "user_id": "wrong"})
    device_auth.handle(
        store, "device_approve", {"code": code, "user_id": contributor["id"]}
    )
    with store.db(True) as db:
        db.execute("UPDATE worker_device_codes SET last_poll=NULL")
    accepted = client.post("/device/token", json={"device_code": device}).json()
    assert (
        accepted["identity"] == "remote-1" and accepted["user_id"] == contributor["id"]
    )
    assert device_auth.authorized(store, "remote-1", accepted["access_token"])
    assert not device_auth.authorized(store, "other", accepted["access_token"])
    assert users.owner_id(store, "remote-1") == contributor["id"]
    assert (
        client.post("/device/token", json={"device_code": device}).json()["error"]
        == "expired_token"
    )
    with pytest.raises(ValueError):
        device_auth.handle(
            store, "device_approve", {"code": code, "user_id": contributor["id"]}
        )
    with store.db() as db:
        credential = db.execute("SELECT token_hash FROM worker_credentials").fetchone()[
            0
        ]
        assert accepted["access_token"] not in credential
    assert (
        client.post(
            "/device/authorize", json={"identity": "remote-1", "name": "duplicate"}
        ).status_code
        == 409
    )
    users.handle(store, "user_disable", {"id": contributor["id"]})
    assert not device_auth.authorized(store, "remote-1", accepted["access_token"])
    users.handle(store, "user_enable", {"id": contributor["id"]})
    assert not device_auth.authorized(store, "remote-1", accepted["access_token"])
    assert users.owner_id(store, "remote-1") is None
    assert request_device(client)["user_code"] != code


def test_expiry_denial_rate_and_disabled_user(workspace):
    store, client = workspace
    contributor = user(store)
    first = request_device(client)
    device_auth.handle(store, "device_deny", {"code": first["user_code"]})
    assert (
        client.post("/device/token", json={"device_code": first["device_code"]}).json()[
            "error"
        ]
        == "access_denied"
    )
    second = request_device(client, "remote-2")
    users.handle(store, "user_disable", {"id": contributor["id"]})
    with pytest.raises(ValueError, match="enabled"):
        device_auth.handle(
            store,
            "device_approve",
            {"code": second["user_code"], "user_id": contributor["id"]},
        )
    with store.db(True) as db:
        db.execute("UPDATE worker_device_codes SET expires=0")
    with pytest.raises(ValueError, match="expired"):
        device_auth.handle(store, "device_review", {"code": second["user_code"]})
    assert (
        client.post(
            "/device/token", json={"device_code": second["device_code"]}
        ).json()["error"]
        == "expired_token"
    )
    for i in range(8):
        request_device(client, f"r-{i}")
    assert (
        client.post(
            "/device/authorize", json={"identity": "extra", "name": "Test"}
        ).status_code
        == 429
    )
    assert (
        client.post(
            "/device/authorize", json={"identity": "local", "name": "Test"}
        ).status_code
        == 400
    )


def test_disable_denies_already_approved_unredeemed_worker(workspace):
    store, client = workspace
    contributor = user(store)
    pending = request_device(client)
    device_auth.handle(
        store,
        "device_approve",
        {"code": pending["user_code"], "user_id": contributor["id"]},
    )
    users.handle(store, "user_disable", {"id": contributor["id"]})
    users.handle(store, "user_enable", {"id": contributor["id"]})
    assert (
        client.post(
            "/device/token", json={"device_code": pending["device_code"]}
        ).json()["error"]
        == "access_denied"
    )


def test_local_credential_binding_and_private_file(workspace, tmp_path, monkeypatch):
    store, inner = workspace
    contributor = user(store)
    monkeypatch.setattr(device_auth.time, "sleep", lambda _: None)

    class Client:
        base_url = "http://localhost:8790/"

        def post(self, path, json, headers):
            assert headers["Connection"] == "close"
            response = inner.post(path, json=json, headers=headers)
            if path == "/device/authorize":
                device_auth.handle(
                    store,
                    "device_approve",
                    {
                        "code": response.json()["user_code"],
                        "user_id": contributor["id"],
                    },
                )
            return response

    client = Client()
    data_dir = tmp_path / "worker"
    token = device_auth.enroll(client, "worker", data_dir)
    assert device_auth.authorized(store, "worker", token)
    assert device_auth.load_token(data_dir, "worker", "http://localhost:8790") == token
    with pytest.raises(ValueError, match="different"):
        device_auth.load_token(data_dir, "worker", "https://other.example")
    with pytest.raises(ValueError, match="already exists"):
        device_auth.enroll(client, "worker", data_dir)
    if os.name != "nt":
        assert Path(data_dir / "worker-credential.json").stat().st_mode & 0o077 == 0


def test_contributions_are_job_scoped_and_counted_once(workspace):
    store, _ = workspace
    alice = user(store)
    bob = user(store, "Bob")
    training = store.enqueue("factory_train", {"plan": {"method": "direct_sft"}})
    trial = store.enqueue("benchmark_trial", {})
    # A projection created before retirement must not gain training credit.
    projected = store.enqueue("factory_train", {"plan": {"method": "direct_sft"}})
    with store.db(True) as db:
        db.execute(
            "UPDATE jobs SET payload=json_set(payload,'$.plan.method','cross_lora') WHERE id=?",
            (projected["id"],),
        )
    with pytest.raises(ValueError, match="completed"):
        users.credit(store, alice["id"], "training", training["id"])
    with store.db(True) as db:
        db.execute("UPDATE jobs SET status='succeeded'")
    users.credit(store, alice["id"], "training", training["id"])
    users.credit(store, alice["id"], "training", training["id"])
    users.credit(store, bob["id"], "benchmark", trial["id"], "remote")
    assert users.credit(store, bob["id"], "training", projected["id"]) is False
    with pytest.raises(ValueError, match="kind"):
        users.credit(store, bob["id"], "training", trial["id"])
    counts = {
        u["id"]: u["contributions"]
        for u in users.handle(store, "user_list", {})["users"]
    }
    assert counts[alice["id"]] == {"training": 1, "benchmarking": 0}
    assert counts[bob["id"]] == {"training": 0, "benchmarking": 1}


def test_remote_credit_validates_worker_operation_and_deduplicates(workspace):
    store, _ = workspace
    alice = user(store)
    job = store.enqueue(
        "remote_execute",
        {
            "worker_id": "gpu",
            "operation": "factory_launch",
            "params": {"method": "direct_sft"},
        },
    )
    with store.db(True) as db:
        with pytest.raises(ValueError, match="successful"):
            users.remote_credit_db(
                db, alice["id"], "training", job["id"], "child", "gpu"
            )
        db.execute("UPDATE jobs SET status='succeeded' WHERE id=?", (job["id"],))
        with pytest.raises(ValueError, match="worker"):
            users.remote_credit_db(
                db, alice["id"], "training", job["id"], "child", "other"
            )
        with pytest.raises(ValueError, match="benchmark"):
            users.remote_credit_db(
                db, alice["id"], "benchmark", job["id"], "child", "gpu"
            )
        users.remote_credit_db(db, alice["id"], "training", job["id"], "child", "gpu")
        users.remote_credit_db(db, alice["id"], "training", job["id"], "child", "gpu")
        payload = '{"operation":"factory_launch","params":{"method":"cross_lora"}}'
        db.execute("UPDATE jobs SET payload=? WHERE id=?", (payload, job["id"]))
        assert (
            users.remote_credit_db(
                db, alice["id"], "training", job["id"], "projected", "gpu"
            )
            is False
        )
    assert users.handle(store, "user_list", {})["users"][0]["contributions"] == {
        "training": 1,
        "benchmarking": 0,
    }


def test_job_attribution_is_pinned_when_local_contributor_changes(workspace):
    from lorafactory.runner import claim, finish

    store, _ = workspace
    alice = user(store)
    bob = user(store, "Bob")
    users.handle(store, "user_local_set", {"id": alice["id"]})
    training = store.enqueue("factory_train", {"plan": {"method": "direct_sft"}})
    users.handle(store, "user_local_set", {"id": bob["id"]})
    job = claim(store)
    assert job["id"] == training["id"]
    assert finish(store, job, "succeeded", result={})
    assert not finish(store, job, "succeeded", result={})
    rows = {
        u["id"]: u["contributions"]
        for u in users.handle(store, "user_list", {})["users"]
    }
    assert rows[alice["id"]]["training"] == 1
    assert rows[bob["id"]]["training"] == 0
