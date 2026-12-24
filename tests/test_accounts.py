"""Per-user access credentials are revocable and roles come from the server."""

import json

import pytest

from lorafactory import accounts, users
from lorafactory.store import Store


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path)
    users.initialize(store)
    return store


def create(store, name, role=None):
    return users.handle(
        store, "user_save", {"name": name, **({"role": role} if role else {})}
    )


def test_issue_rotate_and_revoke_are_immediate(store):
    alice = create(store, "Alice")
    assert alice["role"] == "user"
    first = accounts.handle(store, "account_issue", {"id": alice["id"]})
    assert first["role"] == "user" and first["token"].startswith("lfu_")
    assert accounts.authenticate(store, first["token"]) == "user:" + alice["id"]
    assert accounts.profile(store, "user:" + alice["id"]) == {
        "id": alice["id"],
        "name": "Alice",
        "role": "user",
        "picture": None,
    }
    with store.db() as db:
        row = db.execute("SELECT * FROM user_access_credentials").fetchone()
        assert first["token"] not in json.dumps(dict(row))
    listing = accounts.handle(store, "account_list", {})
    assert first["token"] not in json.dumps(listing)
    second = accounts.handle(store, "account_issue", {"id": alice["id"]})
    assert second["token"] != first["token"]
    with pytest.raises(PermissionError):
        accounts.authenticate(store, first["token"])
    assert accounts.authenticate(store, second["token"]) == "user:" + alice["id"]
    accounts.handle(store, "account_revoke", {"id": alice["id"]})
    with pytest.raises(PermissionError):
        accounts.authenticate(store, second["token"])
    with pytest.raises(ValueError, match="no active"):
        accounts.handle(store, "account_revoke", {"id": alice["id"]})


def test_roles_and_disable_are_checked_for_every_authentication(store):
    admin = create(store, "Admin", "admin")
    token = accounts.handle(store, "account_issue", {"id": admin["id"]})["token"]
    assert accounts.authenticate(store, token) == "admin:" + admin["id"]
    users.handle(
        store, "user_save", {"id": admin["id"], "name": "Admin", "role": "user"}
    )
    assert accounts.authenticate(store, token) == "user:" + admin["id"]
    with pytest.raises(PermissionError, match="changed"):
        accounts.profile(store, "admin:" + admin["id"])
    users.handle(store, "user_local_set", {"id": admin["id"]})
    users.handle(store, "user_disable", {"id": admin["id"]})
    assert users.local_user(store) is None
    with pytest.raises(PermissionError):
        accounts.authenticate(store, token)
    with pytest.raises(ValueError, match="Enable"):
        accounts.handle(store, "account_issue", {"id": admin["id"]})
    users.handle(store, "user_enable", {"id": admin["id"]})
    with pytest.raises(PermissionError):
        accounts.authenticate(store, token)
    assert (
        accounts.authenticate(
            store, accounts.handle(store, "account_issue", {"id": admin["id"]})["token"]
        )
        == "user:" + admin["id"]
    )


def test_invalid_roles_tokens_and_actor_profiles_are_rejected(store):
    for role in ("owner", "administrator", "", None):
        with pytest.raises(ValueError, match="role"):
            users.handle(store, "user_save", {"name": "invalid", "role": role})
    for token in (None, "", "lfu_fake", "lfu_" + "x" * 500):
        with pytest.raises(PermissionError):
            accounts.authenticate(store, token)
    assert accounts.profile(store, "owner")["role"] == "admin"
    assert accounts.profile(store, "mcp")["role"] == "admin"
    with pytest.raises(PermissionError):
        accounts.profile(store, "admin:missing")


def test_account_commands_reject_plaintext_token_persistence_and_self_promotion(store):
    alice = create(store, "Alice")
    with pytest.raises(ValueError, match="idempotency"):
        store.command("account_issue", {"id": alice["id"]}, key="retry")
    with pytest.raises(PermissionError):
        store.command(
            "user_save",
            {"id": alice["id"], "name": "Alice", "role": "admin"},
            actor="user:" + alice["id"],
            scopes=["*"],
        )
    with pytest.raises(PermissionError):
        store.command(
            "account_issue",
            {"id": alice["id"]},
            actor="user:" + alice["id"],
            scopes=["*"],
        )
    assert store.get(alice["id"], "user")["role"] == "user"
    issued = store.command("account_issue", {"id": alice["id"]})
    with store.db() as db:
        assert not db.execute(
            "SELECT 1 FROM requests WHERE response LIKE ?",
            ("%" + issued["token"] + "%",),
        ).fetchone()


def test_existing_profiles_default_to_user_role(store):
    old = store.put("user", {"name": "Legacy", "enabled": True, "picture": None})
    assert users.handle(store, "user_list", {})["users"][0]["role"] == "user"
    token = accounts.handle(store, "account_issue", {"id": old["id"]})["token"]
    assert accounts.authenticate(store, token) == "user:" + old["id"]
    updated = users.handle(
        store, "user_save", {"id": old["id"], "name": "Legacy renamed"}
    )
    assert updated["role"] == "user"
