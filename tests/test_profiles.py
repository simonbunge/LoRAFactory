import pytest

from lorafactory import profiles
from lorafactory.store import Store


def test_profile_roles_and_quota(tmp_path, monkeypatch):
    store = Store(tmp_path)

    def simulated(profile, body=None):
        if not body:
            return {"data": [{"id": "judge"}]}
        return {
            "model": "judge",
            "choices": [{"message": {"content": '{"passed":true}'}}],
        }

    monkeypatch.setattr(profiles, "request", simulated)
    p = dict(
        name="example",
        role="judge",
        model="judge",
        limit=1,
        timeout=1,
        endpoint="https://example.test/v1",
        allow=True,
    )
    ident = store.call("profile_save", p)["id"]
    with pytest.raises(ValueError):
        profiles.invoke(store, ident, "reviewer", {})
    assert profiles.invoke(store, ident, "judge", {})["response"]["passed"]
    with pytest.raises(ValueError, match="limit reached"):
        profiles.invoke(store, ident, "judge", {})
    with pytest.raises(ValueError, match="credential|LF_CREDENTIAL"):
        store.call("profile_save", dict(p, token_env="OTHER"))
