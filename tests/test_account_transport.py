"""Exercise owner and member sessions through the actual HTTP middleware."""

from fastapi.testclient import TestClient

from lorafactory.main import create_app


def test_member_cannot_obtain_owner_session_or_promote_themself(tmp_path):
    owner_app = create_app(tmp_path, schedule=False)
    portal_app = create_app(tmp_path, schedule=False, portal=True)
    with TestClient(owner_app, base_url="http://localhost:8790") as owner:
        owner.get("/").raise_for_status()
        alice = owner.post("/api/user_save", json={"name": "Alice"}).json()
        token = owner.post("/api/account_issue", json={"id": alice["id"]}).json()[
            "token"
        ]
        with TestClient(portal_app, base_url="http://localhost:8800") as member:
            home = member.get("/")
            assert "lf_session" not in home.cookies
            assert member.get("/api/state").status_code == 401
            assert (
                member.post("/account/login", json={"token": "invalid"}).status_code
                == 401
            )
            login = member.post("/account/login", json={"token": token})
            assert login.status_code == 200 and login.json()["role"] == "user"
            assert login.headers["cache-control"] == "no-store"
            assert member.get("/api/state").json()["account"]["id"] == alice["id"]
            assert (
                member.post(
                    "/api/user_save",
                    json={"id": alice["id"], "name": "Alice", "role": "admin"},
                ).status_code
                == 403
            )
            assert (
                member.post("/api/account_issue", json={"id": alice["id"]}).status_code
                == 403
            )
            assert owner.post("/api/user_disable", json={"id": alice["id"]}).is_success
            assert member.get("/api/state").status_code == 401
            assert owner.post("/api/user_enable", json={"id": alice["id"]}).is_success
            assert member.get("/api/state").status_code == 401


def test_admin_bearer_and_cookie_lose_access_on_rotation_and_role_change(tmp_path):
    owner_app = create_app(tmp_path, schedule=False)
    portal_app = create_app(tmp_path, schedule=False, portal=True)
    with TestClient(owner_app, base_url="http://localhost:8790") as owner:
        owner.get("/").raise_for_status()
        admin = owner.post(
            "/api/user_save", json={"name": "Admin", "role": "admin"}
        ).json()
        old = owner.post("/api/account_issue", json={"id": admin["id"]}).json()["token"]
        with TestClient(portal_app, base_url="http://localhost:8800") as portal:
            assert (
                portal.post("/account/login", json={"token": old}).json()["role"]
                == "admin"
            )
            assert portal.post("/api/user_save", json={"name": "Regular"}).is_success
            owner.post(
                "/api/user_save",
                json={"id": admin["id"], "name": "Admin", "role": "user"},
            ).raise_for_status()
            assert (
                portal.post("/api/user_save", json={"name": "Denied"}).status_code
                == 403
            )
            assert (
                portal.get(
                    "/api/state", headers={"Authorization": "Bearer " + old}
                ).json()["account"]["role"]
                == "user"
            )
            rotated = owner.post("/api/account_issue", json={"id": admin["id"]}).json()[
                "token"
            ]
            assert portal.get("/api/state").status_code == 401
            assert portal.get(
                "/api/state", headers={"Authorization": "Bearer " + rotated}
            ).is_success
