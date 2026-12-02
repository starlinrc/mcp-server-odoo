"""Tests for per-user OAuth sign-in (mcp_server_odoo/oauth.py + server wiring)."""

import base64
import hashlib
import re
import secrets
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs, urlparse

import pytest
from starlette.testclient import TestClient

from mcp_server_odoo.config import OdooConfig
from mcp_server_odoo.multiuser import MissingSessionCredentialsError, SessionCredentials
from mcp_server_odoo.oauth import (
    OAuthStore,
    OdooOAuthProvider,
    bearer_token_from_ctx,
    render_login_page,
)
from mcp_server_odoo.server import OdooMCPServer

PUBLIC_URL = "https://mcp.example.com"
SECRET = "x" * 40
REDIRECT = "https://claude.ai/api/mcp/auth_callback"


def _pkce():
    verifier = secrets.token_urlsafe(48)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    )
    return verifier, challenge


def _oauth_config(tmp_path, **overrides):
    kwargs = dict(
        url="http://localhost:8069",
        transport="streamable-http",
        yolo_mode="true",
        oauth_enabled=True,
        public_url=PUBLIC_URL,
        oauth_secret=SECRET,
        oauth_db_path=str(tmp_path / "oauth.sqlite"),
    )
    kwargs.update(overrides)
    return OdooConfig(**kwargs)


def _ctx_with_headers(headers):
    ctx = Mock()
    ctx.request_context.request.headers = headers
    return ctx


class TestConfig:
    def test_oauth_implies_per_session_auth(self, tmp_path):
        config = _oauth_config(tmp_path)
        assert config.per_session_auth is True

    def test_requires_public_url(self, tmp_path):
        with pytest.raises(ValueError, match="ODOO_MCP_PUBLIC_URL"):
            _oauth_config(tmp_path, public_url=None)

    def test_requires_long_secret(self, tmp_path):
        with pytest.raises(ValueError, match="ODOO_MCP_OAUTH_SECRET"):
            _oauth_config(tmp_path, oauth_secret="short")

    def test_requires_http_transport(self, tmp_path):
        with pytest.raises(ValueError, match="streamable-http"):
            _oauth_config(tmp_path, transport="stdio")

    def test_load_config_reads_env(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ODOO_URL", "http://localhost:8069")
        monkeypatch.setenv("ODOO_YOLO", "true")
        monkeypatch.setenv("ODOO_MCP_TRANSPORT", "streamable-http")
        monkeypatch.setenv("ODOO_MCP_OAUTH", "true")
        monkeypatch.setenv("ODOO_MCP_PUBLIC_URL", PUBLIC_URL + "/")
        monkeypatch.setenv("ODOO_MCP_OAUTH_SECRET", SECRET)
        monkeypatch.setenv("ODOO_MCP_OAUTH_DB", str(tmp_path / "db.sqlite"))
        from mcp_server_odoo.config import load_config

        config = load_config()
        assert config.oauth_enabled is True
        assert config.public_url == PUBLIC_URL
        assert config.oauth_db_path == str(tmp_path / "db.sqlite")


class TestStore:
    def test_api_key_is_encrypted_and_token_hashed(self, tmp_path):
        path = tmp_path / "s.sqlite"
        store = OAuthStore(str(path), SECRET)
        creds = SessionCredentials(username="ana@x.com", api_key="super-secret-key")
        store.save_token("tok123", "access", "c1", [], None, None, creds, "g1")
        raw = path.read_bytes()
        assert b"super-secret-key" not in raw
        assert b"tok123" not in raw
        assert store.get_token("tok123", "access")["api_key"] == "super-secret-key"

    def test_tokens_survive_reopen(self, tmp_path):
        path = str(tmp_path / "s.sqlite")
        creds = SessionCredentials(username="ana", api_key="k")
        OAuthStore(path, SECRET).save_token("t", "access", "c", [], None, None, creds, "g")
        assert OAuthStore(path, SECRET).get_token("t", "access")["username"] == "ana"

    def test_changed_secret_invalidates_tokens(self, tmp_path):
        path = str(tmp_path / "s.sqlite")
        creds = SessionCredentials(username="ana", api_key="k")
        OAuthStore(path, SECRET).save_token("t", "access", "c", [], None, None, creds, "g")
        assert OAuthStore(path, "y" * 40).get_token("t", "access") is None

    def test_expired_token_is_rejected(self, tmp_path):
        store = OAuthStore(":memory:", SECRET)
        creds = SessionCredentials(username="ana", api_key="k")
        store.save_token("t", "access", "c", [], 1, None, creds, "g")
        assert store.get_token("t", "access") is None


class TestProvider:
    def _provider(self, verify=None):
        store = OAuthStore(":memory:", SECRET)
        return OdooOAuthProvider(store, PUBLIC_URL, verify or AsyncMock())

    @pytest.mark.asyncio
    async def test_bad_credentials_are_rejected(self):
        provider = self._provider(verify=AsyncMock(side_effect=Exception("Access Denied")))
        client = Mock(client_id="c1")
        params = Mock(
            scopes=[],
            code_challenge="x",
            redirect_uri=REDIRECT,
            state="s",
            redirect_uri_provided_explicitly=True,
            resource=None,
        )
        url = await provider.authorize(client, params)
        req = parse_qs(urlparse(url).query)["req"][0]
        redirect, error = await provider.complete_login(req, "ana", "wrong")
        assert redirect is None
        assert "incorrectos" in error

    @pytest.mark.asyncio
    async def test_too_many_attempts_drops_request(self):
        provider = self._provider(verify=AsyncMock(side_effect=Exception("denied")))
        params = Mock(
            scopes=[],
            code_challenge="x",
            redirect_uri=REDIRECT,
            state=None,
            redirect_uri_provided_explicitly=True,
            resource=None,
        )
        url = await provider.authorize(Mock(client_id="c1"), params)
        req = parse_qs(urlparse(url).query)["req"][0]
        for _ in range(5):
            await provider.complete_login(req, "ana", "bad")
        _, error = await provider.complete_login(req, "ana", "bad")
        assert "Demasiados" in error
        assert provider.get_pending(req) is None


class TestBearerFromCtx:
    def test_reads_bearer(self):
        assert bearer_token_from_ctx(_ctx_with_headers({"authorization": "Bearer abc"})) == "abc"

    def test_ignores_other_schemes(self):
        assert bearer_token_from_ctx(_ctx_with_headers({"authorization": "Basic abc"})) is None

    def test_none_ctx(self):
        assert bearer_token_from_ctx(None) is None


class TestLoginPage:
    def test_escapes_values(self):
        page = render_login_page('"><script>', error="<b>x</b>", username="<u>")
        assert "<script>" not in page
        assert "<b>x</b>" not in page
        assert "<u>" not in page


class TestEndToEndFlow:
    """Runs the full flow a client like Claude does, against the real ASGI app."""

    def _server(self, tmp_path, valid=("ana@piev.com.do", "key-ana")):
        server = OdooMCPServer(_oauth_config(tmp_path))

        async def fake_get(creds):
            if (creds.username, creds.api_key) not in {valid, ("luis@piev.com.do", "key-luis")}:
                raise Exception("Access Denied")
            return (Mock(name=f"conn-{creds.username}"), Mock())

        server._session_pool.get = AsyncMock(side_effect=fake_get)
        return server

    def _sign_in(self, client, username, api_key):
        reg = client.post(
            "/register",
            json={
                "redirect_uris": [REDIRECT],
                "client_name": "Claude",
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        assert reg.status_code == 201, reg.text
        client_id = reg.json()["client_id"]
        verifier, challenge = _pkce()

        auth = client.get(
            "/authorize",
            params={
                "response_type": "code",
                "client_id": client_id,
                "redirect_uri": REDIRECT,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "state": "st4te",
                "scope": "odoo",
                "resource": f"{PUBLIC_URL}/mcp",
            },
            follow_redirects=False,
        )
        assert auth.status_code == 302, auth.text
        login_url = urlparse(auth.headers["location"])
        assert login_url.path == "/oauth/login"
        req = parse_qs(login_url.query)["req"][0]

        page = client.get("/oauth/login", params={"req": req})
        assert page.status_code == 200
        assert "Clave API" in page.text

        done = client.post(
            "/oauth/login",
            data={"req": req, "username": username, "api_key": api_key},
            follow_redirects=False,
        )
        assert done.status_code == 302, done.text
        back = urlparse(done.headers["location"])
        assert f"{back.scheme}://{back.netloc}{back.path}" == REDIRECT
        query = parse_qs(back.query)
        assert query["state"] == ["st4te"]

        token = client.post(
            "/token",
            data={
                "grant_type": "authorization_code",
                "code": query["code"][0],
                "redirect_uri": REDIRECT,
                "client_id": client_id,
                "code_verifier": verifier,
            },
        )
        assert token.status_code == 200, token.text
        return client_id, token.json()

    def test_metadata_is_published(self, tmp_path):
        server = self._server(tmp_path)
        with TestClient(server.app.streamable_http_app(), base_url=PUBLIC_URL) as client:
            meta = client.get("/.well-known/oauth-authorization-server").json()
            assert meta["issuer"].rstrip("/") == PUBLIC_URL
            assert meta["registration_endpoint"] == f"{PUBLIC_URL}/register"
            prm = client.get("/.well-known/oauth-protected-resource/mcp")
            assert prm.status_code == 200

    def test_mcp_requires_token(self, tmp_path):
        server = self._server(tmp_path)
        with TestClient(server.app.streamable_http_app(), base_url=PUBLIC_URL) as client:
            res = client.post("/mcp", json={})
            assert res.status_code == 401
            assert "resource_metadata" in res.headers.get("www-authenticate", "")

    def test_wrong_api_key_shows_error(self, tmp_path):
        server = self._server(tmp_path)
        with TestClient(server.app.streamable_http_app(), base_url=PUBLIC_URL) as client:
            reg = client.post(
                "/register",
                json={"redirect_uris": [REDIRECT], "token_endpoint_auth_method": "none"},
            ).json()
            _, challenge = _pkce()
            auth = client.get(
                "/authorize",
                params={
                    "response_type": "code",
                    "client_id": reg["client_id"],
                    "redirect_uri": REDIRECT,
                    "code_challenge": challenge,
                    "code_challenge_method": "S256",
                },
                follow_redirects=False,
            )
            req = parse_qs(urlparse(auth.headers["location"]).query)["req"][0]
            res = client.post(
                "/oauth/login",
                data={"req": req, "username": "ana@piev.com.do", "api_key": "nope"},
                follow_redirects=False,
            )
            assert res.status_code == 401
            assert "incorrectos" in res.text

    @pytest.mark.asyncio
    async def test_two_users_keep_their_own_identity(self, tmp_path):
        server = self._server(tmp_path)
        with TestClient(server.app.streamable_http_app(), base_url=PUBLIC_URL) as client:
            _, ana = self._sign_in(client, "ana@piev.com.do", "key-ana")
            _, luis = self._sign_in(client, "luis@piev.com.do", "key-luis")

            # Both tokens are accepted by /mcp (auth layer passes; 4xx other than 401 is fine)
            for tok in (ana, luis):
                res = client.post(
                    "/mcp",
                    headers={
                        "Authorization": f"Bearer {tok['access_token']}",
                        "Accept": "application/json, text/event-stream",
                    },
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-06-18",
                            "capabilities": {},
                            "clientInfo": {"name": "t", "version": "1"},
                        },
                    },
                )
                assert res.status_code != 401, res.text

        server._session_pool.get.reset_mock()
        for tok, user in (
            (ana, "ana@piev.com.do"),
            (luis, "luis@piev.com.do"),
            (ana, "ana@piev.com.do"),
        ):
            ctx = _ctx_with_headers({"authorization": f"Bearer {tok['access_token']}"})
            await server._resolve_connection(ctx)
            creds = server._session_pool.get.await_args.args[0]
            assert creds.username == user

    def test_refresh_rotates_tokens(self, tmp_path):
        server = self._server(tmp_path)
        with TestClient(server.app.streamable_http_app(), base_url=PUBLIC_URL) as client:
            client_id, tok = self._sign_in(client, "ana@piev.com.do", "key-ana")
            res = client.post(
                "/token",
                data={
                    "grant_type": "refresh_token",
                    "refresh_token": tok["refresh_token"],
                    "client_id": client_id,
                },
            )
            assert res.status_code == 200, res.text
            new = res.json()
            assert new["access_token"] != tok["access_token"]
            # Old refresh token no longer works
            again = client.post(
                "/token",
                data={
                    "grant_type": "refresh_token",
                    "refresh_token": tok["refresh_token"],
                    "client_id": client_id,
                },
            )
            assert again.status_code == 400

    @pytest.mark.asyncio
    async def test_no_fallback_to_shared_credentials(self, tmp_path):
        server = OdooMCPServer(
            _oauth_config(tmp_path, api_key="shared", username="enrique@piev.com.do")
        )
        server.connection = Mock()
        server.access_controller = Mock()
        with pytest.raises(MissingSessionCredentialsError):
            await server._resolve_connection(_ctx_with_headers({}))
        # Self-declared headers are ignored too
        with pytest.raises(MissingSessionCredentialsError):
            await server._resolve_connection(
                _ctx_with_headers({"X-Odoo-User": "enrique@piev.com.do", "X-Odoo-Api-Key": "k"})
            )

    @pytest.mark.asyncio
    async def test_bogus_token_is_rejected(self, tmp_path):
        server = self._server(tmp_path)
        with pytest.raises(MissingSessionCredentialsError):
            await server._resolve_connection(_ctx_with_headers({"authorization": "Bearer nope"}))


def test_login_page_has_no_unescaped_request_id():
    page = render_login_page("abc")
    assert re.search(r'name="req" value="abc"', page)
