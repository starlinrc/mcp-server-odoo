"""Per-user OAuth sign-in for streamable-http deployments.

Shared MCP clients (for example a Claude Team/Enterprise custom connector)
store request headers once for the whole organization, so header-based
multi-user mode ends up running everyone as the last person configured.
The only thing such clients keep per person is an OAuth token.

With ``ODOO_MCP_OAUTH=true`` this server acts as its own OAuth 2.1
authorization server:

1. The client registers itself (Dynamic Client Registration) and sends the
   user to ``/authorize``.
2. The user is redirected to ``/oauth/login`` and enters their Odoo login
   and API key. The server checks them against Odoo.
3. The server issues an access token (plus a refresh token) bound to those
   credentials. Every later MCP call carrying that bearer token runs as that
   Odoo user.

Tokens are stored only as SHA-256 hashes. Odoo API keys are stored
encrypted (Fernet) with a key derived from ``ODOO_MCP_OAUTH_SECRET``. State
lives in a small SQLite file (``ODOO_MCP_OAUTH_DB``) so users don't have to
sign in again after a restart.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import os
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

from cryptography.fernet import Fernet, InvalidToken
from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    RefreshToken,
    TokenError,
    construct_redirect_uri,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from .logging_config import get_logger
from .multiuser import SessionCredentials

logger = get_logger(__name__)

LOGIN_PATH = "/oauth/login"
AUTH_CODE_TTL = 300  # seconds
LOGIN_REQUEST_TTL = 600  # seconds the login form stays valid
MAX_LOGIN_ATTEMPTS = 5


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _fernet_from_secret(secret: str) -> Fernet:
    key = base64.urlsafe_b64encode(hashlib.sha256(secret.encode()).digest())
    return Fernet(key)


class OdooAccessToken(AccessToken):
    """Access token that also carries the Odoo identity it was issued for."""

    username: str
    api_key: str


class OdooRefreshToken(RefreshToken):
    username: str
    api_key: str
    # Older SDK versions don't define these on RefreshToken.
    resource: Optional[str] = None


class OdooAuthorizationCode(AuthorizationCode):
    username: str
    api_key: str


class OAuthStore:
    """SQLite persistence for clients and tokens (tokens hashed, keys encrypted)."""

    def __init__(self, path: str, secret: str):
        self._fernet = _fernet_from_secret(secret)
        self._lock = threading.Lock()
        if path != ":memory:":
            directory = os.path.dirname(os.path.abspath(path))
            os.makedirs(directory, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        if path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS clients (
                client_id TEXT PRIMARY KEY,
                info TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tokens (
                token_hash TEXT PRIMARY KEY,
                kind TEXT NOT NULL,            -- 'access' | 'refresh'
                client_id TEXT NOT NULL,
                scopes TEXT NOT NULL,
                expires_at INTEGER,
                resource TEXT,
                username TEXT NOT NULL,
                api_key_enc TEXT NOT NULL,
                grant_id TEXT NOT NULL         -- links an access/refresh pair
            );
            CREATE INDEX IF NOT EXISTS tokens_grant ON tokens(grant_id);
            """
        )
        self._db.commit()

    # -- encryption -------------------------------------------------------
    def encrypt(self, value: str) -> str:
        return self._fernet.encrypt(value.encode()).decode()

    def decrypt(self, value: str) -> Optional[str]:
        try:
            return self._fernet.decrypt(value.encode()).decode()
        except InvalidToken:
            return None

    # -- clients ----------------------------------------------------------
    def save_client(self, client: OAuthClientInformationFull) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO clients(client_id, info) VALUES (?, ?)",
                (client.client_id, client.model_dump_json()),
            )
            self._db.commit()

    def get_client(self, client_id: str) -> Optional[OAuthClientInformationFull]:
        with self._lock:
            row = self._db.execute(
                "SELECT info FROM clients WHERE client_id = ?", (client_id,)
            ).fetchone()
        if row is None:
            return None
        return OAuthClientInformationFull.model_validate_json(row[0])

    # -- tokens -----------------------------------------------------------
    def save_token(
        self,
        token: str,
        kind: str,
        client_id: str,
        scopes: list[str],
        expires_at: Optional[int],
        resource: Optional[str],
        creds: SessionCredentials,
        grant_id: str,
    ) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO tokens VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    _hash(token),
                    kind,
                    client_id,
                    json.dumps(scopes),
                    expires_at,
                    resource,
                    creds.username,
                    self.encrypt(creds.api_key),
                    grant_id,
                ),
            )
            self._db.commit()

    def get_token(self, token: str, kind: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._db.execute(
                "SELECT client_id, scopes, expires_at, resource, username, api_key_enc, grant_id "
                "FROM tokens WHERE token_hash = ? AND kind = ?",
                (_hash(token), kind),
            ).fetchone()
        if row is None:
            return None
        client_id, scopes, expires_at, resource, username, api_key_enc, grant_id = row
        if expires_at is not None and expires_at < time.time():
            self.delete_grant(grant_id)
            return None
        api_key = self.decrypt(api_key_enc)
        if api_key is None:
            # Secret changed since the token was issued: force a new sign-in.
            self.delete_grant(grant_id)
            return None
        return {
            "client_id": client_id,
            "scopes": json.loads(scopes),
            "expires_at": expires_at,
            "resource": resource,
            "username": username,
            "api_key": api_key,
            "grant_id": grant_id,
        }

    def delete_grant(self, grant_id: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM tokens WHERE grant_id = ?", (grant_id,))
            self._db.commit()

    def delete_expired(self) -> None:
        with self._lock:
            self._db.execute(
                "DELETE FROM tokens WHERE expires_at IS NOT NULL AND expires_at < ?",
                (int(time.time()),),
            )
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()


@dataclass
class _PendingLogin:
    client_id: str
    params: AuthorizationParams
    expires_at: float
    attempts: int = 0


CredentialVerifier = Callable[[SessionCredentials], Awaitable[None]]


class OdooOAuthProvider:
    """OAuth authorization server whose 'login' is an Odoo login + API key."""

    def __init__(
        self,
        store: OAuthStore,
        public_url: str,
        verify_credentials: CredentialVerifier,
        access_token_ttl: int = 3600,
        refresh_token_ttl: int = 30 * 24 * 3600,
    ):
        self.store = store
        self.public_url = public_url.rstrip("/")
        self._verify = verify_credentials
        self.access_token_ttl = access_token_ttl
        self.refresh_token_ttl = refresh_token_ttl
        self._pending: Dict[str, _PendingLogin] = {}
        self._codes: Dict[str, OdooAuthorizationCode] = {}

    # -- client registration ----------------------------------------------
    async def get_client(self, client_id: str) -> Optional[OAuthClientInformationFull]:
        return self.store.get_client(client_id)

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        self.store.save_client(client_info)
        logger.info(
            "Registered OAuth client %s (%s)", client_info.client_id, client_info.client_name
        )

    # -- authorization ----------------------------------------------------
    async def authorize(
        self, client: OAuthClientInformationFull, params: AuthorizationParams
    ) -> str:
        self._purge()
        request_id = secrets.token_urlsafe(32)
        self._pending[request_id] = _PendingLogin(
            client_id=client.client_id or "",
            params=params,
            expires_at=time.time() + LOGIN_REQUEST_TTL,
        )
        return f"{self.public_url}{LOGIN_PATH}?req={request_id}"

    def get_pending(self, request_id: str) -> Optional[_PendingLogin]:
        self._purge()
        return self._pending.get(request_id)

    async def complete_login(
        self, request_id: str, username: str, api_key: str
    ) -> Tuple[Optional[str], Optional[str]]:
        """Check credentials for a pending login.

        Returns ``(redirect_url, None)`` on success or ``(None, error)``.
        """
        pending = self.get_pending(request_id)
        if pending is None:
            return None, "La solicitud de inicio de sesión expiró. Vuelve a conectar desde Claude."
        username = (username or "").strip()
        api_key = (api_key or "").strip()
        if not username or not api_key:
            return None, "Escribe tu usuario y tu clave API."

        pending.attempts += 1
        if pending.attempts > MAX_LOGIN_ATTEMPTS:
            self._pending.pop(request_id, None)
            return None, "Demasiados intentos. Vuelve a conectar desde Claude."

        creds = SessionCredentials(username=username, api_key=api_key)
        try:
            await self._verify(creds)
        except Exception as e:
            logger.warning("OAuth login rejected for '%s': %s", username, e)
            return None, "Usuario o clave API incorrectos."

        self._pending.pop(request_id, None)
        params = pending.params
        code = secrets.token_urlsafe(40)
        self._codes[code] = OdooAuthorizationCode(
            code=code,
            scopes=params.scopes or [],
            expires_at=time.time() + AUTH_CODE_TTL,
            client_id=pending.client_id,
            code_challenge=params.code_challenge,
            redirect_uri=params.redirect_uri,
            redirect_uri_provided_explicitly=params.redirect_uri_provided_explicitly,
            resource=params.resource,
            username=creds.username,
            api_key=creds.api_key,
        )
        logger.info("OAuth login succeeded for '%s'", creds.username)
        return construct_redirect_uri(str(params.redirect_uri), code=code, state=params.state), None

    async def load_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: str
    ) -> Optional[OdooAuthorizationCode]:
        code = self._codes.get(authorization_code)
        if code is None or code.client_id != client.client_id:
            return None
        if code.expires_at < time.time():
            self._codes.pop(authorization_code, None)
            return None
        return code

    async def exchange_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: OdooAuthorizationCode
    ) -> OAuthToken:
        if self._codes.pop(authorization_code.code, None) is None:
            raise TokenError("invalid_grant", "Authorization code already used")
        creds = SessionCredentials(
            username=authorization_code.username, api_key=authorization_code.api_key
        )
        return self._issue(
            client.client_id or "", authorization_code.scopes, authorization_code.resource, creds
        )

    # -- refresh ----------------------------------------------------------
    async def load_refresh_token(
        self, client: OAuthClientInformationFull, refresh_token: str
    ) -> Optional[OdooRefreshToken]:
        row = self.store.get_token(refresh_token, "refresh")
        if row is None or row["client_id"] != client.client_id:
            return None
        return OdooRefreshToken(
            token=refresh_token,
            client_id=row["client_id"],
            scopes=row["scopes"],
            expires_at=row["expires_at"],
            resource=row["resource"],
            username=row["username"],
            api_key=row["api_key"],
        )

    async def exchange_refresh_token(
        self,
        client: OAuthClientInformationFull,
        refresh_token: OdooRefreshToken,
        scopes: list[str],
    ) -> OAuthToken:
        row = self.store.get_token(refresh_token.token, "refresh")
        if row is None:
            raise TokenError("invalid_grant", "Refresh token is invalid or expired")
        # Rotate: the old access/refresh pair stops working.
        self.store.delete_grant(row["grant_id"])
        creds = SessionCredentials(username=refresh_token.username, api_key=refresh_token.api_key)
        return self._issue(
            client.client_id or "",
            scopes or refresh_token.scopes,
            refresh_token.resource,
            creds,
        )

    # -- access tokens ----------------------------------------------------
    async def load_access_token(self, token: str) -> Optional[OdooAccessToken]:
        row = self.store.get_token(token, "access")
        if row is None:
            return None
        return OdooAccessToken(
            token=token,
            client_id=row["client_id"],
            scopes=row["scopes"],
            expires_at=row["expires_at"],
            resource=row["resource"],
            username=row["username"],
            api_key=row["api_key"],
        )

    async def revoke_token(self, token: Any) -> None:
        for kind in ("access", "refresh"):
            row = self.store.get_token(token.token, kind)
            if row is not None:
                self.store.delete_grant(row["grant_id"])

    async def credentials_for_token(self, token: str) -> Optional[SessionCredentials]:
        access = await self.load_access_token(token)
        if access is None:
            return None
        return SessionCredentials(username=access.username, api_key=access.api_key)

    # -- helpers ----------------------------------------------------------
    def _issue(
        self,
        client_id: str,
        scopes: list[str],
        resource: Optional[str],
        creds: SessionCredentials,
    ) -> OAuthToken:
        now = int(time.time())
        grant_id = secrets.token_hex(16)
        access = secrets.token_urlsafe(40)
        refresh = secrets.token_urlsafe(40)
        self.store.save_token(
            access,
            "access",
            client_id,
            scopes,
            now + self.access_token_ttl,
            resource,
            creds,
            grant_id,
        )
        self.store.save_token(
            refresh,
            "refresh",
            client_id,
            scopes,
            now + self.refresh_token_ttl,
            resource,
            creds,
            grant_id,
        )
        return OAuthToken(
            access_token=access,
            token_type="Bearer",
            expires_in=self.access_token_ttl,
            refresh_token=refresh,
            scope=" ".join(scopes) if scopes else None,
        )

    def _purge(self) -> None:
        now = time.time()
        for key in [k for k, v in self._pending.items() if v.expires_at < now]:
            self._pending.pop(key, None)
        for key in [k for k, v in self._codes.items() if v.expires_at < now]:
            self._codes.pop(key, None)


def bearer_token_from_ctx(ctx: Any) -> Optional[str]:
    """Return the bearer token of the HTTP request behind a tool call, if any."""
    if ctx is None:
        return None
    request_context = getattr(ctx, "request_context", None)
    request = getattr(request_context, "request", None) if request_context else None
    headers = getattr(request, "headers", None)
    if headers is None:
        return None
    value = headers.get("authorization")
    if not isinstance(value, str):
        return None
    scheme, _, token = value.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


def render_login_page(request_id: str, error: Optional[str] = None, username: str = "") -> str:
    """Minimal Spanish login form shown during the OAuth flow."""
    error_html = f'<p class="error">{html.escape(error)}</p>' if error else ""
    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Conectar con Odoo</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #f4f5f7; margin: 0;
         display: flex; min-height: 100vh; align-items: center; justify-content: center; }}
  form {{ background: #fff; padding: 32px; border-radius: 12px; width: 100%; max-width: 360px;
          box-shadow: 0 2px 12px rgba(0,0,0,.08); }}
  h1 {{ font-size: 20px; margin: 0 0 8px; }}
  p {{ color: #555; font-size: 14px; margin: 0 0 20px; }}
  label {{ display: block; font-size: 14px; margin: 14px 0 6px; }}
  input {{ width: 100%; box-sizing: border-box; padding: 10px; border: 1px solid #ccc;
           border-radius: 8px; font-size: 15px; }}
  button {{ margin-top: 22px; width: 100%; padding: 11px; border: 0; border-radius: 8px;
            background: #714b67; color: #fff; font-size: 15px; cursor: pointer; }}
  .error {{ color: #b00020; background: #fdecee; padding: 10px; border-radius: 8px; }}
  small {{ display: block; color: #777; margin-top: 6px; font-size: 12px; }}
</style>
</head>
<body>
<form method="post" action="{LOGIN_PATH}" autocomplete="off">
  <h1>Conectar con Odoo</h1>
  <p>Inicia sesión con tu usuario de Odoo. Todo lo que hagas desde Claude quedará a tu nombre.</p>
  {error_html}
  <input type="hidden" name="req" value="{html.escape(request_id)}">
  <label for="username">Usuario (correo de Odoo)</label>
  <input id="username" name="username" type="text" required value="{html.escape(username)}">
  <label for="api_key">Clave API</label>
  <input id="api_key" name="api_key" type="password" required>
  <small>Odoo → Mis preferencias → Seguridad de la cuenta → Nueva clave API</small>
  <button type="submit">Conectar</button>
</form>
</body>
</html>"""
