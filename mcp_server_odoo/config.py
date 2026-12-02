"""Configuration management for Odoo MCP Server.

This module handles loading and validation of environment variables
for connecting to Odoo via XML-RPC.
"""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Literal, Optional

from dotenv import load_dotenv

logger = logging.getLogger(__name__)


@dataclass
class OdooConfig:
    """Configuration for Odoo connection and MCP server settings."""

    # Required fields
    url: str

    # Authentication (one method required)
    api_key: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None

    # Optional fields with defaults
    database: Optional[str] = None
    log_level: str = "INFO"
    default_limit: int = 10
    max_limit: int = 100
    max_smart_fields: int = 15
    locale: Optional[str] = None

    # MCP transport configuration
    transport: Literal["stdio", "streamable-http"] = "stdio"
    host: str = "localhost"
    port: int = 8000

    # Idle seconds before a streamable-http session is evicted (None = never).
    # Without it, abandoned sessions pin their transport state (streams,
    # task, server instance) in the session manager until process restart.
    session_idle_timeout: Optional[float] = None

    # YOLO mode configuration
    yolo_mode: str = "off"  # "off", "read", or "true"

    # Opt-in for call_model_method (effective only with yolo_mode == "true").
    enable_method_calls: bool = False

    # Allowed hosts for DNS rebinding protection (HTTP transport)
    allowed_hosts: list[str] = field(default_factory=list)

    # Multi-user mode (streamable-http only): when enabled, each caller may
    # supply their own Odoo identity via HTTP headers instead of everyone
    # sharing the credentials below. Those credentials become an optional
    # fallback for calls that don't send the headers (e.g. stdio, or a
    # client that hasn't been configured yet).
    per_session_auth: bool = False
    session_user_header: str = "X-Odoo-User"
    session_api_key_header: str = "X-Odoo-Api-Key"
    session_connection_idle_timeout: float = 1800.0

    # Per-user OAuth sign-in (streamable-http only). Each person signs in
    # once with their Odoo login + API key and the client keeps a personal
    # token. Needed for shared clients (e.g. Claude Team custom connectors)
    # that can't keep per-person headers. Implies per_session_auth.
    oauth_enabled: bool = False
    public_url: Optional[str] = None
    oauth_secret: Optional[str] = None
    oauth_db_path: str = "~/.mcp-server-odoo/oauth.sqlite"

    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.oauth_enabled:
            # OAuth callers always bring their own identity.
            self.per_session_auth = True
            if not self.public_url or not self.public_url.startswith(("https://", "http://")):
                raise ValueError(
                    "ODOO_MCP_OAUTH requires ODOO_MCP_PUBLIC_URL "
                    "(the public base URL of this server, e.g. https://mcp.example.com)"
                )
            self.public_url = self.public_url.rstrip("/")
            if not self.oauth_secret or len(self.oauth_secret) < 32:
                raise ValueError(
                    "ODOO_MCP_OAUTH requires ODOO_MCP_OAUTH_SECRET with at least 32 characters"
                )
        # Validate URL
        if not self.url:
            raise ValueError("ODOO_URL is required")

        # Ensure URL format
        if not self.url.startswith(("http://", "https://")):
            raise ValueError("ODOO_URL must start with http:// or https://")

        # Validate YOLO mode
        valid_yolo_modes = {"off", "read", "true"}
        if self.yolo_mode not in valid_yolo_modes:
            raise ValueError(
                f"Invalid YOLO mode: {self.yolo_mode}. "
                f"Must be one of: {', '.join(valid_yolo_modes)}"
            )

        # Validate authentication (relaxed for YOLO mode, and relaxed further
        # when per_session_auth is on — callers bring their own credentials
        # per request, so no global fallback is required at startup).
        has_api_key = bool(self.api_key)
        has_credentials = bool(self.username and self.password)

        if not self.per_session_auth:
            # In YOLO mode, we might need username even with API key for standard auth
            if self.is_yolo_enabled:
                if not has_credentials and not (has_api_key and self.username):
                    raise ValueError(
                        "YOLO mode requires either username/password or username/API key"
                    )
            else:
                if not has_api_key and not has_credentials:
                    raise ValueError(
                        "Authentication required: provide either ODOO_API_KEY or "
                        "both ODOO_USER and ODOO_PASSWORD"
                    )

        if self.per_session_auth and self.transport != "streamable-http":
            raise ValueError(
                "ODOO_MCP_PER_SESSION_AUTH requires ODOO_MCP_TRANSPORT=streamable-http "
                "(stdio has no per-request HTTP headers to carry credentials)"
            )

        if self.session_connection_idle_timeout <= 0:
            raise ValueError("ODOO_MCP_SESSION_CONNECTION_IDLE_TIMEOUT must be positive")

        # Validate numeric fields
        if self.default_limit <= 0:
            raise ValueError("ODOO_MCP_DEFAULT_LIMIT must be positive")

        if self.max_limit <= 0:
            raise ValueError("ODOO_MCP_MAX_LIMIT must be positive")

        if self.default_limit > self.max_limit:
            raise ValueError("ODOO_MCP_DEFAULT_LIMIT cannot exceed ODOO_MCP_MAX_LIMIT")

        # Validate log level
        valid_log_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if self.log_level.upper() not in valid_log_levels:
            raise ValueError(
                f"Invalid log level: {self.log_level}. "
                f"Must be one of: {', '.join(valid_log_levels)}"
            )

        # Validate transport
        valid_transports = {"stdio", "streamable-http"}
        if self.transport not in valid_transports:
            raise ValueError(
                f"Invalid transport: {self.transport}. "
                f"Must be one of: {', '.join(valid_transports)}"
            )

        # Validate port
        if self.port <= 0 or self.port > 65535:
            raise ValueError("Port must be between 1 and 65535")

        # Validate session idle timeout
        if self.session_idle_timeout is not None and self.session_idle_timeout <= 0:
            raise ValueError("ODOO_MCP_SESSION_IDLE_TIMEOUT must be positive")

        # Without this warning, the silent non-registration is hard to debug.
        if self.enable_method_calls and self.yolo_mode != "true":
            logger.warning(
                "ODOO_MCP_ENABLE_METHOD_CALLS=true ignored: requires ODOO_YOLO=true "
                "(full YOLO mode); current yolo_mode=%r",
                self.yolo_mode,
            )

    @property
    def uses_api_key(self) -> bool:
        """Check if configuration uses API key authentication."""
        return bool(self.api_key)

    @property
    def uses_credentials(self) -> bool:
        """Check if configuration uses username/password authentication."""
        return bool(self.username and self.password)

    @property
    def is_yolo_enabled(self) -> bool:
        """Check if any YOLO mode is active."""
        return self.yolo_mode != "off"

    @property
    def is_write_allowed(self) -> bool:
        """Check if write operations are allowed in current mode."""
        return self.yolo_mode == "true"

    def get_endpoint_paths(self) -> Dict[str, str]:
        """Get appropriate endpoint paths based on mode.

        The DB endpoint always uses the server-wide ``/xmlrpc/db`` path
        so that database listing works even when multiple databases exist
        (MCP addon routes require a DB context that isn't available yet).

        Returns:
            Dict[str, str]: Mapping of endpoint names to paths
        """
        if self.is_yolo_enabled:
            # Use standard Odoo endpoints in YOLO mode
            return {"db": "/xmlrpc/db", "common": "/xmlrpc/2/common", "object": "/xmlrpc/2/object"}
        else:
            # DB endpoint is always server-wide; common/object use MCP routes
            return {
                "db": "/xmlrpc/db",
                "common": "/mcp/xmlrpc/common",
                "object": "/mcp/xmlrpc/object",
            }

    @classmethod
    def from_env(cls, env_file: Optional[Path] = None) -> "OdooConfig":
        """Create configuration from environment variables.

        Args:
            env_file: Optional path to .env file

        Returns:
            OdooConfig: Validated configuration object
        """
        return load_config(env_file)


def load_config(env_file: Optional[Path] = None) -> OdooConfig:
    """Load configuration from environment variables and .env file.

    Args:
        env_file: Optional path to .env file. If not provided,
                 looks for .env in current directory.

    Returns:
        OdooConfig: Validated configuration object

    Raises:
        ValueError: If required configuration is missing or invalid
    """
    # Check if we have a .env file or environment variables
    if env_file:
        if not env_file.exists():
            raise ValueError(
                f"Configuration file not found: {env_file}\n"
                "Please create a .env file based on .env.example"
            )
        load_dotenv(env_file)
    else:
        # Try to load .env from current directory
        default_env = Path(".env")
        env_loaded = False

        if default_env.exists():
            load_dotenv(default_env)
            env_loaded = True

        # If no .env file found and no ODOO_URL in environment, raise error
        if not env_loaded and not os.getenv("ODOO_URL"):
            raise ValueError(
                "No .env file found and ODOO_URL not set in environment.\n"
                "Please create a .env file based on .env.example or set environment variables."
            )

    # Helper function to get int with default
    def get_int_env(key: str, default: int) -> int:
        value = os.getenv(key)
        if value is None:
            return default
        try:
            return int(value)
        except ValueError:
            raise ValueError(f"{key} must be a valid integer") from None

    def get_optional_float_env(key: str) -> Optional[float]:
        value = os.getenv(key)
        if value is None or not value.strip():
            return None
        try:
            return float(value)
        except ValueError:
            raise ValueError(f"{key} must be a valid number") from None

    def get_bool_env(key: str, default: bool = False) -> bool:
        raw = os.getenv(key)
        if raw is None:
            return default
        return raw.strip().lower() in {"true", "1", "yes"}

    # Helper function to parse YOLO mode
    def get_yolo_mode() -> str:
        yolo_env = os.getenv("ODOO_YOLO", "off").strip().lower()
        # Map various inputs to valid modes
        if yolo_env in ["", "false", "0", "off", "no"]:
            return "off"
        elif yolo_env in ["read", "readonly", "read-only"]:
            return "read"
        elif yolo_env in ["true", "1", "yes", "full"]:
            return "true"
        else:
            # Invalid value - will be caught by validation
            return yolo_env

    # Helper function to parse allowed hosts
    def parse_allowed_hosts() -> list[str]:
        hosts = os.getenv("ODOO_MCP_ALLOWED_HOSTS", "").strip()
        if not hosts:
            return []
        return [h.strip() for h in hosts.split(",") if h.strip()]

    # Create configuration
    config = OdooConfig(
        url=os.getenv("ODOO_URL", "").strip(),
        api_key=os.getenv("ODOO_API_KEY", "").strip() or None,
        username=os.getenv("ODOO_USER", "").strip() or None,
        password=os.getenv("ODOO_PASSWORD", "").strip() or None,
        database=os.getenv("ODOO_DB", "").strip() or None,
        log_level=os.getenv("ODOO_MCP_LOG_LEVEL", "INFO").strip(),
        default_limit=get_int_env("ODOO_MCP_DEFAULT_LIMIT", 10),
        max_limit=get_int_env("ODOO_MCP_MAX_LIMIT", 100),
        max_smart_fields=get_int_env("ODOO_MCP_MAX_SMART_FIELDS", 15),
        transport=os.getenv("ODOO_MCP_TRANSPORT", "stdio").strip(),
        host=os.getenv("ODOO_MCP_HOST", "localhost").strip(),
        port=get_int_env("ODOO_MCP_PORT", 8000),
        session_idle_timeout=get_optional_float_env("ODOO_MCP_SESSION_IDLE_TIMEOUT"),
        locale=os.getenv("ODOO_LOCALE", "").strip() or None,
        yolo_mode=get_yolo_mode(),
        enable_method_calls=get_bool_env("ODOO_MCP_ENABLE_METHOD_CALLS", False),
        allowed_hosts=parse_allowed_hosts(),
        per_session_auth=get_bool_env("ODOO_MCP_PER_SESSION_AUTH", False),
        session_user_header=os.getenv("ODOO_MCP_SESSION_USER_HEADER", "X-Odoo-User").strip()
        or "X-Odoo-User",
        session_api_key_header=os.getenv(
            "ODOO_MCP_SESSION_API_KEY_HEADER", "X-Odoo-Api-Key"
        ).strip()
        or "X-Odoo-Api-Key",
        session_connection_idle_timeout=get_optional_float_env(
            "ODOO_MCP_SESSION_CONNECTION_IDLE_TIMEOUT"
        )
        or 1800.0,
        oauth_enabled=get_bool_env("ODOO_MCP_OAUTH", False),
        public_url=os.getenv("ODOO_MCP_PUBLIC_URL", "").strip() or None,
        oauth_secret=os.getenv("ODOO_MCP_OAUTH_SECRET", "").strip() or None,
        oauth_db_path=os.getenv("ODOO_MCP_OAUTH_DB", "").strip()
        or "~/.mcp-server-odoo/oauth.sqlite",
    )

    return config


# Singleton configuration instance
_config: Optional[OdooConfig] = None


def get_config() -> OdooConfig:
    """Get the singleton configuration instance.

    Returns:
        OdooConfig: The configuration object

    Raises:
        ValueError: If configuration is not yet loaded
    """
    global _config
    if _config is None:
        _config = load_config()
    return _config


def set_config(config: OdooConfig) -> None:
    """Set the singleton configuration instance.

    This is primarily useful for testing.

    Args:
        config: The configuration object to set
    """
    global _config
    _config = config


def reset_config() -> None:
    """Reset the singleton configuration instance.

    This is primarily useful for testing.
    """
    global _config
    _config = None
