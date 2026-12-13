"""Security primitives: SSRF source validation, strict CORS, bearer auth, and rate limiting."""
from __future__ import annotations

import hmac
import ipaddress
import os
import re
import socket
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

ALLOWED_STREAM_SCHEMES = frozenset({"rtsp", "rtsps", "http", "https"})
LOCAL_BIND_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def default_bind_host() -> str:
    """Bind strictly to localhost unless TCA_HOST explicitly permits network exposure."""
    return os.environ.get("TCA_HOST", "127.0.0.1").strip() or "127.0.0.1"


def allowed_cors_origin(request_origin: str | None) -> str | None:
    """Return allowed Origin header (strict localhost/configured origins, never blanket '*' by default)."""
    explicit = os.environ.get("TCA_CORS_ORIGINS", "").strip()
    if explicit == "*":
        return "*"
    if explicit:
        allowed = {o.strip().rstrip("/") for o in explicit.split(",") if o.strip()}
        if request_origin and request_origin.rstrip("/") in allowed:
            return request_origin
        return None
    if not request_origin:
        return None
    parsed = urllib.parse.urlparse(request_origin)
    host = (parsed.hostname or "").lower()
    if host in LOCAL_BIND_HOSTS:
        return request_origin
    return None


# tunnel and notebook proxies whose DNS an attacker cannot point at this machine
_PROXY_HOST_SUFFIXES = (".trycloudflare.com", ".googleusercontent.com")


def host_allowed(host_header: str | None) -> bool:
    """True for loopback names, the known notebook/tunnel proxies and TCA_ALLOWED_HOSTS."""
    if not host_header:
        return True          # only non-browser clients omit Host
    host = (urllib.parse.urlparse("//" + host_header).hostname or "").lower()
    extra = {h.strip().lower() for h in os.environ.get("TCA_ALLOWED_HOSTS", "").split(",") if h.strip()}
    return host in LOCAL_BIND_HOSTS or host in extra or host.endswith(_PROXY_HOST_SUFFIXES)


def cross_site_request(headers: Any, changes_state: bool) -> bool:
    """True when a browser says the request comes from a page that is not this application."""
    fetch_site = str(headers.get("Sec-Fetch-Site") or "").lower()
    if fetch_site in ("same-origin", "none"):
        return False
    origin = headers.get("Origin")
    if origin and allowed_cors_origin(origin):
        return False
    if origin and changes_state:
        return urllib.parse.urlparse(origin).netloc.lower() != str(headers.get("Host") or "").lower()
    return fetch_site == "cross-site"


def check_bearer_auth(headers: Any) -> tuple[bool, str | None]:
    """Verify optional TCA_API_TOKEN via timing-safe comparison when configured."""
    token = os.environ.get("TCA_API_TOKEN", "").strip()
    if not token:
        return True, None
    auth = ""
    if headers is not None:
        auth = str(headers.get("Authorization") or headers.get("X-API-Key") or "").strip()
    if auth.lower().startswith("bearer "):
        candidate = auth[7:].strip()
    else:
        candidate = auth
    if not candidate or not hmac.compare_digest(candidate, token):
        return False, "Unauthorized: valid API token required"
    return True, None


def _is_private_or_reserved_ip(host: str) -> tuple[bool, str | None]:
    """Resolve host/IP and report whether any address is loopback, private, link-local, or reserved."""
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
        ips = [ip]
    except ValueError:
        if host.lower() in ("localhost", "localhost.localdomain"):
            return True, "loopback/localhost"
        if host.lower() in ("metadata.google.internal", "metadata"):
            return True, "link-local / metadata IP (169.254.169.254)"
        try:
            infos = socket.getaddrinfo(host, None)
            ips = [ipaddress.ip_address(info[4][0].split("%")[0]) for info in infos]
        except OSError:
            return False, None

    for ip in ips:
        if ip.is_link_local or str(ip) == "169.254.169.254":
            return True, f"link-local / metadata IP ({ip})"
        if ip.is_loopback or ip.is_multicast or ip.is_unspecified or ip.is_reserved:
            return True, f"restricted IP ({ip})"
        if ip.is_private:
            return True, f"private IP ({ip})"
    return False, None


def validate_stream_url(
    url_str: str,
    *,
    registered_sources: set[str] | None = None,
    allow_registered_private: bool = False,
    allow_private: bool = False,
) -> tuple[bool, str | None, int]:
    """Validate RTSP/HTTP camera stream URLs against SSRF and internal metadata abuse.

    Private LAN IPs (e.g. 192.168.x.x RTSP IP cameras) are blocked by default for arbitrary
    unconfigured URLs, but permitted when explicitly registered via camera management
    (with allow_private_network=True / allow_private=True) or listed in TCA_ALLOW_PRIVATE_CAMERAS=1.
    Cloud metadata (169.254.0.0/16, 169.254.169.254) is ALWAYS blocked even when allow_private=True.
    """
    parsed = urllib.parse.urlparse((url_str or "").strip())
    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_STREAM_SCHEMES:
        return False, f"Unsupported stream URL scheme {scheme!r}", 400
    host = parsed.hostname
    if not host:
        return False, "Stream URL must specify a host", 400

    # Cloud metadata endpoint is never allowed (direct IP or DNS resolution)
    try:
        ip_direct = ipaddress.ip_address(host.strip("[]"))
        if ip_direct.is_link_local or str(ip_direct) == "169.254.169.254":
            return False, "Blocked link-local / metadata IP address", 403
    except ValueError:
        pass

    env_allow_priv = os.environ.get("TCA_ALLOW_PRIVATE_CAMERAS", "").strip().lower() in ("1", "true", "yes")
    is_registered = (registered_sources is not None and url_str.strip() in registered_sources) or bool(allow_private)
    permit_private = bool(allow_private) or (allow_registered_private and is_registered)

    is_priv, reason = _is_private_or_reserved_ip(host)
    if is_priv:
        if reason and ("link-local" in reason or "metadata" in reason or "169.254." in reason):
            return False, f"Blocked link-local / metadata IP address ({reason})", 403
        # Loopback/unspecified still blocked unless explicitly registered with private flag
        if reason and ("loopback" in reason or "127." in reason or "::1" in reason):
            if not permit_private:
                return False, f"Blocked stream host ({reason}) to prevent SSRF", 403
        elif not (env_allow_priv or permit_private):
            return False, (
                f"Blocked unregistered private-network host ({reason}). "
                "Register this camera explicitly or set TCA_ALLOW_PRIVATE_CAMERAS=1 for LAN IP cameras."
            ), 403

    return True, None, 200


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter for expensive endpoints."""

    def __init__(self, max_requests: int = 30, window_s: float = 60.0):
        self.max_requests = max(1, int(max_requests))
        self.window_s = max(1.0, float(window_s))
        self._lock = threading.Lock()
        self._hits: dict[str, list[float]] = {}

    def allow(self, client_key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_s
        with self._lock:
            if len(self._hits) > 1024:
                stale_keys = []
                for k, ts_list in list(self._hits.items()):
                    kept = [t for t in ts_list if t >= cutoff]
                    if kept:
                        self._hits[k] = kept
                    else:
                        stale_keys.append(k)
                for k in stale_keys:
                    self._hits.pop(k, None)
                if len(self._hits) > 1024:
                    # Evict oldest keys if still above cap
                    sorted_keys = sorted(self._hits.items(), key=lambda kv: kv[1][-1] if kv[1] else 0.0)
                    for k, _ in sorted_keys[: len(self._hits) - 1024]:
                        self._hits.pop(k, None)

            hist = [t for t in self._hits.get(client_key, []) if t >= cutoff]
            if len(hist) >= self.max_requests:
                self._hits[client_key] = hist
                return False
            hist.append(now)
            self._hits[client_key] = hist
            return True


def safe_error_message(exc: Exception, fallback: str = "Internal request failure") -> str:
    """Return non-sensitive error description without leaking local filesystem paths."""
    msg = str(exc or "").strip()
    if not msg:
        return fallback
    # Strip Windows/POSIX absolute paths from public API responses
    # any drive letter, UNC share or rooted POSIX path, wherever the server happens to be installed
    if re.search(r"""(?<![A-Za-z])[A-Za-z]:[\\/]|\\\\|\\src\\|(^|[\s'"(=])/[\w.~-]+/""", msg):
        return fallback
    return msg[:220]
