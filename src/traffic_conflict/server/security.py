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
from typing import Any

ALLOWED_STREAM_SCHEMES = frozenset({"rtsp", "rtsps", "http", "https"})
ALLOWED_REMOTE_SCHEMES = frozenset({"http", "https", "ws", "wss"})
LOCAL_BIND_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def default_bind_host() -> str:
    """Bind strictly to localhost unless TCA_HOST explicitly permits network exposure."""
    return os.environ.get("TCA_HOST", "127.0.0.1").strip() or "127.0.0.1"


def allowed_cors_origin(request_origin: str | None) -> str | None:
    """The Access-Control-Allow-Origin value for another origin: only what TCA_CORS_ORIGINS lists.

    The Studio is served by this server, so it needs none, and another port on this machine is another origin.
    """
    explicit = os.environ.get("TCA_CORS_ORIGINS", "").strip()
    if explicit == "*":
        return "*"
    allowed = {o.strip().rstrip("/") for o in explicit.split(",") if o.strip()}
    if request_origin and request_origin.rstrip("/") in allowed:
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
    return fetch_site in ("cross-site", "same-site")          # same-site includes other ports on this machine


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


# Cloud instance metadata and platform services; refused whatever is allowed otherwise
_METADATA_IPS = {ipaddress.ip_address(a) for a in
                 ("169.254.169.254", "100.100.100.200", "168.63.129.16", "fd00:ec2::254")}
_METADATA_NAMES = ("metadata", "metadata.google.internal")
_NAT64 = ipaddress.ip_network("64:ff9b::/96")


def classify_address(address: str) -> str:
    """'blocked', 'loopback', 'private' or 'public'. An IPv4 address carried inside IPv6 is judged as IPv4."""
    ip = ipaddress.ip_address(address.split("%")[0])
    if ip.version == 6:
        inner = ip.ipv4_mapped or ip.sixtofour
        if inner is None and ip in _NAT64:
            inner = ipaddress.ip_address(int(ip) & 0xFFFFFFFF)
        ip = inner or ip
    if ip in _METADATA_IPS or ip.is_link_local or ip.is_unspecified or ip.is_multicast:
        return "blocked"
    if ip.is_loopback:          # before is_reserved: ::1 is both
        return "loopback"
    if ip.is_reserved:
        return "blocked"
    return "public" if ip.is_global else "private"      # not global includes carrier-grade NAT, 100.64.0.0/10


def resolve_stream_host(host: str) -> list[str]:
    """Every address the host stands for. Raises OSError or UnicodeError when it cannot be resolved."""
    try:
        return [str(ipaddress.ip_address(host))]
    except ValueError:
        return list(dict.fromkeys(info[4][0] for info in socket.getaddrinfo(host, None)))


def private_cameras_enabled() -> bool:
    """The owner's setting on the server; nothing sent in a request can replace it."""
    return os.environ.get("TCA_ALLOW_PRIVATE_CAMERAS", "").strip().lower() in ("1", "true", "yes")


def private_remote_enabled() -> bool:
    """Owner opt-in for connecting to a remote GPU inference server on LAN/Tailscale/ZeroTier."""
    return os.environ.get("TCA_ALLOW_PRIVATE_REMOTE", "").strip().lower() in ("1", "true", "yes")


def mask_secret_token(token: str | None) -> str:
    """Write-only secret masking: returns '****xxxx' (or '****' for short tokens, '' when unset)."""
    tok = (token or "").strip()
    if not tok:
        return ""
    if len(tok) >= 8:
        return f"****{tok[-4:]}"
    return "****"


def vetted_stream_addresses(
    url_str: str,
    *,
    registered_sources: set[str] | None = None,
    allow_registered_private: bool = False,
    allow_private: bool = False,
    purpose: str = "camera",
) -> tuple[list[str], str | None, int]:
    """(addresses that may be connected to, None, 200), or ([], why not, HTTP status). See validate_stream_url."""
    url = (url_str or "").strip()
    try:
        parsed = urllib.parse.urlparse(url)
        scheme, host = parsed.scheme.lower(), parsed.hostname
        _ = parsed.port                                 # raises on a port out of range
    except ValueError:
        return [], "Malformed stream URL", 400
    allowed_schemes = ALLOWED_REMOTE_SCHEMES if purpose == "remote" else ALLOWED_STREAM_SCHEMES
    if scheme not in allowed_schemes:
        return [], f"Unsupported stream URL scheme {scheme!r}", 400
    if not host:
        return [], "Stream URL must specify a host", 400
    if host.lower().rstrip(".") in _METADATA_NAMES:
        return [], "Blocked metadata host", 403
    try:
        addresses = resolve_stream_host(host)
        kinds = {classify_address(a) for a in addresses}
    except (OSError, UnicodeError, ValueError):
        return [], "Could not resolve the stream host, so it was refused", 400
    if not kinds or "blocked" in kinds:
        return [], "Blocked metadata, link-local or reserved address", 403

    if purpose == "remote":
        owner = private_remote_enabled()
        if "private" in kinds and not owner:
            return [], (
                "Blocked private-network remote GPU address. Set TCA_ALLOW_PRIVATE_REMOTE=1 on the server "
                "to connect to a LAN/Tailscale/ZeroTier GPU host."
            ), 403
        if "loopback" in kinds and not (owner or allow_private):
            return [], (
                "Blocked loopback remote GPU address unless TCA_ALLOW_PRIVATE_REMOTE=1 or explicitly allowed."
            ), 403
        return addresses, None, 200

    marked = bool(allow_private) or (
        allow_registered_private and registered_sources is not None and url in registered_sources)
    owner = private_cameras_enabled()
    if "loopback" in kinds and not (owner and marked):
        return [], ("Blocked loopback address. It needs TCA_ALLOW_PRIVATE_CAMERAS=1 on the server and "
                       "allow_private_network on the camera."), 403
    if "private" in kinds and not owner:
        return [], "Blocked private-network address. Set TCA_ALLOW_PRIVATE_CAMERAS=1 on the server to use LAN cameras.", 403
    return addresses, None, 200


def validate_stream_url(
    url_str: str,
    *,
    registered_sources: set[str] | None = None,
    allow_registered_private: bool = False,
    allow_private: bool = False,
    purpose: str = "camera",
) -> tuple[bool, str | None, int]:
    """Validate an RTSP/HTTP camera URL (or remote GPU URL with purpose='remote'): (ok, message, HTTP status).

    Metadata, link-local, unspecified, multicast and reserved addresses are never allowed. Private LAN addresses
    need TCA_ALLOW_PRIVATE_CAMERAS=1 (or TCA_ALLOW_PRIVATE_REMOTE=1 for purpose='remote'); loopback needs that
    and the camera marked allow_private_network. A name that does not resolve is refused, and every address it
    resolves to must pass.
    """
    addresses, message, status = vetted_stream_addresses(
        url_str, registered_sources=registered_sources,
        allow_registered_private=allow_registered_private, allow_private=allow_private, purpose=purpose)
    return bool(addresses), message, status


def validate_remote_url(
    url_str: str,
    *,
    allow_loopback: bool = True,
) -> tuple[bool, str | None, int]:
    """Validate a remote GPU inference server URL honoring TCA_ALLOW_PRIVATE_REMOTE=1."""
    return validate_stream_url(url_str, allow_private=allow_loopback, purpose="remote")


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

    def retry_after(self, client_key: str) -> int:
        """Seconds until the oldest hit in the active window expires (minimum 1)."""
        now = time.monotonic()
        cutoff = now - self.window_s
        with self._lock:
            hist = [t for t in self._hits.get(client_key, []) if t >= cutoff]
            if not hist:
                return 1
            rem = self.window_s - (now - hist[0])
            return max(1, int(rem) + (1 if rem > int(rem) else 0))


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
