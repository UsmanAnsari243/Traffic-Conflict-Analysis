"""Pure-stdlib RFC 6455 WebSocket handshake, framing codec, and client/server connection helpers."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import ssl
import struct
import threading
import urllib.parse
from typing import Any

import numpy as np

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

OP_CONT = 0x0
OP_TEXT = 0x1
OP_BINARY = 0x2
OP_CLOSE = 0x8
OP_PING = 0x9
OP_PONG = 0xA

DEFAULT_MAX_PAYLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


class WebSocketError(Exception):
    """Base error for WebSocket handshake, framing, or connection issues."""


class WebSocketClosedError(WebSocketError):
    """Raised when the WebSocket peer has closed the connection."""

    def __init__(self, code: int = 1000, reason: str = "") -> None:
        self.code = int(code)
        self.reason = str(reason)
        super().__init__(f"WebSocket closed ({self.code}): {self.reason}" if self.reason else f"WebSocket closed ({self.code})")


class WebSocketProtocolError(WebSocketError):
    """Raised when a malformed or oversized WebSocket frame is received."""


def compute_accept_key(sec_websocket_key: str) -> str:
    """Compute RFC 6455 Sec-WebSocket-Accept header value from client Sec-WebSocket-Key."""
    digest = hashlib.sha1((sec_websocket_key.strip() + _WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def is_websocket_upgrade(headers: Any) -> bool:
    """Return True if HTTP request headers request a valid RFC 6455 WebSocket upgrade."""
    if headers is None:
        return False
    upgrade = str(headers.get("Upgrade") or "").strip().lower()
    conn = str(headers.get("Connection") or "").lower()
    ws_key = str(headers.get("Sec-WebSocket-Key") or "").strip()
    conn_tokens = {tok.strip() for tok in conn.split(",") if tok.strip()}
    return upgrade == "websocket" and "upgrade" in conn_tokens and bool(ws_key)


def _xor_mask(data: bytes, mask: bytes) -> bytes:
    """Fast RFC 6455 4-byte XOR masking/unmasking."""
    if not data:
        return b""
    arr = np.frombuffer(data, dtype=np.uint8)
    n = len(arr)
    mask_u8 = np.frombuffer(mask, dtype=np.uint8)
    if n >= 4:
        tiled = np.tile(mask_u8, (n + 3) // 4)[:n]
    else:
        tiled = mask_u8[:n]
    return np.bitwise_xor(arr, tiled).tobytes()


class WebSocketConnection:
    """Thread-safe RFC 6455 framed WebSocket connection over a connected TCP/TLS socket."""

    def __init__(
        self,
        sock: socket.socket,
        *,
        server_side: bool = True,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        initial_buffer: bytes = b"",
    ) -> None:
        self.sock = sock
        self.server_side = bool(server_side)
        self.max_payload_bytes = max(1024, int(max_payload_bytes))
        self._buf = bytearray(initial_buffer)
        self._send_lock = threading.Lock()
        self._recv_lock = threading.Lock()
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            try:
                chunk = self.sock.recv(max(4096, n - len(self._buf)))
            except (OSError, TimeoutError) as exc:
                raise WebSocketClosedError(1006, str(exc)) from exc
            if not chunk:
                raise WebSocketClosedError(1006, "Unexpected EOF")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def send_frame(self, opcode: int, payload: bytes = b"") -> None:
        """Send a single RFC 6455 frame."""
        if self._closed and opcode != OP_CLOSE:
            raise WebSocketClosedError(1000, "Connection is closed")
        data = bytes(payload)
        length = len(data)
        first_byte = 0x80 | (opcode & 0x0F)
        mask_bit = 0x00 if self.server_side else 0x80

        header = bytearray()
        header.append(first_byte)
        if length < 126:
            header.append(mask_bit | length)
        elif length < 65536:
            header.append(mask_bit | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(mask_bit | 127)
            header.extend(struct.pack("!Q", length))

        if not self.server_side:
            mask_key = os.urandom(4)
            header.extend(mask_key)
            body = _xor_mask(data, mask_key)
        else:
            body = data

        with self._send_lock:
            if self._closed and opcode != OP_CLOSE:
                raise WebSocketClosedError(1000, "Connection is closed")
            try:
                self.sock.sendall(bytes(header) + body)
            except OSError as exc:
                self._closed = True
                raise WebSocketClosedError(1006, str(exc)) from exc

    def send_text(self, text: str) -> None:
        self.send_frame(OP_TEXT, text.encode("utf-8"))

    def send_bytes(self, data: bytes) -> None:
        self.send_frame(OP_BINARY, data)

    def send_json(self, obj: Any) -> None:
        self.send_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))

    def send_ping(self, payload: bytes = b"") -> None:
        self.send_frame(OP_PING, payload[:125])

    def send_pong(self, payload: bytes = b"") -> None:
        self.send_frame(OP_PONG, payload[:125])

    def close(self, code: int = 1000, reason: str = "") -> None:
        """Send CLOSE frame (best-effort) and close underlying socket."""
        if not self._closed:
            payload = struct.pack("!H", int(code)) + reason.encode("utf-8")[:123]
            try:
                self.send_frame(OP_CLOSE, payload)
            except WebSocketError:
                pass
            self._closed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass

    def _read_single_frame(self) -> tuple[bool, int, bytes]:
        b1, b2 = self._recv_exact(2)
        fin = bool(b1 & 0x80)
        rsv = b1 & 0x70
        opcode = b1 & 0x0F
        if rsv != 0:
            self.close(1002, "Unsupported RSV bits")
            raise WebSocketProtocolError("Unsupported RSV bits in WebSocket frame")

        masked = bool(b2 & 0x80)
        if self.server_side and not masked:
            self.close(1002, "Client frames must be masked")
            raise WebSocketProtocolError("Unmasked client WebSocket frame")

        payload_len = b2 & 0x7F
        if payload_len == 126:
            payload_len = struct.unpack("!H", self._recv_exact(2))[0]
        elif payload_len == 127:
            payload_len = struct.unpack("!Q", self._recv_exact(8))[0]

        if payload_len > self.max_payload_bytes:
            self.close(1009, "Payload too large")
            raise WebSocketProtocolError(
                f"WebSocket payload {payload_len} bytes exceeds limit {self.max_payload_bytes}"
            )

        mask_key = self._recv_exact(4) if masked else b""
        payload = self._recv_exact(payload_len) if payload_len > 0 else b""
        if masked and payload:
            payload = _xor_mask(payload, mask_key)
        return fin, opcode, payload

    def recv_frame(self) -> tuple[int, bytes]:
        """Read next complete data message `(opcode, bytes)`, handling control frames and fragments."""
        with self._recv_lock:
            msg_opcode: int | None = None
            fragments: list[bytes] = []
            total_bytes = 0

            while True:
                fin, opcode, payload = self._read_single_frame()

                if opcode == OP_CLOSE:
                    code = struct.unpack("!H", payload[:2])[0] if len(payload) >= 2 else 1000
                    reason = payload[2:].decode("utf-8", errors="replace") if len(payload) > 2 else ""
                    if not self._closed:
                        try:
                            self.send_frame(OP_CLOSE, payload[:2])
                        except WebSocketError:
                            pass
                        self._closed = True
                        try:
                            self.sock.close()
                        except OSError:
                            pass
                    raise WebSocketClosedError(code, reason)

                if opcode == OP_PING:
                    self.send_pong(payload)
                    continue

                if opcode == OP_PONG:
                    continue

                if opcode in (OP_TEXT, OP_BINARY):
                    if msg_opcode is not None:
                        self.close(1002, "Unexpected new frame during fragment")
                        raise WebSocketProtocolError("Interleaved WebSocket data frame")
                    msg_opcode = opcode
                    total_bytes += len(payload)
                    if total_bytes > self.max_payload_bytes:
                        self.close(1009, "Fragmented message too large")
                        raise WebSocketProtocolError("Fragmented message exceeds max_payload_bytes")
                    if fin:
                        return msg_opcode, payload
                    fragments.append(payload)
                    continue

                if opcode == OP_CONT:
                    if msg_opcode is None:
                        self.close(1002, "Unexpected continuation frame")
                        raise WebSocketProtocolError("Continuation frame without start frame")
                    total_bytes += len(payload)
                    if total_bytes > self.max_payload_bytes:
                        self.close(1009, "Fragmented message too large")
                        raise WebSocketProtocolError("Fragmented message exceeds max_payload_bytes")
                    fragments.append(payload)
                    if fin:
                        return msg_opcode, b"".join(fragments)
                    continue

                self.close(1002, f"Unsupported opcode {opcode}")
                raise WebSocketProtocolError(f"Unsupported WebSocket opcode: {opcode}")

    def recv_message(self) -> tuple[int, bytes] | None:
        """Return `(opcode, payload)` or `None` on clean peer close."""
        try:
            return self.recv_frame()
        except WebSocketClosedError:
            return None


def perform_server_handshake(
    sock: socket.socket,
    headers: Any,
    *,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
    subprotocol: str | None = None,
    initial_buffer: bytes = b"",
) -> WebSocketConnection:
    """Send HTTP 101 Switching Protocols response and return a server-side `WebSocketConnection`."""
    ws_key = str(headers.get("Sec-WebSocket-Key") or "").strip() if headers is not None else ""
    if not ws_key:
        raise WebSocketProtocolError("Missing Sec-WebSocket-Key header")

    accept = compute_accept_key(ws_key)
    lines = [
        "HTTP/1.1 101 Switching Protocols",
        "Upgrade: websocket",
        "Connection: Upgrade",
        f"Sec-WebSocket-Accept: {accept}",
    ]
    if subprotocol:
        lines.append(f"Sec-WebSocket-Protocol: {subprotocol}")
    resp = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")
    sock.sendall(resp)
    return WebSocketConnection(
        sock,
        server_side=True,
        max_payload_bytes=max_payload_bytes,
        initial_buffer=initial_buffer,
    )


def ws_connect_client(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
    ssl_context: ssl.SSLContext | None = None,
) -> WebSocketConnection:
    """Open an RFC 6455 client WebSocket connection to a `ws://` or `wss://` URL."""
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("ws", "wss"):
        raise ValueError(f"Unsupported WebSocket scheme: {scheme!r}")
    host = parsed.hostname
    if not host:
        raise ValueError("WebSocket URL must specify a host")
    port = parsed.port or (443 if scheme == "wss" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    raw_sock = socket.create_connection((host, port), timeout=timeout)
    if scheme == "wss":
        ctx = ssl_context or ssl.create_default_context()
        sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=host)
    else:
        sock = raw_sock
    sock.settimeout(timeout)

    ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
    host_hdr = f"{host}:{port}" if parsed.port else host
    req_lines = [
        f"GET {path} HTTP/1.1",
        f"Host: {host_hdr}",
        "Upgrade: websocket",
        "Connection: Upgrade",
        f"Sec-WebSocket-Key: {ws_key}",
        "Sec-WebSocket-Version: 13",
    ]
    if headers:
        for k, v in headers.items():
            req_lines.append(f"{k}: {v}")
    sock.sendall(("\r\n".join(req_lines) + "\r\n\r\n").encode("ascii"))

    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            sock.close()
            raise WebSocketProtocolError("Connection closed during WebSocket handshake")
        buf.extend(chunk)
        if len(buf) > 32768:
            sock.close()
            raise WebSocketProtocolError("Oversized HTTP handshake response")

    hdr_end = buf.index(b"\r\n\r\n") + 4
    hdr_text = bytes(buf[:hdr_end]).decode("latin-1")
    leftover = bytes(buf[hdr_end:])
    resp_lines = hdr_text.split("\r\n")
    status_line = resp_lines[0] if resp_lines else ""
    if " 101 " not in status_line:
        sock.close()
        raise WebSocketProtocolError(f"WebSocket upgrade rejected: {status_line}")

    resp_headers: dict[str, str] = {}
    for line in resp_lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            resp_headers[k.strip().lower()] = v.strip()

    expected_accept = compute_accept_key(ws_key)
    if resp_headers.get("sec-websocket-accept", "") != expected_accept:
        sock.close()
        raise WebSocketProtocolError("Invalid Sec-WebSocket-Accept from server")

    return WebSocketConnection(
        sock,
        server_side=False,
        max_payload_bytes=max_payload_bytes,
        initial_buffer=leftover,
    )
