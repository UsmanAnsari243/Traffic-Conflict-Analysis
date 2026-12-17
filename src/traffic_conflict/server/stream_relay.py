"""Open network camera streams without letting the decoder choose where to connect.

OpenCV's FFmpeg resolves names again, follows redirects and reads playlists, so checking a URL first is not
enough. It is pointed at a relay on 127.0.0.1 that connects only to an address that passed the check, refuses
redirects, and for HTTP passes on only video data.
"""

from __future__ import annotations

import os
import socket
import ssl
import threading
import urllib.parse

import cv2

from .security import classify_address, vetted_stream_addresses

DEFAULT_PORTS = {"rtsp": 554, "rtsps": 322, "http": 80, "https": 443}
_HEAD_LIMIT = 64 * 1024
_TIMEOUT_S = 15.0


def _looks_like_video(start: bytes) -> bool:
    """An allow-list, so that playlists and other documents naming further addresses never reach FFmpeg."""
    return (start.lstrip(b"\r\n").startswith(b"--")                # multipart MJPEG boundary
            or start.startswith((b"\xff\xd8", b"\x47", b"FLV", b"\x1a\x45\xdf\xa3", b"RIFF",
                                 b"\x00\x00\x01", b"\x00\x00\x00\x01"))
            or start[4:8] == b"ftyp")


class _Reader:
    def __init__(self, sock: socket.socket):
        self.sock, self.buf = sock, b""

    def fill(self) -> bool:
        data = self.sock.recv(65536)
        self.buf += data
        return bool(data)

    def until_blank_line(self) -> bytes | None:
        while b"\r\n\r\n" not in self.buf:
            if len(self.buf) > _HEAD_LIMIT or not self.fill():
                return None
        head, self.buf = self.buf.split(b"\r\n\r\n", 1)
        return head + b"\r\n\r\n"

    def take(self, n: int) -> bytes | None:
        while len(self.buf) < n:
            if not self.fill():
                return None
        out, self.buf = self.buf[:n], self.buf[n:]
        return out


def _headers(head: bytes) -> dict[str, str]:
    lines = head.decode("latin-1").split("\r\n")[1:]
    return {k.strip().lower(): v.strip() for k, _, v in (line.partition(":") for line in lines) if k}


def _pipe(src: socket.socket, dst: socket.socket) -> None:
    try:
        while data := src.recv(65536):
            dst.sendall(data)
    except OSError:
        pass
    finally:
        for s in (src, dst):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class StreamRelay:
    def __init__(self, url: str, addresses: list[str]):
        parsed = urllib.parse.urlparse(url)
        self.scheme = parsed.scheme.lower()
        self.host = parsed.hostname or ""
        self.addresses = addresses                              # already checked; nothing else is dialled
        self.port = parsed.port or DEFAULT_PORTS[self.scheme]
        self.netloc = parsed.netloc.rsplit("@", 1)[-1]
        self.refused = ""
        self._listener = socket.create_server(("127.0.0.1", 0))
        auth = parsed.netloc.rsplit("@", 1)[0] + "@" if "@" in parsed.netloc else ""
        inner = "rtsp" if self.scheme.startswith("rtsp") else "http"      # TLS, if any, is ended here
        self.url = urllib.parse.urlunparse(
            (inner, f"{auth}127.0.0.1:{self._listener.getsockname()[1]}", parsed.path, parsed.params, parsed.query, ""))
        self._open: list[socket.socket] = []
        threading.Thread(target=self._accept, daemon=True).start()

    def close(self) -> None:
        for s in [self._listener, *self._open]:
            try:
                s.close()
            except OSError:
                pass

    def _accept(self) -> None:
        while True:
            try:
                client, _ = self._listener.accept()
            except OSError:
                return
            self._open.append(client)
            threading.Thread(target=self._serve, args=(client,), daemon=True).start()

    def _connect(self) -> socket.socket:
        for i, address in enumerate(self.addresses):
            try:
                upstream = socket.create_connection((address, self.port), _TIMEOUT_S)
                break
            except OSError:
                if i == len(self.addresses) - 1:
                    raise
        self._open.append(upstream)
        if self.scheme not in ("https", "rtsps"):
            return upstream
        context = ssl.create_default_context()
        if classify_address(address) != "public":        # LAN cameras use self-signed certificates
            context.check_hostname = False
            context.verify_mode = ssl.CERT_NONE
        wrapped = context.wrap_socket(upstream, server_hostname=self.host)
        self._open.append(wrapped)
        return wrapped

    @staticmethod
    def _close_socket(sock: socket.socket | None) -> None:
        if sock is None:
            return
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass

    def _serve(self, client: socket.socket) -> None:
        upstream: socket.socket | None = None
        try:
            upstream = self._connect()
            if self.scheme.startswith("rtsp"):
                self._rtsp(client, upstream)
            else:
                self._http(client, upstream)
        except (OSError, ValueError) as exc:
            self.refused = self.refused or f"Stream connection failed ({type(exc).__name__})"
        finally:
            # shutdown(SHUT_RDWR) unblocks any _pipe thread blocked in recv() on POSIX so FIN is sent immediately.
            self._close_socket(upstream)
            self._close_socket(client)

    def _http(self, client: socket.socket, upstream: socket.socket) -> None:
        asked = _Reader(client).until_blank_line()
        if asked is None:
            return
        lines = [ln for ln in asked.split(b"\r\n") if ln and not ln.lower().startswith((b"host:", b"connection:"))]
        lines[1:1] = [b"Host: " + self.netloc.encode("idna" if self.netloc.isascii() else "utf-8"), b"Connection: close"]
        upstream.sendall(b"\r\n".join(lines) + b"\r\n\r\n")
        wanted = _headers(asked).get("range", "bytes=0-")
        from_start = wanted.startswith("bytes=0-")

        reply = _Reader(upstream)
        head = reply.until_blank_line()
        if head is None:
            return
        status = head.split(b" ", 2)[1:2]
        headers = _headers(head)
        code = status[0] if status else b""
        if code not in (b"200", b"206", b"401"):                # 401 asks for the camera password
            self.refused = ("The camera tried to redirect the stream; redirects are not followed" if code.startswith(b"3")
                            else f"The camera answered {code.decode('latin-1') or 'nothing'}")
            return
        if headers.get("content-encoding", "identity") != "identity":
            self.refused = "Encoded stream responses are not accepted"
            return
        chunked = "chunked" in headers.get("transfer-encoding", "")
        if from_start and code != b"401":
            while len(reply.buf) < 32 and reply.fill():
                pass
            start = reply.buf.split(b"\r\n", 1)[-1] if chunked else reply.buf
            if not _looks_like_video(start):
                self.refused = "The address did not return video (playlists are not accepted)"
                return
        client.sendall(head + reply.buf)
        upstream.settimeout(None)
        _pipe(upstream, client)

    def _rtsp(self, client: socket.socket, upstream: socket.socket) -> None:
        upstream.settimeout(None)
        threading.Thread(target=_pipe, args=(client, upstream), daemon=True).start()
        reply = _Reader(upstream)
        while True:
            while not reply.buf:
                if not reply.fill():
                    return
            if reply.buf[:1] == b"$":                           # interleaved media: '$', channel, length, data
                head = reply.take(4)
                body = head and reply.take(int.from_bytes(head[2:4], "big"))
                if body is None:
                    return
                client.sendall(head + body)
                continue
            head = reply.until_blank_line()
            if head is None:
                return
            first = head.split(b"\r\n", 1)[0].split()
            redirect = first[:1] == [b"REDIRECT"] or (
                len(first) > 1 and first[0].startswith(b"RTSP/") and first[1].startswith(b"3"))
            if redirect:
                self.refused = "The camera tried to redirect the stream; redirects are not followed"
                self._close_socket(upstream)
                return
            body = reply.take(int(_headers(head).get("content-length", "0") or 0))
            if body is None:
                return
            client.sendall(head + body)


class _Capture:
    """A cv2.VideoCapture that closes its relay when released."""

    def __init__(self, cap, relay: StreamRelay | None = None, refused: str = ""):
        self._cap, self._relay, self._refused = cap, relay, refused

    @property
    def refused(self) -> str:
        return self._refused or (self._relay.refused if self._relay else "")

    def isOpened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def read(self):
        return self._cap.read() if self._cap is not None else (False, None)

    def grab(self):
        return self._cap is not None and self._cap.grab()

    def retrieve(self):
        return self._cap.retrieve() if self._cap is not None else (False, None)

    def get(self, prop):
        return self._cap.get(prop) if self._cap is not None else 0.0

    def set(self, prop, value):
        return self._cap is not None and self._cap.set(prop, value)

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
        if self._relay is not None:
            self._relay.close()


def open_capture(source, *, marked: bool = False):
    """cv2.VideoCapture for files and webcams; for network URLs, one that goes through a checked relay.

    ``marked`` is the camera's allow_private_network flag.
    """
    if not (isinstance(source, str) and source.strip().lower().startswith(("rtsp://", "rtsps://", "http://", "https://"))):
        return cv2.VideoCapture(source)
    addresses, message, _ = vetted_stream_addresses(source, allow_private=marked)
    if message:
        return _Capture(None, refused=message)
    if os.environ.get("http_proxy") or os.environ.get("HTTP_PROXY"):
        hosts = [h for h in os.environ.get("no_proxy", os.environ.get("NO_PROXY", "")).split(",") if h]
        if "127.0.0.1" not in hosts:
            os.environ["no_proxy"] = ",".join([*hosts, "127.0.0.1"])
    relay = StreamRelay(source.strip(), addresses)
    return _Capture(cv2.VideoCapture(relay.url, cv2.CAP_FFMPEG), relay)
