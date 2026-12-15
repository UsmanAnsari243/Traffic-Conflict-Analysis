"""SEC-1: what OpenCV may reach when it opens a network stream. Real sockets and the real decoder."""

import base64
import datetime
import os
import shutil
import socket
import ssl
import struct
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest

from traffic_conflict.server import security, stream_relay


@pytest.fixture
def owner(monkeypatch):
    monkeypatch.setenv("TCA_ALLOW_PRIVATE_CAMERAS", "1")
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("v") / "c.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    rng = np.random.default_rng(0)
    for _ in range(20):
        out.write(rng.integers(0, 255, (48, 64, 3), np.uint8))
    out.release()
    return path.read_bytes()


def serve(handle):
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            hits.append((self.path, self.headers.get("Host")))
            status, headers, body = handle(self.path)
            self.send_response(status)
            for name, value in {**headers, "Content-Length": str(len(body))}.items():
                self.send_header(name, value)
            self.end_headers()
            try:
                self.wfile.write(body)
            except OSError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server.server_address[1], hits


def frames(url):
    cap = stream_relay.open_capture(url, marked=True)
    count = 0
    while cap.isOpened() and count < 5 and cap.read()[0]:
        count += 1
    cap.release()
    return count


def test_a_legitimate_stream_plays_and_keeps_its_host_header(owner, clip):
    port, hits = serve(lambda p: (200, {"Content-Type": "video/x-msvideo"}, clip))
    assert frames(f"http://localhost:{port}/c.avi") == 5
    assert hits[0] == ("/c.avi", f"localhost:{port}")


def test_an_http_mjpeg_camera_plays(owner):
    jpeg = cv2.imencode(".jpg", np.random.default_rng(2).integers(0, 255, (48, 64, 3), np.uint8))[1].tobytes()
    part = b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n" % (len(jpeg), jpeg)
    port, _ = serve(lambda p: (200, {"Content-Type": "multipart/x-mixed-replace; boundary=frame"}, part * 30))
    assert frames(f"http://127.0.0.1:{port}/video") == 5


def test_a_camera_password_still_works(owner, clip):
    wanted = "Basic " + base64.b64encode(b"user:secret").decode()
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            seen.append(self.headers.get("Authorization"))
            ok = seen[-1] == wanted
            body = clip if ok else b"login required"
            self.send_response(200 if ok else 401)
            if not ok:
                self.send_header("WWW-Authenticate", 'Basic realm="cam"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except OSError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    assert frames(f"http://user:secret@127.0.0.1:{server.server_address[1]}/c.avi") == 5


def test_a_system_proxy_does_not_capture_the_relay(owner, clip, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    port, _ = serve(lambda p: (200, {"Content-Type": "video/x-msvideo"}, clip))
    assert frames(f"http://127.0.0.1:{port}/c.avi") == 5


@pytest.fixture(scope="module")
def self_signed(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tls")
    cert_path = folder / "cert.pem"
    key_path = folder / "key.pem"

    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "camera")])
        now = datetime.datetime.now(datetime.timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(issuer)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(days=1))
            .sign(key, hashes.SHA256())
        )
        key_path.write_bytes(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.TraditionalOpenSSL,
                serialization.NoEncryption(),
            )
        )
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    except ImportError:
        candidates: list[str] = []
        which_ssl = shutil.which("openssl")
        if which_ssl:
            candidates.append(which_ssl)
        if os.name == "nt":
            for extra in (
                r"C:\Program Files\Git\mingw64\bin\openssl.exe",
                r"C:\Program Files\Git\usr\bin\openssl.exe",
                r"C:\msys64\ucrt64\bin\openssl.exe",
                r"C:\msys64\mingw64\bin\openssl.exe",
                r"C:\Program Files\OpenSSL-Win64\bin\openssl.exe",
            ):
                if Path(extra).is_file() and extra not in candidates:
                    candidates.append(extra)
        if not candidates:
            pytest.skip("openssl is not installed")

        generated = False
        for exe in candidates:
            base_env = dict(os.environ)
            base_env["MSYS_NO_PATHCONV"] = "1"
            clean_env = {k: v for k, v in base_env.items() if k.upper() != "OPENSSL_CONF"}
            for env in (clean_env, base_env):
                proc = subprocess.run(
                    [
                        exe, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                        "-subj", "/CN=camera", "-keyout", str(key_path), "-out", str(cert_path),
                    ],
                    check=False,
                    capture_output=True,
                    env=env,
                )
                if proc.returncode == 0 and cert_path.is_file() and key_path.is_file():
                    generated = True
                    break
            if generated:
                break
        if not generated:
            pytest.skip("no working openssl binary available to generate self-signed certificate")

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert_path, key_path)
    return context


def test_https_accepts_a_lan_camera_certificate_but_verifies_public_ones(owner, clip, self_signed, monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(clip)))
            self.end_headers()
            try:
                self.wfile.write(clip)
            except OSError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.socket = self_signed.wrap_socket(server.socket, server_side=True)
    server.handle_error = lambda *a: None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"https://127.0.0.1:{server.server_address[1]}/c.avi"
    assert frames(url) == 5
    monkeypatch.setattr(stream_relay, "classify_address", lambda a: "public")     # judge the same certificate as public
    assert frames(url) == 0


def test_a_redirect_is_not_followed(owner, clip):
    target, reached = serve(lambda p: (200, {"Content-Type": "video/x-msvideo"}, clip))
    front, _ = serve(lambda p: (302, {"Location": f"http://127.0.0.1:{target}/x.avi"}, b""))
    assert frames(f"http://127.0.0.1:{front}/go.avi") == 0 and reached == []


def test_http_redirect_with_video_signature_is_still_refused(owner, clip):
    target_hits = []
    tcp_connections = []

    class _TargetHandler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            target_hits.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "video/x-msvideo")
            self.send_header("Content-Length", str(len(clip)))
            self.end_headers()
            try:
                self.wfile.write(clip)
            except OSError:
                pass

    class _CountingServer(ThreadingHTTPServer):
        def get_request(self):
            conn, addr = super().get_request()
            tcp_connections.append(addr)
            return conn, addr

    target_srv = _CountingServer(("127.0.0.1", 0), _TargetHandler)
    threading.Thread(target=target_srv.serve_forever, daemon=True).start()
    target_port = target_srv.server_address[1]

    video_sig = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64
    assert stream_relay._looks_like_video(video_sig)
    front_port, front_hits = serve(
        lambda p: (302, {"Location": f"http://127.0.0.1:{target_port}/stream"}, video_sig)
    )

    cap = stream_relay.open_capture(f"http://127.0.0.1:{front_port}/go.mp4", marked=True)
    try:
        assert front_hits
        assert not cap.isOpened()
        assert cap.refused == "The camera tried to redirect the stream; redirects are not followed"
        assert tcp_connections == [] and target_hits == []
    finally:
        cap.release()
        target_srv.shutdown()
        target_srv.server_close()


@pytest.mark.parametrize("content_type", ["application/vnd.apple.mpegurl", "video/mp4", "multipart/x-mixed-replace", "image/jpeg"])
def test_a_playlist_cannot_send_the_decoder_elsewhere(owner, content_type):
    target, reached = serve(lambda p: (200, {}, b"x"))
    body = f"#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXTINF:10,\nhttp://127.0.0.1:{target}/s.ts\n#EXT-X-ENDLIST\n".encode()
    front, _ = serve(lambda p: (200, {"Content-Type": content_type}, body))
    assert frames(f"http://127.0.0.1:{front}/list.m3u8") == 0 and reached == []


def test_the_connection_goes_to_the_checked_address_even_if_the_name_changes(owner, clip, monkeypatch):
    port, hits = serve(lambda p: (200, {"Content-Type": "video/x-msvideo"}, clip))
    answers = iter(["127.0.0.1"])
    real = socket.getaddrinfo

    def rebinding(host, *a, **k):
        if host == "camera.test":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (next(answers, "203.0.113.9"), 0))]
        return real(host, *a, **k)

    monkeypatch.setattr(security.socket, "getaddrinfo", rebinding)
    assert frames(f"http://camera.test:{port}/c.avi") == 5 and hits


def rtsp_server(reply):
    listener = socket.create_server(("127.0.0.1", 0))

    def run():
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            with conn:
                try:
                    conn.recv(4096)
                    conn.sendall(reply)
                    conn.settimeout(2)
                    conn.recv(4096)
                except OSError:
                    pass

    threading.Thread(target=run, daemon=True).start()
    return listener.getsockname()[1], listener


def jpeg_scan(width=64, height=48):
    """The entropy-coded part of a baseline 4:2:0 JPEG, which is what RFC 2435 type 1 carries."""
    image = np.random.default_rng(1).integers(0, 255, (height, width, 3), np.uint8)
    data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
    start = data.index(b"\xff\xda")
    return data[start + 2 + int.from_bytes(data[start + 2:start + 4], "big"):-2]


def rtsp_camera(listener, scan):
    """A minimal RTSP 1.0 camera sending MJPEG interleaved on the control connection (RFC 2326 10.12, RFC 2435)."""
    conn, _ = listener.accept()
    conn.settimeout(10)
    buf = b""
    with conn:
        try:
            while True:
                while b"\r\n\r\n" not in buf:
                    data = conn.recv(4096)
                    if not data:
                        return
                    buf += data
                head, buf = buf.split(b"\r\n\r\n", 1)
                lines = head.decode("latin-1").lstrip().split("\r\n")
                method = lines[0].split()[0]
                seq = next(ln.split(":", 1)[1].strip() for ln in lines if ln.lower().startswith("cseq"))
                extra, body = "", b""
                if method == "DESCRIBE":
                    body = (b"v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=t\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\n"
                            b"m=video 0 RTP/AVP 26\r\na=control:trackID=0\r\n")
                    extra = f"Content-Type: application/sdp\r\nContent-Base: {lines[0].split()[1]}/\r\n"
                elif method == "SETUP":
                    extra = "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\nSession: 1\r\n"
                elif method == "OPTIONS":
                    extra = "Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n"
                conn.sendall(f"RTSP/1.0 200 OK\r\nCSeq: {seq}\r\n{extra}Content-Length: {len(body)}\r\n\r\n".encode() + body)
                if method == "PLAY":
                    for n in range(30):
                        packet = (struct.pack("!BBHII", 0x80, 0x80 | 26, n, n * 9000, 7)
                                  + struct.pack("!BBHBBBB", 0, 0, 0, 1, 75, 8, 6) + scan)
                        conn.sendall(b"$\x00" + struct.pack("!H", len(packet)) + packet)
                elif method == "TEARDOWN":
                    return
        except OSError:
            return


def test_a_real_rtsp_session_plays_through_the_relay(owner):
    listener = socket.create_server(("127.0.0.1", 0))
    threading.Thread(target=rtsp_camera, args=(listener, jpeg_scan()), daemon=True).start()
    assert frames(f"rtsp://127.0.0.1:{listener.getsockname()[1]}/live") == 5
    listener.close()


def test_an_rtsp_redirect_is_not_followed(owner):
    second = socket.create_server(("127.0.0.1", 0))
    second.settimeout(3)
    port, first = rtsp_server(f"RTSP/1.0 302 Found\r\nCSeq: 1\r\nLocation: rtsp://127.0.0.1:{second.getsockname()[1]}/x\r\n\r\n".encode())
    assert frames(f"rtsp://127.0.0.1:{port}/s") == 0
    with pytest.raises(socket.timeout):
        second.accept()
    first.close()
    second.close()


def test_an_rtsp_redirect_method_is_refused(owner):
    second = socket.create_server(("127.0.0.1", 0))
    port, first = rtsp_server(
        f"REDIRECT rtsp://127.0.0.1:{second.getsockname()[1]}/x RTSP/1.0\r\nCSeq: 1\r\n"
        f"Location: rtsp://127.0.0.1:{second.getsockname()[1]}/x\r\n\r\n".encode()
    )
    relay = stream_relay.StreamRelay(f"rtsp://127.0.0.1:{port}/s", ["127.0.0.1"])
    try:
        parsed = stream_relay.urllib.parse.urlparse(relay.url)
        with socket.create_connection((parsed.hostname, parsed.port), timeout=3) as client:
            client.sendall(f"OPTIONS rtsp://127.0.0.1:{port}/s RTSP/1.0\r\nCSeq: 1\r\n\r\n".encode())
            try:
                received = client.recv(4096)
            except ConnectionResetError:
                received = b""
        assert received == b""
        assert relay.refused == "The camera tried to redirect the stream; redirects are not followed"
    finally:
        relay.close()
        first.close()
        second.close()


def test_a_refused_address_is_never_connected(monkeypatch):
    monkeypatch.delenv("TCA_ALLOW_PRIVATE_CAMERAS", raising=False)
    port, hits = serve(lambda p: (200, {}, b""))
    cap = stream_relay.open_capture(f"http://127.0.0.1:{port}/a", marked=True)
    assert not cap.isOpened() and "Blocked loopback" in cap.refused and hits == []
