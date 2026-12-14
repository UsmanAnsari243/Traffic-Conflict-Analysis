"""S-4: the Studio and plain API clients work; other pages, including other ports on this machine, do not."""

import pytest

from tests.test_reaudit_fixes import _handler
from traffic_conflict.server import security

HOST = {"Host": "localhost:8000"}
OTHER_PORT = {**HOST, "Origin": "http://localhost:3000", "Sec-Fetch-Site": "same-site"}


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    monkeypatch.delenv("TCA_CORS_ORIGINS", raising=False)
    monkeypatch.delenv("TCA_ALLOWED_HOSTS", raising=False)


@pytest.mark.parametrize("headers", [
    {**HOST, "Origin": "http://localhost:8000", "Sec-Fetch-Site": "same-origin"},   # the Studio
    {**HOST, "Origin": "http://localhost:8000"},                                    # a browser without fetch metadata
    {"Host": "127.0.0.1:8000"},                                                     # curl or a script
])
def test_legitimate_camera_registration_is_accepted(headers):
    handler = _handler(headers)
    handler.do_POST()
    assert handler.sent == [200]


@pytest.mark.parametrize("headers", [
    OTHER_PORT,
    {**HOST, "Origin": "http://127.0.0.1:3000"},
    {**HOST, "Sec-Fetch-Site": "same-site"},
])
def test_a_page_on_another_local_port_cannot_change_anything(headers):
    handler = _handler(headers)
    handler.do_POST()
    assert handler.sent == [403]


def test_a_page_on_another_local_port_cannot_start_a_stream():
    handler = _handler({**HOST, "Sec-Fetch-Site": "same-site"}, path="/api/live-stream")
    handler.do_GET()
    assert handler.sent == [403]


def test_another_local_port_gets_no_cors_permission_unless_configured(monkeypatch):
    assert security.allowed_cors_origin("http://localhost:3000") is None
    monkeypatch.setenv("TCA_CORS_ORIGINS", "http://localhost:3000")
    assert security.allowed_cors_origin("http://localhost:3000") == "http://localhost:3000"
    handler = _handler(OTHER_PORT)
    handler.do_POST()
    assert handler.sent == [200]
