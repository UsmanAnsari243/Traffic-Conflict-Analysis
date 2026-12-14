"""SEC-1: which camera addresses may be connected to, and who may decide it."""

import socket

import pytest

from traffic_conflict.server import security

SETTING = "TCA_ALLOW_PRIVATE_CAMERAS"


def check(host, flag=False):
    ok, _, code = security.validate_stream_url(f"rtsp://{host}/s", allow_private=flag)
    return ok, code


@pytest.fixture(autouse=True)
def no_setting(monkeypatch):
    monkeypatch.delenv(SETTING, raising=False)


ALWAYS_REFUSED = ["169.254.169.254", "169.254.10.1", "100.100.100.200", "168.63.129.16", "[fd00:ec2::254]",
                  "[::ffff:169.254.169.254]", "[64:ff9b::a9fe:a9fe]", "[2002:a9fe:a9fe::1]", "0.0.0.0", "[::]",
                  "224.0.0.1", "[fe80::1]", "metadata.google.internal"]


@pytest.mark.parametrize("host", ALWAYS_REFUSED)
def test_metadata_and_special_addresses_are_refused_even_with_every_permission(monkeypatch, host):
    monkeypatch.setenv(SETTING, "1")
    assert check(host, flag=True) == (False, 403)


@pytest.mark.parametrize("host", ["192.168.1.50", "10.0.0.5", "100.64.0.1", "[fd12::1]", "[::ffff:10.0.0.5]", "127.0.0.1", "[::1]", "localhost"])
def test_a_request_cannot_authorise_a_private_address_by_itself(host):
    assert check(host, flag=True) == (False, 403)


def test_the_owner_setting_opens_the_lan_and_loopback_also_needs_the_camera_flag(monkeypatch):
    monkeypatch.setenv(SETTING, "1")
    assert check("192.168.1.50")[0] and check("100.64.0.1")[0]
    assert check("127.0.0.1") == (False, 403) and check("127.0.0.1", flag=True)[0]


def test_public_addresses_need_nothing():
    assert check("8.8.8.8")[0]


@pytest.mark.parametrize("failure", [socket.gaierror("no such host"), OSError("resolver down"), UnicodeError("bad label")])
def test_a_name_that_cannot_be_resolved_is_refused(monkeypatch, failure):
    def fail(*a, **k):
        raise failure

    monkeypatch.setattr(security.socket, "getaddrinfo", fail)
    ok, message, code = security.validate_stream_url("rtsp://camera.example/s")
    assert (ok, code) == (False, 400) and "resolve" in message


@pytest.mark.parametrize("url", ["http://[bad/x", "rtsp://host:99999/s", "rtsp:///s", "file:///etc/passwd"])
def test_malformed_urls_are_refused_not_raised(url):
    ok, _, code = security.validate_stream_url(url)
    assert ok is False and code == 400


def test_one_bad_address_among_several_refuses_the_name(monkeypatch):
    answers = [(2, 1, 6, "", ("8.8.8.8", 0)), (2, 1, 6, "", ("169.254.169.254", 0))]
    monkeypatch.setattr(security.socket, "getaddrinfo", lambda *a, **k: answers)
    assert check("two.example") == (False, 403)
