"""Recorded code hashes must not depend on whether a file was checked out with CRLF or LF (NEW-12)."""
import hashlib

from traffic_conflict.utils.hashing import sha256_code_file


def test_same_hash_for_crlf_and_lf_checkouts(tmp_path):
    text = "a = 1\nb = 2\n"
    lf = tmp_path / "lf.py"; lf.write_bytes(text.encode())
    crlf = tmp_path / "crlf.py"; crlf.write_bytes(text.replace("\n", "\r\n").encode())
    assert sha256_code_file(lf) == sha256_code_file(crlf) == hashlib.sha256(text.encode()).hexdigest()


def test_a_real_change_still_changes_the_hash(tmp_path):
    a = tmp_path / "a.py"; a.write_bytes(b"x = 1\n")
    b = tmp_path / "b.py"; b.write_bytes(b"x = 2\n")
    assert sha256_code_file(a) != sha256_code_file(b)
