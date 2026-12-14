"""N-H-24: the Studio loads nothing from another origin, and its font is shipped with its licence."""

import hashlib
import re
from pathlib import Path

from traffic_conflict.server.api_server import _CSP

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
FONT = FRONTEND / "assets" / "fonts" / "Montserrat-wght.ttf"


def test_policy_names_no_external_origin():
    assert "http" not in _CSP


def test_pages_and_styles_load_nothing_from_outside():
    files = [FRONTEND / "index.html", *(FRONTEND / "assets" / "css").glob("*.css")]
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"""(?:href|src)=["']https?://|url\(\s*["']?https?://|@import\s+["']https?://""", text), path


def test_font_is_the_downloaded_file_and_carries_its_licence():
    assert hashlib.sha256(FONT.read_bytes()).hexdigest().startswith("0f7b311b2f3279e4")
    assert "SIL Open Font License" in (FONT.parent / "OFL.txt").read_text(encoding="utf-8")
    css = (FRONTEND / "assets" / "css" / "app.css").read_text(encoding="utf-8")
    assert 'url("../fonts/Montserrat-wght.ttf")' in css
