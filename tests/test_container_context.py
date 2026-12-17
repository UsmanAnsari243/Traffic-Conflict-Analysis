"""N-F-2: local state, secrets, outputs and model weights are not copied into the image."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUST_EXCLUDE = ["models/**", "outputs/**", ".claude/", ".venv*/", "data/backups/", "PHASE6/", "AUDIT_WORK/",
                "**/.env", "**/*.sqlite", "data/raw/videos/"]


def test_bulk_and_private_paths_are_excluded():
    lines = [l.strip() for l in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()]
    assert [p for p in MUST_EXCLUDE if p not in lines] == []
    for kept in ("!models/risk/gbm.json", "!models/**/.gitkeep", "!outputs/**/.gitkeep"):
        assert lines.index(kept) > lines.index(kept[1:].split("/")[0] + "/**"), kept


def test_weights_reach_the_container_by_a_mount():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "\n      - ./models:/app/models\n" in compose.replace("\r\n", "\n")
