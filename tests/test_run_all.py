import run_all


def test_retraining_keeps_every_previous_model(tmp_path, monkeypatch):
    model = tmp_path / "models/risk/gbm.joblib"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"original")
    model.with_suffix(".json").write_text("{}")
    features = tmp_path / "features"
    features.mkdir()
    (features / "scene.parquet").write_bytes(b"")
    stamps = iter(["20260101-000000", "20260101-000001"])
    monkeypatch.setattr(run_all, "ROOT", tmp_path)
    monkeypatch.setattr(run_all, "MODEL", model)
    monkeypatch.setattr(run_all, "FEATURES", features)
    monkeypatch.setattr(run_all.time, "strftime", lambda _fmt: next(stamps))
    monkeypatch.setattr(run_all, "run", lambda *a, **k: True)     # training itself is not run

    run_all.ensure_model(retrain=True)
    assert model.read_bytes() == b"original"
    model.write_bytes(b"retrained")
    run_all.ensure_model(retrain=True)

    kept = {p.name: p.read_bytes() for p in model.parent.glob("*_previous_*.joblib")}
    assert sorted(kept.values()) == [b"original", b"retrained"]
    assert len(list(model.parent.glob("*_previous_*.json"))) == 2
