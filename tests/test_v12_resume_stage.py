import json

import pandas as pd
import pytest

from treasuryshield.v12 import pipeline


@pytest.mark.parametrize("damage", ["missing", "parquet", "json", "schema"])
def test_resume_rebuilds_only_damaged_bundle(tmp_path, monkeypatch, damage):
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "ART", tmp_path)
    calls = []
    files = (("state.json", ("ok",)), ("rows.parquet", ("id",)))

    def rebuild():
        calls.append(True)
        assert not pipeline.completed("part")
        (tmp_path / "state.json").write_text(json.dumps({"ok": True}))
        pd.DataFrame({"id": pd.Series([], dtype="int64")}).to_parquet(tmp_path / "rows.parquet")

    pipeline._resume_stage("part", files, rebuild)
    pipeline._resume_stage("part", files, rebuild)
    assert len(calls) == 1
    if damage == "missing":
        (tmp_path / "rows.parquet").unlink()
    elif damage == "parquet":
        (tmp_path / "rows.parquet").write_bytes(b"broken")
    elif damage == "json":
        (tmp_path / "state.json").write_text("{")
    else:
        (tmp_path / "state.json").write_text("{}")
    assert pipeline._resume_stage("part", files, rebuild)[1].empty
    assert len(calls) == 2 and pipeline.completed("part")


def test_interrupted_rebuild_stays_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "ART", tmp_path)
    files = (("first.json", ("ok",)), ("second.json", ("ok",)))

    def partial():
        (tmp_path / "first.json").write_text('{"ok": true}')
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        pipeline._resume_stage("part", files, partial)
    assert not pipeline.completed("part")

    def finish():
        for name, _ in files:
            (tmp_path / name).write_text('{"ok": true}')

    assert pipeline._resume_stage("part", files, finish) == ({"ok": True}, {"ok": True})
