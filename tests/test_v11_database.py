from concurrent.futures import ThreadPoolExecutor

import duckdb
import pandas as pd
import pytest

from treasuryshield.v11.database import write_database


def test_failed_publication_keeps_original(tmp_path):
    target = tmp_path / "results.duckdb"
    original = {"positions": pd.DataFrame({"id": [12, 17]})}
    write_database(target, original)
    before = target.read_bytes()
    with pytest.raises(duckdb.Error):
        write_database(target, {"positions": original["positions"], "broken": pd.DataFrame()})
    assert target.read_bytes() == before
    assert list(tmp_path.iterdir()) == [target]


def test_concurrent_publication_is_one_complete_snapshot(tmp_path):
    target = tmp_path / "results.duckdb"

    def publish(value):
        frame = pd.DataFrame({"id": [value, value]})
        write_database(target, {"positions": frame, "risk": frame})

    with ThreadPoolExecutor(max_workers=2) as writers:
        list(writers.map(publish, [3, 5]))
    with duckdb.connect(str(target), read_only=True) as conn:
        first = conn.execute("SELECT id FROM positions").fetchall()
        second = conn.execute("SELECT id FROM risk").fetchall()
    assert first == second and first in ([(3,), (3,)], [(5,), (5,)])
    assert list(tmp_path.iterdir()) == [target]
