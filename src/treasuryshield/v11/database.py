"""Publish a complete v1.1 diagnostic database in a single filesystem operation."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd


def write_database(target: Path, tables: dict[str, pd.DataFrame]) -> None:
    # A private directory on the target filesystem also owns any DuckDB sidecars.
    with TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as directory:
        staged = Path(directory) / target.name
        with duckdb.connect(str(staged)) as connection:
            for name, frame in tables.items():
                identifier = '"' + name.replace('"', '""') + '"'
                connection.register("input_frame", frame)
                connection.execute(f"CREATE TABLE {identifier} AS SELECT * FROM input_frame")
                connection.unregister("input_frame")
        with duckdb.connect(str(staged), read_only=True) as check:
            for name, frame in tables.items():
                identifier = '"' + name.replace('"', '""') + '"'
                count = check.execute(f"SELECT COUNT(*) FROM {identifier}").fetchone()[0]
                if count != len(frame):
                    raise ValueError(f"Unexpected row count for {name!r}: {count}")
        os.replace(staged, target)
