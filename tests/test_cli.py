import json
from pathlib import Path

import pytest

from airline_rm.cli import main


def test_bench_writes_valid_json_and_the_same_table_twice(tmp_path: Path) -> None:
    for name in ("a", "b"):
        assert main(["bench", "s1", "--departures", "20", "--out", str(tmp_path / name)]) == 0
    assert (tmp_path / "a/s1.md").read_bytes() == (tmp_path / "b/s1.md").read_bytes()
    report = json.loads((tmp_path / "a/s1.json").read_text())
    assert len(report["rows"]) == 5 * 7
    assert report["departures"] == 20


@pytest.mark.parametrize(("name", "rows"), [("s3", 3 * 6), ("forecast", 5 * 3)])
def test_other_experiments_run(tmp_path: Path, name: str, rows: int) -> None:
    assert main(["bench", name, "--departures", "10", "--out", str(tmp_path)]) == 0
    assert len(json.loads((tmp_path / f"{name}.json").read_text())["rows"]) == rows
