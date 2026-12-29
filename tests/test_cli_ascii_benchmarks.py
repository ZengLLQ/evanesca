"""Integration tests for benchmarks, all 9 CLI subcommands, and 7-bit ASCII purity."""

from __future__ import annotations

from pathlib import Path

import pytest

from evanesca.benchmarks import format_benchmark_table, run_all_benchmarks
from evanesca.cli import main as cli_main
from evanesca.io_formats import read_json_report


def test_all_12_benchmarks_pass() -> None:
    items = run_all_benchmarks()
    assert len(items) == 12
    failures = [it for it in items if not it.passed]
    assert not failures, f"Failed benchmarks: {failures}"
    table = format_benchmark_table(items)
    assert all(ord(c) < 128 for c in table)


@pytest.mark.parametrize(
    "args",
    [
        ["optics", "--points", "100"],
        ["microfluidics", "--nx", "16", "--ny", "12", "--t-end", "10"],
        ["fit", "--mechanism", "langmuir_1to1", "--no-profile", "--seed", "3"],
        ["itc", "--mode", "single_site", "--seed", "3"],
        ["itc", "--mode", "competitive", "--seed", "3"],
        ["dsf", "--mode", "brandts_lin", "--seed", "3"],
        ["pkpd", "--seed", "3"],
        ["design", "--assay", "spr", "--seed", "3"],
        ["campaign", "--seed", "3"],
        ["benchmark"],
    ],
)
def test_cli_subcommands_exit_zero_strict_ascii(
    args: list[str],
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    json_out = tmp_path / f"{args[0]}.json"
    code = cli_main([*args, "--json-out", str(json_out)])
    assert code == 0
    captured = capsys.readouterr()
    assert len(captured.out) > 40
    assert all(ord(c) < 128 for c in captured.out)
    payload = read_json_report(json_out)
    assert len(payload) >= 1
