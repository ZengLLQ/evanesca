"""Unit tests for physical constants, unit conversions, exceptions, and CSV/JSON I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from evanesca.binding_models import build_mck_injections, simulate_langmuir_1to1_analytical
from evanesca.binding_models import SensorgramTrace
from evanesca.constants import (
    BiophysicalConditions,
    IOFormatError,
    ValidationError,
    celsius_to_kelvin,
    dg_to_kd,
    format_concentration,
    format_duration,
    j_to_kcal,
    kcal_to_j,
    kd_to_dg,
    kd_to_pkd,
    kelvin_to_celsius,
    water_viscosity_pa_s,
)
from evanesca.io_formats import (
    export_itc_csv,
    export_sensorgrams_csv,
    load_sensorgrams_csv,
    read_json_report,
    write_json_report,
)


def test_temperature_and_energy_conversions() -> None:
    assert abs(celsius_to_kelvin(25.0) - 298.15) < 1e-12
    assert abs(kelvin_to_celsius(298.15) - 25.0) < 1e-12
    assert abs(j_to_kcal(kcal_to_j(-9.5)) - (-9.5)) < 1e-12
    kd = 1.0e-9
    dg = kd_to_dg(kd, 298.15)
    assert abs(dg_to_kd(dg, 298.15) - kd) / kd < 1e-10
    assert abs(kd_to_pkd(kd) - 9.0) < 1e-12


def test_formatting_and_viscosity_bounds() -> None:
    assert "nM" in format_concentration(2.5e-8)
    assert "pM" in format_concentration(5e-12)
    assert "uM" in format_concentration(3e-6)
    assert "min" in format_duration(180.0)
    assert "h" in format_duration(7200.0)
    eta_25 = water_viscosity_pa_s(298.15)
    assert 8.5e-4 < eta_25 < 9.3e-4


def test_conditions_validation() -> None:
    with pytest.raises(ValidationError):
        BiophysicalConditions(ph=15.0)
    with pytest.raises(ValidationError):
        BiophysicalConditions(temperature_k=-10.0)
    with pytest.raises(ValidationError):
        kd_to_dg(0.0)


def test_json_and_csv_roundtrip(tmp_path: Path) -> None:
    report_path = tmp_path / "nested" / "report.json"
    write_json_report(report_path, {"arr": np.array([1.0, np.nan, 3.0]), "flag": np.bool_(True)})
    loaded = read_json_report(report_path)
    assert loaded["arr"] == [1.0, None, 3.0]
    assert loaded["flag"] is True

    times, steps = build_mck_injections([1e-8, 5e-8], t_assoc_s=40.0, t_dissoc_s=40.0, n_points=50)
    traces = [
        SensorgramTrace(
            f"c{i}",
            times,
            simulate_langmuir_1to1_analytical(times, st, 5e5, 2e-3, 100.0),
            st,
            st[0].conc_m,
            reference_ru=np.zeros_like(times),
        )
        for i, st in enumerate(steps)
    ]
    csv_path = tmp_path / "traces.csv"
    export_sensorgrams_csv(csv_path, traces)
    restored = load_sensorgrams_csv(csv_path)
    assert len(restored) == 2
    assert np.allclose(restored[0].response_ru, traces[0].response_ru, atol=1e-6)
    assert len(restored[1].injections) == 1
    assert restored[1].reference_ru is not None

    itc_csv = tmp_path / "itc.csv"
    export_itc_csv(itc_csv, np.linspace(0.1, 2.0, 5), np.full(5, -30000.0), np.full(5, 2e-6))
    assert itc_csv.is_file()


def test_io_error_paths(tmp_path: Path) -> None:
    with pytest.raises(IOFormatError):
        read_json_report(tmp_path / "missing.json")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(IOFormatError):
        read_json_report(bad_json)
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("col_a,col_b\n1,2\n", encoding="utf-8")
    with pytest.raises(IOFormatError):
        load_sensorgrams_csv(bad_csv)
