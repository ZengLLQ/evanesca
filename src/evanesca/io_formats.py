"""Lossless CSV and JSON serialization with schema validation for assay telemetry."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .binding_models import InjectionStep, SensorgramTrace
from .constants import IOFormatError


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy scalars/arrays and NaN/Inf safely for JSON export."""
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not np.isfinite(f) else f
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return obj


def write_json_report(path: Path | str, payload: dict[str, Any]) -> Path:
    """Write a deterministic, sorted JSON telemetry report to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean = _to_json_safe(payload)
    out_path.write_text(json.dumps(clean, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return out_path


def read_json_report(path: Path | str) -> dict[str, Any]:
    """Read and validate a JSON report dictionary from disk."""
    in_path = Path(path)
    if not in_path.is_file():
        raise IOFormatError(f"JSON file not found: {in_path}")
    try:
        data = json.loads(in_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise IOFormatError(f"Malformed JSON in {in_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise IOFormatError(f"Expected top-level JSON object in {in_path}.")
    return data


def export_sensorgrams_csv(path: Path | str, traces: Sequence[SensorgramTrace]) -> Path:
    """Export one or more sensorgram traces in tidy long-format CSV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["label", "conc_m", "time_s", "response_ru", "reference_ru", "injections_json"])
        for tr in traces:
            inj_json = json.dumps(
                [[s.conc_m, s.t_start_s, s.t_end_s] for s in tr.injections],
                separators=(",", ":"),
            )
            has_ref = tr.reference_ru is not None
            for i in range(len(tr.times_s)):
                ref_val = (
                    f"{float(tr.reference_ru[i]):.8f}"
                    if (has_ref and tr.reference_ru is not None)
                    else ""
                )
                writer.writerow(
                    [
                        tr.label,
                        f"{tr.concentration_m:.12e}",
                        f"{float(tr.times_s[i]):.6f}",
                        f"{float(tr.response_ru[i]):.8f}",
                        ref_val,
                        inj_json if i == 0 else "",
                    ]
                )
    return out_path


def load_sensorgrams_csv(path: Path | str) -> list[SensorgramTrace]:
    """Load sensorgram traces previously written by ``export_sensorgrams_csv``."""
    in_path = Path(path)
    if not in_path.is_file():
        raise IOFormatError(f"CSV file not found: {in_path}")
    required_cols = {"label", "conc_m", "time_s", "response_ru"}
    grouped: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    with in_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or not required_cols.issubset(set(reader.fieldnames)):
            raise IOFormatError(f"CSV missing required columns {sorted(required_cols)}.")
        for row_num, row in enumerate(reader, start=2):
            lbl = row["label"].strip()
            if lbl not in grouped:
                order.append(lbl)
                grouped[lbl] = {"conc": float(row["conc_m"]), "t": [], "r": [], "ref": [], "inj": None}
            try:
                t_val = float(row["time_s"])
                r_val = float(row["response_ru"])
            except ValueError as exc:
                raise IOFormatError(f"Invalid float on row {row_num}: {exc}") from exc
            if not (np.isfinite(t_val) and np.isfinite(r_val)):
                raise IOFormatError(f"Non-finite value on row {row_num}.")
            grouped[lbl]["t"].append(t_val)
            grouped[lbl]["r"].append(r_val)
            ref_raw = (row.get("reference_ru") or "").strip()
            if ref_raw:
                grouped[lbl]["ref"].append(float(ref_raw))
            inj_raw = (row.get("injections_json") or "").strip()
            if inj_raw:
                parsed = json.loads(inj_raw)
                grouped[lbl]["inj"] = tuple(InjectionStep(float(c), float(a), float(b)) for c, a, b in parsed)

    traces: list[SensorgramTrace] = []
    for lbl in order:
        g = grouped[lbl]
        t_arr = np.asarray(g["t"], dtype=np.float64)
        r_arr = np.asarray(g["r"], dtype=np.float64)
        ref_arr = np.asarray(g["ref"], dtype=np.float64) if len(g["ref"]) == len(t_arr) else None
        inj = (
            g["inj"]
            if g["inj"] is not None
            else (InjectionStep(g["conc"], float(t_arr[0]), float(t_arr[-1])),)
        )
        traces.append(
            SensorgramTrace(
                label=lbl,
                times_s=t_arr,
                response_ru=r_arr,
                injections=inj,
                concentration_m=g["conc"],
                reference_ru=ref_arr,
            )
        )
    return traces


def export_itc_csv(
    path: Path | str,
    molar_ratio: np.ndarray,
    heat_per_mol_j: np.ndarray,
    injection_volumes_l: np.ndarray,
) -> Path:
    """Export integrated ITC injection heats to CSV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["injection", "molar_ratio", "heat_j_mol", "volume_ul"])
        for i, (mr, qj, vl) in enumerate(zip(molar_ratio, heat_per_mol_j, injection_volumes_l), start=1):
            w.writerow([i, f"{float(mr):.6f}", f"{float(qj):.4f}", f"{float(vl) * 1e6:.4f}"])
    return out_path
