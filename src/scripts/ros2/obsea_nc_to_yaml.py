"""
Converts OBSEA seabed observatory ADCP NetCDF (.nc) current velocity profiles
into a full-detail CSV archive and a simplified YAML sequence for simulation playback.

Supports both NetCDF layouts produced by OBSEA / ERDDAP:
  1. Flattened TimeSeriesProfile (`obs` / `row` 1D dimension where `time` and `depth`
     are 1D vectors of length N_obs, repeating each timestamp across all depth bins).
  2. Gridded `(time, depth)` 2D/3D arrays where `time` has length N_t and `depth` has
     length N_z.

Maps ENU velocities (UCUR, VCUR, ZCUR) 1:1 to Isaac Sim world (vx, vy, vz) in m/s
at a fixed target depth bin.

Usage:
    python src/scripts/hydrodynamics/obsea_nc_to_yaml.py path/to/obsea_awac.nc \
        --depth 19.0 --step-duration 2.0 --out-name obsea_30min_19m
"""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = next((p for p in SCRIPT_PATH.parents if (p / "src").is_dir()), Path.cwd())
DEFAULT_EXPERIMENTS_DIR = PROJECT_ROOT / "src" / "experiments" / "currents"

VALID_QC_FLAGS = {1, 2}  # OceanSITES / SeaDataNet: 1 = Good, 2 = Probably good


def _read_netcdf_variables(nc_path: Path) -> Dict[str, np.ndarray]:
    """Loads OBSEA TimeSeriesProfile variables using netCDF4 or xarray."""
    var_names = (
        "time",
        "depth",
        "UCUR",
        "VCUR",
        "ZCUR",
        "CSPD",
        "CDIR",
        "UCUR_QC",
        "VCUR_QC",
        "ZCUR_QC",
        "CSPD_QC",
        "CDIR_QC",
    )
    data: Dict[str, np.ndarray] = {}

    try:
        import netCDF4 as nc

        with nc.Dataset(nc_path, mode="r") as ds:
            for name in var_names:
                if name not in ds.variables:
                    continue
                raw = ds.variables[name][:]
                if np.ma.isMaskedArray(raw):
                    fill = np.nan if np.issubdtype(raw.dtype, np.floating) else -1
                    data[name] = np.ma.filled(raw, fill)
                else:
                    data[name] = np.asarray(raw)
        return data
    except ImportError:
        import xarray as xr

        with xr.open_dataset(nc_path, decode_times=False) as ds:
            for name in var_names:
                if name in ds.variables:
                    data[name] = np.asarray(ds[name].values)
        return data


def _is_valid_sample(
    val: float, qc_val: Optional[float], enforce_qc: bool
) -> bool:
    if not np.isfinite(val) or abs(val) > 20.0:
        return False
    if enforce_qc and qc_val is not None and np.isfinite(qc_val):
        if int(round(float(qc_val))) not in VALID_QC_FLAGS:
            return False
    return True


def _extract_1d_slice_at_depth(
    raw: Dict[str, np.ndarray],
    target_depth_m: float,
    depth_tol_m: float = 0.25,
) -> Tuple[float, np.ndarray, Dict[str, np.ndarray]]:
    """
    Normalizes either a flattened 1D `obs` table or a gridded 2D `(time, depth)` dataset
    into 1D time-ordered arrays at the single depth bin closest to `target_depth_m`.
    """
    times_raw = np.asarray(raw["time"], dtype=np.float64).reshape(-1)
    depths_raw = np.asarray(raw["depth"], dtype=np.float64)
    ucur_squeezed = np.squeeze(np.asarray(raw["UCUR"]))

    # Case A: Flattened 1D observation table (ERDDAP TimeSeriesProfile: time, depth, UCUR all 1D of length N_obs)
    if ucur_squeezed.ndim == 1 and depths_raw.reshape(-1).shape[0] == times_raw.shape[0]:
        depths_1d = depths_raw.reshape(-1)
        finite_depths = depths_1d[np.isfinite(depths_1d)]
        unique_depths = np.unique(np.round(finite_depths, 3))
        if unique_depths.size == 0:
            raise ValueError("No finite depth values found in 'depth' variable.")

        selected_depth_m = float(unique_depths[np.argmin(np.abs(unique_depths - target_depth_m))])
        mask = np.isfinite(depths_1d) & (np.abs(depths_1d - selected_depth_m) <= depth_tol_m)
        indices = np.flatnonzero(mask)

        # Ensure chronological order
        order = np.argsort(times_raw[indices], kind="stable")
        indices = indices[order]

        sliced: Dict[str, np.ndarray] = {}
        for key, arr in raw.items():
            if key in ("time", "depth"):
                continue
            flat = np.asarray(arr).reshape(-1)
            if flat.shape[0] == times_raw.shape[0]:
                sliced[key] = flat[indices]

        print(
            f"[INFO] Detected flattened TimeSeriesProfile ({times_raw.shape[0]} obs across "
            f"{unique_depths.size} depth bins).",
            flush=True,
        )
        print(
            f"[INFO] Available depth bins (m): {unique_depths.tolist()}",
            flush=True,
        )
        print(
            f"[INFO] Requested depth {target_depth_m:.2f} m -> selected {selected_depth_m:.2f} m "
            f"({indices.size} profile timestamps)",
            flush=True,
        )
        return selected_depth_m, times_raw[indices], sliced

    # Case B: Gridded 2D/3D arrays (time, depth)
    n_times = times_raw.shape[0]
    if depths_raw.ndim == 1:
        depth_axis = depths_raw
    else:
        squeezed_d = np.squeeze(depths_raw)
        depth_axis = squeezed_d[0] if squeezed_d.shape[0] == n_times else squeezed_d[:, 0]

    unique_depths = np.round(depth_axis[np.isfinite(depth_axis)], 3)
    depth_idx = int(np.nanargmin(np.abs(depth_axis - target_depth_m)))
    selected_depth_m = float(depth_axis[depth_idx])

    sliced = {}
    for key, arr in raw.items():
        if key in ("time", "depth"):
            continue
        sq = np.squeeze(np.asarray(arr))
        if sq.ndim == 1 and sq.shape[0] == n_times:
            sliced[key] = sq
        elif sq.ndim == 2:
            if sq.shape[0] == n_times:
                sliced[key] = sq[:, depth_idx]
            elif sq.shape[1] == n_times:
                sliced[key] = sq[depth_idx, :]

    print(
        f"[INFO] Detected gridded TimeSeriesProfile ({n_times} timestamps x {depth_axis.shape[0]} bins).",
        flush=True,
    )
    print(
        f"[INFO] Available depth bins (m): {unique_depths.tolist()}",
        flush=True,
    )
    print(
        f"[INFO] Requested depth {target_depth_m:.2f} m -> selected bin #{depth_idx} ({selected_depth_m:.2f} m)",
        flush=True,
    )
    return selected_depth_m, times_raw, sliced


def convert_obsea_nc(
    nc_path: Path,
    target_depth_m: float,
    step_duration_s: float = 5.0,
    publish_hz: float = 10.0,
    topic: str = "/ocean_current",
    enforce_qc: bool = True,
    max_samples: Optional[int] = None,
    out_dir: Path = DEFAULT_EXPERIMENTS_DIR,
    out_name: Optional[str] = None,
) -> Tuple[Path, Path]:
    """Processes an OBSEA .nc file at a fixed depth into a CSV and a YAML playback file."""
    if not nc_path.is_file():
        raise FileNotFoundError(f"NetCDF file not found: {nc_path}")
    if step_duration_s <= 0.0:
        raise ValueError("'step_duration_s' must be > 0.")

    raw = _read_netcdf_variables(nc_path)
    for req in ("time", "depth", "UCUR", "VCUR"):
        if req not in raw:
            raise KeyError(f"Required variable '{req}' missing from {nc_path.name}.")

    selected_depth_m, times_s, sliced = _extract_1d_slice_at_depth(raw, target_depth_m)
    n_steps = times_s.shape[0]

    ucur = sliced["UCUR"].astype(np.float64)
    vcur = sliced["VCUR"].astype(np.float64)
    zcur = sliced["ZCUR"].astype(np.float64) if "ZCUR" in sliced else np.zeros(n_steps, dtype=np.float64)
    cspd = sliced["CSPD"].astype(np.float64) if "CSPD" in sliced else np.hypot(ucur, vcur)
    cdir = (
        sliced["CDIR"].astype(np.float64)
        if "CDIR" in sliced
        else np.degrees(np.arctan2(ucur, vcur)) % 360.0
    )

    ucur_qc = sliced.get("UCUR_QC")
    vcur_qc = sliced.get("VCUR_QC")
    zcur_qc = sliced.get("ZCUR_QC")

    rows: List[Dict[str, Any]] = []
    yaml_currents: List[Dict[str, Any]] = []

    for idx in range(n_steps):
        u_val = float(ucur[idx])
        v_val = float(vcur[idx])
        u_qc_val = float(ucur_qc[idx]) if ucur_qc is not None else None
        v_qc_val = float(vcur_qc[idx]) if vcur_qc is not None else None

        if not _is_valid_sample(u_val, u_qc_val, enforce_qc):
            continue
        if not _is_valid_sample(v_val, v_qc_val, enforce_qc):
            continue

        z_raw = float(zcur[idx])
        z_qc_val = float(zcur_qc[idx]) if zcur_qc is not None else None
        z_val = z_raw if _is_valid_sample(z_raw, z_qc_val, enforce_qc) else 0.0

        epoch_s = float(times_s[idx])
        iso_utc = datetime.fromtimestamp(epoch_s, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        rows.append(
            {
                "timestamp_utc": iso_utc,
                "epoch_s": round(epoch_s, 3),
                "depth_m": round(selected_depth_m, 3),
                "vx_east_ms": round(u_val, 5),
                "vy_north_ms": round(v_val, 5),
                "vz_up_ms": round(z_val, 5),
                "cspd_ms": round(float(cspd[idx]), 5) if np.isfinite(cspd[idx]) else "",
                "cdir_deg": round(float(cdir[idx]), 2) if np.isfinite(cdir[idx]) else "",
                "ucur_qc": int(round(u_qc_val)) if (u_qc_val is not None and np.isfinite(u_qc_val)) else "",
                "vcur_qc": int(round(v_qc_val)) if (v_qc_val is not None and np.isfinite(v_qc_val)) else "",
                "zcur_qc": int(round(z_qc_val)) if (z_qc_val is not None and np.isfinite(z_qc_val)) else "",
            }
        )
        yaml_currents.append(
            {
                "timestamp_utc": iso_utc,
                "vx": round(u_val, 5),
                "vy": round(v_val, 5),
                "vz": round(z_val, 5),
            }
        )

        if max_samples is not None and len(yaml_currents) >= max_samples:
            break

    if not yaml_currents:
        raise RuntimeError(
            f"No valid current samples remained at depth {selected_depth_m:.2f} m "
            f"(enforce_qc={enforce_qc}). Try --no-qc-filter or another depth bin."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_name or f"{nc_path.stem}_d{selected_depth_m:.1f}m".replace(".", "p")
    csv_path = out_dir / f"{stem}.csv"
    yaml_path = out_dir / f"{stem}.yaml"

    with csv_path.open("w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    yaml_payload = {
        "source_file": nc_path.name,
        "platform": "OBSEA_AWAC_SN5931",
        "coordinate_frame": "ENU_to_Isaac_XYZ",
        "selected_depth_m": round(selected_depth_m, 3),
        "topic": topic,
        "publish_hz": float(publish_hz),
        "step_duration_s": float(step_duration_s),
        "loop": False,
        "stop_at_end": True,
        "currents": yaml_currents,
    }
    with yaml_path.open("w", encoding="utf-8") as f_yaml:
        yaml.safe_dump(yaml_payload, f_yaml, sort_keys=False)

    print(
        f"[INFO] Exported {len(yaml_currents)} valid timestamps at {selected_depth_m:.2f} m "
        f"(dropped {n_steps - len(yaml_currents)}):",
        flush=True,
    )
    print(f"       CSV  -> {csv_path}", flush=True)
    print(f"       YAML -> {yaml_path}", flush=True)
    return csv_path, yaml_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert OBSEA AWAC NetCDF (.nc) current profiles to CSV + YAML."
    )
    parser.add_argument("nc_file", type=Path, help="Path to OBSEA .nc file.")
    parser.add_argument(
        "--depth",
        type=float,
        required=True,
        help="Target measurement depth in meters (selects closest ADCP bin).",
    )
    parser.add_argument(
        "--step-duration",
        type=float,
        default=5.0,
        help="Simulated hold duration in seconds per current sample in YAML (default: 5.0).",
    )
    parser.add_argument(
        "--hz",
        type=float,
        default=10.0,
        help="Publish frequency in Hz written to YAML (default: 10.0).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on number of exported samples.",
    )
    parser.add_argument(
        "--no-qc-filter",
        action="store_true",
        help="Keep samples even if UCUR_QC / VCUR_QC flags are outside {1, 2}.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_EXPERIMENTS_DIR,
        help=f"Output directory for CSV and YAML files (default: {DEFAULT_EXPERIMENTS_DIR}).",
    )
    parser.add_argument(
        "--out-name",
        type=str,
        default=None,
        help="Output filename stem without extension.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    convert_obsea_nc(
        nc_path=args.nc_file,
        target_depth_m=args.depth,
        step_duration_s=args.step_duration,
        publish_hz=args.hz,
        enforce_qc=not args.no_qc_filter,
        max_samples=args.max_samples,
        out_dir=args.out_dir,
        out_name=args.out_name,
    )


if __name__ == "__main__":
    main()