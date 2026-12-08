"""
Timed YAML /ocean_current player for SILVER2 (ROS 2 Jazzy).

Reads OBSEA-derived or synthetic current velocity sequences (`vx`, `vy`, `vz` in m/s)
with a configurable `step_duration_s` from `<repo>/experiments` and publishes
`geometry_msgs/msg/Vector3` messages synchronized to simulation `/clock`.

Usage:
    source /opt/ros/jazzy/setup.bash
    python src/scripts/hydrodynamics/yaml_ocean_current_player.py obsea_30min_19m5.yaml
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import yaml

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = next((p for p in SCRIPT_PATH.parents if (p / "src").is_dir()), Path.cwd())
DEFAULT_EXPERIMENTS_DIR = PROJECT_ROOT / "src" / "experiments" / "currents"

@dataclass(frozen=True)
class CurrentSample:
    """Single 3D world-frame ocean current vector in m/s."""

    label: str
    vx: float
    vy: float
    vz: float


@dataclass(frozen=True)
class OceanCurrentPlan:
    """Parsed YAML ocean current profile and playback settings."""

    topic: str
    publish_hz: float
    step_duration_s: float
    loop: bool
    stop_at_end: bool
    samples: List[CurrentSample]

    @property
    def total_duration_s(self) -> float:
        return len(self.samples) * self.step_duration_s


def resolve_yaml_path(yaml_arg: Path, experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR) -> Path:
    if yaml_arg.is_file():
        return yaml_arg.resolve()
    if not yaml_arg.is_absolute():
        candidate = experiments_dir / yaml_arg
        if candidate.is_file():
            return candidate.resolve()
        if yaml_arg.suffix == "":
            for ext in (".yaml", ".yml"):
                candidate_ext = experiments_dir / f"{yaml_arg}{ext}"
                if candidate_ext.is_file():
                    return candidate_ext.resolve()
    raise FileNotFoundError(
        f"Ocean current YAML not found at '{yaml_arg}' or inside '{experiments_dir}'."
    )


def load_current_yaml(yaml_path: Path) -> OceanCurrentPlan:
    if yaml_path.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError(f"Expected a .yaml or .yml file, got: {yaml_path.name}")

    with yaml_path.open("r", encoding="utf-8") as f:
        data: Dict[str, Any] = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level YAML mapping in {yaml_path}.")

    raw_currents = data.get("currents")
    if not isinstance(raw_currents, list) or len(raw_currents) == 0:
        raise ValueError(f"'{yaml_path}' must define a non-empty 'currents' list.")

    step_duration_s = float(data.get("step_duration_s", 5.0))
    publish_hz = float(data.get("publish_hz", 10.0))
    if step_duration_s <= 0.0 or publish_hz <= 0.0:
        raise ValueError("'step_duration_s' and 'publish_hz' must be > 0.")

    samples: List[CurrentSample] = []
    for idx, item in enumerate(raw_currents):
        if not isinstance(item, dict):
            raise ValueError(f"Entry {idx} in 'currents' must be a YAML mapping.")
        label = str(item.get("timestamp_utc") or item.get("name") or f"step_{idx}")
        samples.append(
            CurrentSample(
                label=label,
                vx=float(item.get("vx", 0.0)),
                vy=float(item.get("vy", 0.0)),
                vz=float(item.get("vz", 0.0)),
            )
        )

    return OceanCurrentPlan(
        topic=str(data.get("topic", "/ocean_current")),
        publish_hz=publish_hz,
        step_duration_s=step_duration_s,
        loop=bool(data.get("loop", False)),
        stop_at_end=bool(data.get("stop_at_end", True)),
        samples=samples,
    )


def print_summary(plan: OceanCurrentPlan, yaml_path: Path) -> None:
    print("\n" + "=" * 88, flush=True)
    print(f"YAML OCEAN CURRENT PLAYER | File: {yaml_path.name}", flush=True)
    print(
        f"Topic: {plan.topic} | Rate: {plan.publish_hz:.1f} Hz | "
        f"Step Duration: {plan.step_duration_s:.2f} s | Samples: {len(plan.samples)} | "
        f"Total: {plan.total_duration_s:.2f} s",
        flush=True,
    )
    print("=" * 88, flush=True)
    preview = plan.samples[:5]
    for idx, s in enumerate(preview):
        print(
            f"  [{idx:<3}] {s.label:<22} -> vx={s.vx:+.4f}, vy={s.vy:+.4f}, vz={s.vz:+.4f} m/s",
            flush=True,
        )
    if len(plan.samples) > 5:
        print(f"  ... ({len(plan.samples) - 5} more samples)", flush=True)
    print("=" * 88 + "\n", flush=True)


def run_player(plan: OceanCurrentPlan, use_sim_time: bool = True) -> None:
    import rclpy
    from geometry_msgs.msg import Vector3
    from rclpy.parameter import Parameter

    owns_rclpy = not rclpy.ok()
    if owns_rclpy:
        rclpy.init()

    overrides = [Parameter("use_sim_time", Parameter.Type.BOOL, use_sim_time)]
    node = rclpy.create_node("silver2_yaml_ocean_current_player", parameter_overrides=overrides)
    pub = node.create_publisher(Vector3, plan.topic, 10)
    period_s = 1.0 / plan.publish_hz

    def _publish(vx: float, vy: float, vz: float) -> None:
        pub.publish(Vector3(x=float(vx), y=float(vy), z=float(vz)))

    def _now_s() -> float:
        if use_sim_time:
            return node.get_clock().now().nanoseconds * 1e-9
        return time.monotonic()

    if use_sim_time:
        print("[INFO] Waiting for /clock from simulation (active phase)...", flush=True)
        while rclpy.ok() and node.get_clock().now().nanoseconds == 0:
            rclpy.spin_once(node, timeout_sec=0.01)
    else:
        time.sleep(0.15)

    pass_idx = 0
    try:
        while rclpy.ok():
            pass_idx += 1
            if plan.loop:
                print(f"[INFO] Starting ocean current pass #{pass_idx}...", flush=True)

            for idx, sample in enumerate(plan.samples):
                if not rclpy.ok():
                    break

                step_start = _now_s()
                step_end = step_start + plan.step_duration_s
                next_pub_time = step_start

                print(
                    f"[CURR {idx + 1}/{len(plan.samples)}] ({sample.label}) -> "
                    f"vx={sample.vx:+.4f}, vy={sample.vy:+.4f}, vz={sample.vz:+.4f} m/s "
                    f"[t={step_start:.2f}->{step_end:.2f} s]",
                    flush=True,
                )

                while rclpy.ok():
                    rclpy.spin_once(node, timeout_sec=0.001)
                    now = _now_s()
                    if now >= step_end:
                        break
                    if now >= next_pub_time:
                        _publish(sample.vx, sample.vy, sample.vz)
                        next_pub_time += period_s
                    if not use_sim_time:
                        time.sleep(0.002)

            if not plan.loop:
                break

        print("[INFO] Ocean current sequence complete.", flush=True)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user (Ctrl+C).", flush=True)
    finally:
        if plan.stop_at_end and rclpy.ok():
            print("[INFO] Zeroing /ocean_current...", flush=True)
            _publish(0.0, 0.0, 0.0)
            time.sleep(0.05)
        node.destroy_node()
        if owns_rclpy and rclpy.ok():
            rclpy.shutdown()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Publish timed /ocean_current Vector3 sequences from a YAML file."
    )
    parser.add_argument("yaml_file", type=Path, help="YAML filename in experiments/ or path.")
    parser.add_argument("--experiments-dir", type=Path, default=DEFAULT_EXPERIMENTS_DIR)
    parser.add_argument("--topic", type=str, default=None, help="Override target Vector3 topic.")
    parser.add_argument(
        "--step-duration",
        type=float,
        default=None,
        help="Override hold duration in seconds per sample (e.g. 2.0 for fast, 15.0 for realistic).",
    )
    parser.add_argument("--hz", type=float, default=None, help="Override publish frequency in Hz.")
    parser.add_argument("--loop", action="store_true", help="Loop continuously until Ctrl+C.")
    parser.add_argument("--no-stop", action="store_true", help="Do not zero currents at end.")
    parser.add_argument("--wall-time", action="store_true", help="Use host wall clock instead of /clock.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print summary only.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    resolved_path = resolve_yaml_path(args.yaml_file, experiments_dir=args.experiments_dir)
    plan = load_current_yaml(resolved_path)

    plan = OceanCurrentPlan(
        topic=args.topic if args.topic is not None else plan.topic,
        publish_hz=args.hz if args.hz is not None else plan.publish_hz,
        step_duration_s=(
            args.step_duration if args.step_duration is not None else plan.step_duration_s
        ),
        loop=True if args.loop else plan.loop,
        stop_at_end=False if args.no_stop else plan.stop_at_end,
        samples=plan.samples,
    )

    print_summary(plan, resolved_path)
    if not args.dry_run:
        run_player(plan, use_sim_time=not args.wall_time)


if __name__ == "__main__":
    main()