"""
Timed YAML /cmd_vel trajectory player for SILVER2 (ROS 2 Jazzy).

Reads duration-based planar REP-103 Twist segments (`vx`, `vy`, `wz` with
`duration_s` or `duration_ms`) from YAML files (default directory: `<repo>/src/experiments`)
and publishes `geometry_msgs/msg/Twist` messages onto `/cmd_vel`.

Usage:
    source /opt/ros/jazzy/setup.bash
    python src/scripts/hydrodynamics/cmd_vel_player.py sample_trajectory.yaml
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import yaml

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = next(
    (p for p in SCRIPT_PATH.parents if (p / "src").is_dir()),
    Path.cwd(),
)
DEFAULT_EXPERIMENTS_DIR = PROJECT_ROOT / "src" / "experiments" / "trajectories"

@dataclass(frozen=True)
class TrajectorySegment:
    """Single timed planar velocity command in REP-103 FLU coordinates."""

    name: str
    vx: float
    vy: float
    wz: float
    duration_s: float

    @property
    def duration_ms(self) -> float:
        return self.duration_s * 1000.0


@dataclass(frozen=True)
class TrajectoryPlan:
    """Parsed YAML trajectory configuration and ordered segment list."""

    topic: str
    publish_hz: float
    loop: bool
    stop_at_end: bool
    segments: List[TrajectorySegment]

    @property
    def total_duration_s(self) -> float:
        return sum(seg.duration_s for seg in self.segments)


def resolve_yaml_path(yaml_arg: Path, experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR) -> Path:
    """Resolves a YAML path directly or relative to the default experiments directory."""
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
        f"Trajectory YAML not found at '{yaml_arg}' or inside '{experiments_dir}'."
    )


def _load_yaml_mapping(yaml_path: Path) -> Dict[str, Any]:
    if yaml_path.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError(f"Expected a .yaml or .yml file, got: {yaml_path.name}")

    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level YAML mapping in {yaml_path}, got {type(data).__name__}.")
    return data


def _parse_duration_s(raw_seg: Dict[str, Any], index: int) -> float:
    has_s = "duration_s" in raw_seg and raw_seg["duration_s"] is not None
    has_ms = "duration_ms" in raw_seg and raw_seg["duration_ms"] is not None

    if has_s and has_ms:
        raise ValueError(f"Segment {index}: specify either 'duration_s' or 'duration_ms', not both.")
    if not has_s and not has_ms:
        raise ValueError(f"Segment {index}: missing required 'duration_s' or 'duration_ms'.")

    duration_s = float(raw_seg["duration_s"]) if has_s else float(raw_seg["duration_ms"]) / 1000.0
    if duration_s <= 0.0:
        raise ValueError(f"Segment {index}: duration must be > 0 (got {duration_s} s).")
    return duration_s


def load_trajectory_yaml(yaml_path: Path) -> TrajectoryPlan:
    """Loads and validates a duration-based YAML cmd_vel file into a TrajectoryPlan."""
    data = _load_yaml_mapping(yaml_path)

    raw_segments = data.get("segments")
    if not isinstance(raw_segments, list) or len(raw_segments) == 0:
        raise ValueError(f"'{yaml_path}' must define a non-empty 'segments' list.")

    segments: List[TrajectorySegment] = []
    for idx, item in enumerate(raw_segments):
        if not isinstance(item, dict):
            raise ValueError(f"Segment {idx} must be a YAML mapping, got {type(item).__name__}.")
        duration_s = _parse_duration_s(item, idx)
        segments.append(
            TrajectorySegment(
                name=str(item.get("name") or f"segment_{idx}"),
                vx=float(item.get("vx", 0.0)),
                vy=float(item.get("vy", 0.0)),
                wz=float(item.get("wz", 0.0)),
                duration_s=duration_s,
            )
        )

    topic = str(data.get("topic", "/cmd_vel"))
    publish_hz = float(data.get("publish_hz", 10.0))
    if publish_hz <= 0.0:
        raise ValueError(f"'publish_hz' must be > 0 (got {publish_hz}).")

    return TrajectoryPlan(
        topic=topic,
        publish_hz=publish_hz,
        loop=bool(data.get("loop", False)),
        stop_at_end=bool(data.get("stop_at_end", True)),
        segments=segments,
    )


def print_schedule(plan: TrajectoryPlan, yaml_path: Path) -> None:
    """Prints a formatted summary table of the trajectory segments."""
    print("\n" + "=" * 92, flush=True)
    print(f"YAML CMD_VEL TRAJECTORY PLAYER | File: {yaml_path.name}", flush=True)
    print(
        f"Topic: {plan.topic} | Rate: {plan.publish_hz:.1f} Hz | "
        f"Loop: {plan.loop} | Stop at end: {plan.stop_at_end} | "
        f"Total: {plan.total_duration_s:.3f} s ({plan.total_duration_s * 1000.0:.0f} ms)",
        flush=True,
    )
    print("=" * 92, flush=True)
    print(
        f"{'#':<3} {'Segment':<24} {'Vx [m/s]':>9} {'Vy [m/s]':>9} {'Wz [rad/s]':>11} "
        f"{'Dur [s]':>9} {'Dur [ms]':>10} {'Window [s]':>13}",
        flush=True,
    )
    print("-" * 92, flush=True)
    t_cursor = 0.0
    for idx, seg in enumerate(plan.segments):
        t_next = t_cursor + seg.duration_s
        print(
            f"{idx:<3} {seg.name[:24]:<24} {seg.vx:>+9.3f} {seg.vy:>+9.3f} {seg.wz:>+11.3f} "
            f"{seg.duration_s:>9.3f} {seg.duration_ms:>10.0f} {t_cursor:>5.2f}->{t_next:<6.2f}",
            flush=True,
        )
        t_cursor = t_next
    print("=" * 92 + "\n", flush=True)


def run_player(plan: TrajectoryPlan, use_sim_time: bool = True) -> None:
    """Executes the TrajectoryPlan synchronized to ROS /clock (or host wall time)."""
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.parameter import Parameter

    owns_rclpy = not rclpy.ok()
    if owns_rclpy:
        rclpy.init()

    overrides = [Parameter("use_sim_time", Parameter.Type.BOOL, use_sim_time)]
    node = rclpy.create_node("silver2_yaml_cmd_vel_player", parameter_overrides=overrides)
    pub = node.create_publisher(Twist, plan.topic, 10)
    period_s = 1.0 / plan.publish_hz

    def _publish(vx: float, vy: float, wz: float) -> None:
        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(wz)
        pub.publish(msg)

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
                print(f"[INFO] Starting trajectory pass #{pass_idx}...", flush=True)

            for idx, seg in enumerate(plan.segments):
                if not rclpy.ok():
                    break

                seg_start = _now_s()
                seg_end = seg_start + seg.duration_s
                next_pub_time = seg_start

                print(
                    f"[SEG {idx + 1}/{len(plan.segments)}] '{seg.name}' -> "
                    f"vx={seg.vx:+.3f} m/s, vy={seg.vy:+.3f} m/s, wz={seg.wz:+.3f} rad/s "
                    f"for {seg.duration_s:.3f} s ({seg.duration_ms:.0f} ms) "
                    f"[t={seg_start:.2f}->{seg_end:.2f} s]",
                    flush=True,
                )

                while rclpy.ok():
                    rclpy.spin_once(node, timeout_sec=0.001)
                    now = _now_s()
                    if now >= seg_end:
                        break
                    if now >= next_pub_time:
                        _publish(seg.vx, seg.vy, seg.wz)
                        next_pub_time += period_s
                    if not use_sim_time:
                        time.sleep(0.002)

            if not plan.loop:
                break

        print("[INFO] Trajectory sequence complete.", flush=True)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user (Ctrl+C).", flush=True)
    finally:
        if plan.stop_at_end and rclpy.ok():
            print("[INFO] Publishing zero Twist stop command...", flush=True)
            _publish(0.0, 0.0, 0.0)
            time.sleep(0.05)
        node.destroy_node()
        if owns_rclpy and rclpy.ok():
            rclpy.shutdown()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Publish duration-based /cmd_vel trajectories from a YAML file "
            f"(default directory: {DEFAULT_EXPERIMENTS_DIR})."
        )
    )
    parser.add_argument(
        "yaml_file",
        type=Path,
        help="YAML filename inside experiments/ or explicit path to a .yaml/.yml file.",
    )
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=DEFAULT_EXPERIMENTS_DIR,
        help=f"Base directory searched when yaml_file is a relative name (default: {DEFAULT_EXPERIMENTS_DIR}).",
    )
    parser.add_argument(
        "--topic",
        type=str,
        default=None,
        help="Override target Twist topic (default: YAML 'topic' or '/cmd_vel').",
    )
    parser.add_argument(
        "--hz",
        type=float,
        default=None,
        help="Override publish frequency in Hz (default: YAML 'publish_hz' or 10.0).",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Loop the trajectory continuously until Ctrl+C.",
    )
    parser.add_argument(
        "--no-stop",
        action="store_true",
        help="Do not publish a zero Twist command when the trajectory ends.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the schedule without starting a ROS 2 node.",
    )
    parser.add_argument(
        "--wall-time",
        action="store_true",
        help="Use host wall-clock time instead of ROS /clock (for physical robot runs).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    resolved_path = resolve_yaml_path(args.yaml_file, experiments_dir=args.experiments_dir)
    plan = load_trajectory_yaml(resolved_path)

    plan = TrajectoryPlan(
        topic=args.topic if args.topic is not None else plan.topic,
        publish_hz=args.hz if args.hz is not None else plan.publish_hz,
        loop=True if args.loop else plan.loop,
        stop_at_end=False if args.no_stop else plan.stop_at_end,
        segments=plan.segments,
    )

    print_schedule(plan, resolved_path)
    if not args.dry_run:
        run_player(plan)


if __name__ == "__main__":
    main()