"""
Lightweight rclpy bridge for SILVER2 Isaac Sim (Newton) standalone scripts.

Provides:
  - /joint_states publisher (sensor_msgs/msg/JointState) with positions, velocities, and efforts
  - /cmd_vel subscriber (geometry_msgs/msg/Twist) mapped to canonical REP-103 TwistCommand

Designed to run inside Isaac Sim's Python process after `enable_extension("isaacsim.ros2.bridge")`
has loaded system `rclpy`.
"""

from pathlib import Path
import time
from typing import Optional, Sequence, Union, Tuple

import rclpy
import math
import rosbag2_py

from geometry_msgs.msg import Twist, Vector3
from rclpy.serialization import serialize_message
from sensor_msgs.msg import JointState, Imu
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Float64

from src.scripts.silver2_constants.twist_interface import TwistCommand

class Silver2ROS2Bridge:
    """Non-blocking ROS 2 node for /joint_states publishing and /cmd_vel Twist reception."""

    def __init__(
        self,
        joint_names: Sequence[str],
        node_name: str = "silver2_sim_bridge",
        default_cmd: Optional[TwistCommand] = None,
        cmd_timeout_s: Optional[float] = None,
        qos_depth: int = 10,
        record_bag_dir: Optional[Union[str, Path]] = None,
        bag_name: Optional[str] = None,
        bag_storage_id: str = "mcap",
        default_ocean_current: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ):
        """
        Args:
            joint_names: Ordered list of joint names matching the state arrays passed to publish_joint_states.
            node_name: ROS 2 node name.
            default_cmd: Fallback TwistCommand used before any /cmd_vel message arrives.
            cmd_timeout_s: Optional watchdog timeout in seconds. If set (e.g. 0.5) and no /cmd_vel
                is received within that window after the first message, returns zero TwistCommand.
                Leave as None to hold the last received command (convenient for `ros2 topic pub --once`).
            qos_depth: QoS history depth for publisher and subscriber.
        """
        self._owns_rclpy = False
        if not rclpy.ok():
            rclpy.init()
            self._owns_rclpy = True

        self.joint_names = list(joint_names)
        self.default_cmd = default_cmd if default_cmd is not None else TwistCommand(0.0, 0.0, 0.0)
        self.cmd_timeout_s = cmd_timeout_s

        self.joint_states_topic = "/joint_states"
        self.cmd_vel_topic = "/cmd_vel"
        self.imu_topic = "/imu/data"
        self.yaw_topic = "/imu/yaw"
        self.ocean_current_topic = "/ocean_current"
        
        self._bag_writer: Optional[rosbag2_py.SequentialWriter] = None
        self.bag_uri: Optional[str] = None

        self._latest_cmd: Optional[TwistCommand] = None
        self._last_cmd_time: Optional[float] = None
        self._closed = False

        self.default_ocean_current = tuple(float(v) for v in default_ocean_current)
        self._latest_ocean_current: Optional[Tuple[float, float, float]] = None

        self.node = rclpy.create_node(node_name)
        self._js_pub = self.node.create_publisher(JointState, self.joint_states_topic, qos_depth)
        self._cmd_sub = self.node.create_subscription(
            Twist, self.cmd_vel_topic, self._on_cmd_vel, qos_depth
        )
        self._clock_pub = self.node.create_publisher(Clock, "/clock", qos_depth)
        self._clock_msg = Clock()
        self._imu_pub = self.node.create_publisher(Imu, self.imu_topic, qos_depth)
        self._yaw_pub = self.node.create_publisher(Float64, self.yaw_topic, qos_depth)
        self._current_sub = self.node.create_subscription(
            Vector3, self.ocean_current_topic, self._on_ocean_current, qos_depth
        )

        if record_bag_dir is not None:
            self._init_bag_writer(Path(record_bag_dir), bag_name, bag_storage_id)

        self._js_msg = JointState()
        self._js_msg.name = self.joint_names

        self._imu_msg = Imu()
        self._imu_msg.header.frame_id = "base_link"
        self._yaw_msg = Float64()
        self._yaw_filter_alpha = 0.25
        self._filtered_world_yaw: Optional[float] = None
        self._yaw_zero_offset: float = 0.0
        self._last_sim_time_s: float = 0.0

        self.node.get_logger().info(
            f"Initialized {node_name} | pub: {self.joint_states_topic} ({len(self.joint_names)} joints) "
            f"| sub: {self.cmd_vel_topic} | timeout: {cmd_timeout_s} | imu: {self.imu_topic} "
            f"| ocean current: {self.ocean_current_topic} "
        )

    def _on_cmd_vel(self, msg: Twist) -> None:
        self._latest_cmd = TwistCommand(
            vx=float(msg.linear.x),
            vy=float(msg.linear.y),
            wz=float(msg.angular.z),
        )
        self._last_cmd_time = time.monotonic()

        if self._bag_writer is not None and not self._closed:
            self._bag_writer.write(self.cmd_vel_topic, serialize_message(msg), self._sim_stamp_ns())

    def _init_bag_writer(self, bag_dir: Path, bag_name: Optional[str], storage_id: str) -> None:
        bag_dir.mkdir(parents=True, exist_ok=True)
        resolved_name = bag_name or f"silver2_sim_{time.strftime('%Y%m%d_%H%M%S')}"
        self.bag_uri = str((bag_dir / resolved_name).resolve())

        writer = rosbag2_py.SequentialWriter()
        writer.open(
            rosbag2_py.StorageOptions(uri=self.bag_uri, storage_id=storage_id),
            rosbag2_py.ConverterOptions(
                input_serialization_format="cdr",
                output_serialization_format="cdr",
            ),
        )

        for topic_name, msg_type in (
            (self.joint_states_topic, "sensor_msgs/msg/JointState"),
            (self.cmd_vel_topic, "geometry_msgs/msg/Twist"),
            (self.imu_topic, "sensor_msgs/msg/Imu"),
            (self.ocean_current_topic, "geometry_msgs/msg/Vector3"),
        ):
            meta_kwargs = {
                "name": topic_name,
                "type": msg_type,
                "serialization_format": "cdr",
            }
            if hasattr(rosbag2_py.TopicMetadata, "id"):
                meta_kwargs["id"] = 0
            writer.create_topic(rosbag2_py.TopicMetadata(**meta_kwargs))

        self._bag_writer = writer
        self.node.get_logger().info(f"Recording ROS 2 bag ({storage_id}) to: {self.bag_uri}")

    def spin_once(self) -> None:
        """Processes pending ROS 2 callbacks without blocking the physics loop."""
        if not self._closed and rclpy.ok():
            rclpy.spin_once(self.node, timeout_sec=0.0)

    def get_twist_command(self) -> TwistCommand:
        """
        Returns the active REP-103 TwistCommand:
          - If no /cmd_vel has been received yet, returns `default_cmd`.
          - If `cmd_timeout_s` is set and elapsed since the last message, returns zero TwistCommand.
          - Otherwise returns the latest received /cmd_vel TwistCommand.
        """
        self.spin_once()

        if self._latest_cmd is None:
            return self.default_cmd

        if self.cmd_timeout_s is not None and self._last_cmd_time is not None:
            if (time.monotonic() - self._last_cmd_time) > self.cmd_timeout_s:
                return TwistCommand(0.0, 0.0, 0.0)

        return self._latest_cmd

    def record_twist_command(self, cmd: TwistCommand) -> None:
        """Manually logs a TwistCommand to /cmd_vel in the bag."""
        if self._bag_writer is None or self._closed:
            return
        msg = Twist()
        msg.linear.x = float(cmd.vx)
        msg.linear.y = float(cmd.vy)
        msg.angular.z = float(cmd.wz)
        self._bag_writer.write(self.cmd_vel_topic, serialize_message(msg), self._sim_stamp_ns())

    @property
    def has_received_cmd(self) -> bool:
        return self._latest_cmd is not None

    @property
    def has_received_ocean_current(self) -> bool:
        return self._latest_ocean_current is not None

    @staticmethod
    def _wrap_angle(rad: float) -> float:
        return (rad + math.pi) % (2.0 * math.pi) - math.pi

    def _sim_stamp_ns(self) -> int:
        return int(round(self._last_sim_time_s * 1_000_000_000))

    def publish_joint_states(
        self,
        positions: Sequence[float],
        velocities: Sequence[float],
        efforts: Optional[Sequence[float]] = None,
    ) -> None:
        """Publishes a sensor_msgs/msg/JointState message stamped with ROS clock time."""
        if self._closed or not rclpy.ok():
            return

        self._js_msg.header.stamp = self._clock_msg.clock
        self._js_msg.position = [float(x) for x in positions]
        self._js_msg.velocity = [float(x) for x in velocities]
        self._js_msg.effort = [float(x) for x in efforts] if efforts is not None else []
        self._js_pub.publish(self._js_msg)

        if self._bag_writer is not None:
            self._bag_writer.write(
                self.joint_states_topic,
                serialize_message(self._js_msg),
                self._sim_stamp_ns(),
            )

    def publish_clock(self, sim_time_s: float) -> None:
        """Publishes simulated physics time on /clock and caches it for sensor stamps."""        
        if self._closed or not rclpy.ok():
            return
        self._last_sim_time_s = max(0.0, float(sim_time_s))
        total_ns = int(round(self._last_sim_time_s * 1_000_000_000))
        sec, nanosec = divmod(total_ns, 1_000_000_000)
        self._clock_msg.clock.sec = sec
        self._clock_msg.clock.nanosec = nanosec
        self._clock_pub.publish(self._clock_msg)

    def tare_yaw_from_quaternion(self, orientation_wxyz: Sequence[float]) -> float:
        """Seeds the yaw filter and zeroes /imu/yaw to the given settled orientation."""
        w, x, y, z = (float(v) for v in orientation_wxyz)
        raw_world_yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        self._filtered_world_yaw = raw_world_yaw
        self._yaw_zero_offset = raw_world_yaw
        return self._yaw_zero_offset

    def publish_imu(
            self,
            orientation_wxyz: Sequence[float],
            angular_velocity: Sequence[float],
            linear_acceleration: Sequence[float],
            gyro_cov_diag: Optional[Sequence[float]] = None,
            accel_cov_diag: Optional[Sequence[float]] = None,
    ) -> None:
        """Publishes /imu/data and zero-referenced filtered yaw on /imu/yaw."""
        if self._closed or not rclpy.ok():
            return

        w, x, y, z = (float(v) for v in orientation_wxyz)
        self._imu_msg.header.stamp = self._clock_msg.clock
        self._imu_msg.orientation.x = x
        self._imu_msg.orientation.y = y
        self._imu_msg.orientation.z = z
        self._imu_msg.orientation.w = w

        self._imu_msg.angular_velocity.x = float(angular_velocity[0])
        self._imu_msg.angular_velocity.y = float(angular_velocity[1])
        self._imu_msg.angular_velocity.z = float(angular_velocity[2])

        self._imu_msg.linear_acceleration.x = float(linear_acceleration[0])
        self._imu_msg.linear_acceleration.y = float(linear_acceleration[1])
        self._imu_msg.linear_acceleration.z = float(linear_acceleration[2])
        self._imu_pub.publish(self._imu_msg)

        raw_world_yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        if self._filtered_world_yaw is None:
            self._filtered_world_yaw = raw_world_yaw
        else:
            err = self._wrap_angle(raw_world_yaw - self._filtered_world_yaw)
            self._filtered_world_yaw = self._wrap_angle(
                self._filtered_world_yaw + self._yaw_filter_alpha * err
            )

        rel_yaw = self._wrap_angle(self._filtered_world_yaw - self._yaw_zero_offset)
        self._yaw_msg.data = rel_yaw
        self._yaw_pub.publish(self._yaw_msg)

        if gyro_cov_diag is not None:
            self._imu_msg.angular_velocity_covariance = [
                float(gyro_cov_diag[0]), 0.0, 0.0,
                0.0, float(gyro_cov_diag[1]), 0.0,
                0.0, 0.0, float(gyro_cov_diag[2]),
            ]
        if accel_cov_diag is not None:
            self._imu_msg.linear_acceleration_covariance = [
                float(accel_cov_diag[0]), 0.0, 0.0,
                0.0, float(accel_cov_diag[1]), 0.0,
                0.0, 0.0, float(accel_cov_diag[2]),
            ]

        if self._bag_writer is not None:
            self._bag_writer.write(
                self.imu_topic,
                serialize_message(self._imu_msg),
                self._sim_stamp_ns,
            )

    def _on_ocean_current(self, msg: Vector3) -> None:
        self._latest_ocean_current = (float(msg.x), float(msg.y), float(msg.z))
        if self._bag_writer is not None and not self._closed:
            self._bag_writer.write(
                self.ocean_current_topic, serialize_message(msg), self._sim_stamp_ns
            )

    def get_ocean_current(self) -> Tuple[float, float, float]:
        """Returns the latest /ocean_current (vx, vy, vz) in m/s, or default_ocean_current."""
        self.spin_once()
        if self._latest_ocean_current is None:
            return self.default_ocean_current
        return self._latest_ocean_current

    def record_ocean_current(self, current_xyz: Sequence[float]) -> None:
        """Manually logs an initial/default ocean current Vector3 to the MCAP bag."""
        if self._bag_writer is None or self._closed:
            return
        msg = Vector3(
            x=float(current_xyz[0]),
            y=float(current_xyz[1]),
            z=float(current_xyz[2]),
        )
        self._bag_writer.write(
            self.ocean_current_topic, serialize_message(msg), self._sim_stamp_ns
        ) 

    def close(self) -> None:
        """Flushes any active rosbag2 writer, destroys the ROS 2 node, and shuts down rclpy."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._bag_writer is not None:
                if hasattr(self._bag_writer, "close"):
                    self._bag_writer.close()
                self._bag_writer = None
            self.node.destroy_node()
        finally:
            if self._owns_rclpy and rclpy.ok():
                rclpy.shutdown()
