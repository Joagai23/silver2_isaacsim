"""
Unified REP-103 planar Twist command interface for SILVER2 (Isaac Sim & ROS 2).

Canonical External Frame (REP-103 FLU):
    vx (linear.x)  [m/s]   : +Forward, -Backward
    vy (linear.y)  [m/s]   : +Left,    -Right
    wz (angular.z) [rad/s] : +CCW (turn left), -CW (turn right)

Internal Controller Body Frame (RFU, shared by CPG & ODG):
    Axis 0 (X_rfu) : +Right   (= -Y_flu)
    Axis 1 (Y_rfu) : +Forward (= +X_flu)
    Axis 2 (Z_rfu) : +Up      (= +Z_flu)
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TwistCommand:
    """Canonical REP-103 planar velocity command (+X fwd, +Y left, +Z CCW yaw)."""
    vx: float = 0.0  # m/s
    vy: float = 0.0  # m/s
    wz: float = 0.0  # rad/s

    def clamped(self, max_vx: float, max_vy: float, max_wz: float) -> "TwistCommand":
        return TwistCommand(
            vx=max(-max_vx, min(max_vx, float(self.vx))),
            vy=max(-max_vy, min(max_vy, float(self.vy))),
            wz=max(-max_wz, min(max_wz, float(self.wz))),
        )


@dataclass(frozen=True)
class ODGCommand:
    vx: float 
    vy: float
    wz: float
    active: bool


@dataclass(frozen=True)
class CPGCommand:
    dir_angle_rad: float   
    stride_forward: float
    stride_lateral: float
    yaw_rate: float
    yaw_gain: float
    ramp_scale: float
    active: bool


class TwistMapper:
    def __init__(
        self,
        max_vx: float = 0.25,
        max_vy: float = 0.25,
        max_wz: float = 0.80,
        cpg_ref_speed: float = 0.20,
        cpg_max_stride_fwd: float = 0.010,
        cpg_max_stride_lat: float = 0.010,
        cpg_yaw_gain: float = 0.05,
        cpg_invert_yaw: bool = False,
        linear_deadband: float = 1e-4,
        angular_deadband: float = 1e-4,
    ):
        self.max_vx = float(max_vx)
        self.max_vy = float(max_vy)
        self.max_wz = float(max_wz)
        self.cpg_ref_speed = float(cpg_ref_speed)
        self.cpg_max_stride_fwd = float(cpg_max_stride_fwd)
        self.cpg_max_stride_lat = float(cpg_max_stride_lat)
        self.cpg_yaw_gain = float(cpg_yaw_gain)
        self.cpg_invert_yaw = bool(cpg_invert_yaw)
        self.linear_deadband = float(linear_deadband)
        self.angular_deadband = float(angular_deadband)

    def to_odg(self, cmd: TwistCommand, ramp: float = 1.0) -> ODGCommand:
        """
        Converts REP-103 FLU to ODG internal RFU: 
            vx_odg = +Right = +vy,
            vy_odg = +Fwd = +vx, 
            wz_odg = +CCW = -wz.
        """
        c = cmd.clamped(self.max_vx, self.max_vy, self.max_wz)
        lin_active = math.hypot(c.vx, c.vy) >= self.linear_deadband
        ang_active = abs(c.wz) >= self.angular_deadband
        active = lin_active or ang_active

        if not active:
            return ODGCommand(vx=0.0, vy=0.0, wz=0.0, active=False)

        vx_odg = (c.vy if lin_active else 0.0) * ramp
        vy_odg = (c.vx if lin_active else 0.0) * ramp
        wz_odg = (-c.wz if ang_active else 0.0) * ramp
        return ODGCommand(vx=vx_odg, vy=vy_odg, wz=wz_odg, active=True)

    def to_cpg(self, cmd: TwistCommand, ramp: float = 1.0) -> CPGCommand:
        """
        Converts REP-103 FLU to CPG polar stride and yaw parameters.
        """
        c = cmd.clamped(self.max_vx, self.max_vy, self.max_wz)
        speed = math.hypot(c.vx, c.vy)
        lin_active = speed >= self.linear_deadband
        ang_active = abs(c.wz) >= self.angular_deadband
        active = lin_active or ang_active

        if not active:
            return CPGCommand(
                dir_angle_rad=0.0,
                stride_forward=0.0,
                stride_lateral=0.0,
                yaw_rate=0.0,
                yaw_gain=0.0,
                ramp_scale=0.0,
                active=False,
            )

        if lin_active:
            dir_angle = math.atan2(c.vy, c.vx)
            speed_ratio = min(1.0, speed / max(self.cpg_ref_speed, 1e-6))
            stride_fwd = self.cpg_max_stride_fwd * speed_ratio
            stride_lat = self.cpg_max_stride_lat * speed_ratio
        else:
            dir_angle = 0.0
            stride_fwd = 0.0
            stride_lat = 0.0

        if ang_active:
            yaw_rate = -c.wz if self.cpg_invert_yaw else c.wz
            yaw_gain = self.cpg_yaw_gain
        else:
            yaw_rate = 0.0
            yaw_gain = 0.0

        return CPGCommand(
            dir_angle_rad=dir_angle,
            stride_forward=stride_fwd,
            stride_lateral=stride_lat,
            yaw_rate=yaw_rate,
            yaw_gain=yaw_gain,
            ramp_scale=float(ramp),
            active=True,
        )