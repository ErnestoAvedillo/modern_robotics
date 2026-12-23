"""
Defines the building blocks of a serial arm: vectors, rotations,
joint types and the Segment class (link + joint).
"""
from pydantic import BaseModel, field_validator, ConfigDict
import numpy as np
import modern_robotics as mr
from enum import Enum
from constants import DELTA_TIME


class SegmentType(Enum):
    REVOLUTE = 1
    PRISMATIC = 2

    @classmethod
    def _missing_(cls, value):
        if isinstance(value, str) and value.upper() in cls.__members__:
            return cls.__members__.get(value.upper())
        raise ValueError(f"{value} is not a valid {cls.__name__}")


class Axis(Enum):
    X = 0
    Y = 1
    Z = 2

    @classmethod
    def _missing_(cls, value):
        if isinstance(value, str) and value.upper() in cls.__members__:
            return cls.__members__.get(value.upper())
        raise ValueError(f"{value} is not a valid {cls.__name__}")


class MotionSign(Enum):
    POSITIVE = 1
    NEGATIVE = -1

    @classmethod
    def _missing_(cls, value):
        if isinstance(value, str) and value.upper() in cls.__members__:
            return cls.__members__.get(value.upper())
        raise ValueError(f"{value} is not a valid {cls.__name__}")


class Vector(BaseModel):
    x: float
    y: float
    z: float

    def as_vector(self):
        return np.array([self.x, self.y, self.z])


class Rotation(BaseModel):
    Rx: float
    Ry: float
    Rz: float

    @field_validator("Rx", "Ry", "Rz", mode="before")
    def validate_angles(cls, v):
        if not isinstance(v, (int, float)):
            raise ValueError("Rotation angles must be numeric")
        return np.radians(v)

    def as_matrix(self):
        """Returns the rotation matrix corresponding to the rotation angles
        Rx, Ry, Rz"""
        cx = np.cos(self.Rx)
        sx = np.sin(self.Rx)
        cy = np.cos(self.Ry)
        sy = np.sin(self.Ry)
        cz = np.cos(self.Rz)
        sz = np.sin(self.Rz)

        Rx_matrix = np.array([[1, 0, 0],
                              [0, cx, -sx],
                              [0, sx, cx]])

        Ry_matrix = np.array([[cy, 0, sy],
                              [0, 1, 0],
                              [-sy, 0, cy]])

        Rz_matrix = np.array([[cz, -sz, 0],
                              [sz, cz, 0],
                              [0, 0, 1]])
        R = Rz_matrix @ Ry_matrix @ Rx_matrix
        return R


class Segment(BaseModel):
    """One link of a serial arm together with the joint at its start.

    Convention (Modern Robotics notation):
        - Frame {i} is attached to joint i, with its origin on the joint axis.
        - The segment goes from frame {i} to frame {i+1}, the frame of the next
          joint. For the last segment, {i+1} is the end-effector frame {e}.
        - All geometry describes the home configuration (theta = 0).

    Units:
        Angles are given in DEGREES on input (JSON or constructor) and are
        converted to RADIANS by the validators; every attribute and method
        works in radians afterwards. For revolute joints, theta, max_theta
        and min_theta are converted from degrees to rad, and max_theta_dot
        from rpm to rad/s. For prismatic joints nothing is converted
        (metres and m/s). The angles of r_next are converted by Rotation.
        Default values and values assigned later (for example
        theta += theta_dot * delta_time) are not converted.

    Attributes:
        p_next: Position of frame {i+1} expressed in frame {i}  (p_{i,i+1}),
            in metres.
        r_next: Orientation of frame {i+1} relative to frame {i} (R_{i,i+1}).
        theta: Current joint value (rad for revolute, m for prismatic).
            Input in degrees for revolute joints.
            Not used by get_T_next or get_screw_array.
        theta_dot: Joint velocity (rad/s for revolute, m/s for prismatic).
            Not converted on input.
        segment_type: Joint type, REVOLUTE or PRISMATIC. Declared before
            theta because the theta validator needs it.
        axis_actuation: Axis of frame {i} the joint acts along.
        motion_sign: Direction of motion along the actuation axis
            (POSITIVE or NEGATIVE).
        max_theta: Maximum allowed joint value (revolute: input in degrees,
            stored in rad). Default: no limit.
        min_theta: Minimum allowed joint value (revolute: input in degrees,
            stored in rad). Default: no limit.
        max_theta_dot: Maximum allowed joint velocity (revolute: input in
            rpm, stored in rad/s). Default: 10 rad/s, not converted.
        delta_time: Time step for updating the joint angle, in seconds.
    Methods:
        get_T_next: T_{i,i+1}, fixed transform from {i} to {i+1} at home.
        get_screw_array: Screw axis of joint i expressed in its own frame {i}.
            Revolute: (omega, 0). Prismatic: (0, v). The Arm maps it to the
            end-effector frame with Ad(M^-1 T_{0i}).
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)
    segment_type: SegmentType
    axis_actuation: Axis
    p_next: Vector
    r_next: Rotation
    theta: float = 0
    motion_sign: MotionSign
    theta_dot: float = 0
    max_theta_dot: float = 10
    delta_time: float = DELTA_TIME
    max_theta: float = np.inf
    min_theta: float = -np.inf
    CoG: Vector
    mass: float
    torque: float = 0
    max_torque: float = np.inf
    inertia: np.ndarray

    @field_validator("theta",
                     "max_theta",
                     "min_theta",
                     mode="before")
    def validate_theta_limits(cls, v, info):
        if not isinstance(v, (int, float)):
            raise ValueError("Theta limits must be numeric")
        if info.data.get("segment_type") == SegmentType.REVOLUTE:
            return np.radians(v)
        return v

    @field_validator("max_theta_dot", mode="before")
    def validate_max_theta_dot(cls, v, info):
        if not isinstance(v, (int, float)):
            raise ValueError("Max theta dot must be numeric")
        if info.data.get("segment_type") == SegmentType.REVOLUTE:
            rev = v * 360 / 60  # Convert rpm to degrees per second
            return np.radians(rev)
        return v

    def get_T_next(self):
        """Returns the homogeneous transformation matrix for the segment"""
        return mr.RpToTrans(self.r_next.as_matrix(), self.p_next.as_vector())

    def get_screw_array(self):
        """Returns the screw axis for the segment in its own local frame"""
        Slocal = np.zeros((6))
        axis_index = self.axis_actuation.value
        if self.segment_type == SegmentType.REVOLUTE:
            Slocal[axis_index] = self.motion_sign.value
        elif self.segment_type == SegmentType.PRISMATIC:
            Slocal[3 + axis_index] = self.motion_sign.value
        return Slocal

    def set_theta_dot(self, theta_dot: float):
        """Sets the joint speed/velocity for the segment"""
        self.theta_dot = np.clip(theta_dot,
                                 -self.max_theta_dot,
                                 self.max_theta_dot)

    def update_theta(self):
        """Updates the joint angle based on the current velocity and time
        step"""
        self.theta += self.theta_dot * self.delta_time

    def check_theta_limits(self, theta_dot: float):
        """Checks if the joint angle would exceed its specified limits"""
        theta_dot = np.clip(theta_dot,
                            -self.max_theta_dot,
                            self.max_theta_dot)
        theta = theta_dot * self.delta_time + self.theta

        if theta > self.max_theta or theta < self.min_theta:
            return True
        return False
