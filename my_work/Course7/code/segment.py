"""
Defines the building blocks of a serial arm: vectors, rotations,
joint types and the Segment class (link + joint).
"""
from pydantic import (BaseModel,
                      field_validator,
                      model_validator,
                      ConfigDict,
                      Field
                      )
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

    @staticmethod
    def make_axis(axis_actuation, motion_sign):
        """Unit vector of the joint axis, from its letter and its sign"""
        axis = np.zeros(3)
        axis[Axis(axis_actuation).value] = MotionSign(motion_sign).value
        return axis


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

    Input formats:
        A segment is created from one of these two formats. They cannot be
        mixed, and convert_input turns the second one into the first.
        - Matrix format (URDF): T_next and axis. Nothing is converted: joint
          values are in rad and rad/s.
        - Configuration format (JSON): p_next, r_next, axis_actuation and
          motion_sign. The angles of r_next are in degrees. For revolute
          joints, theta, min_theta and max_theta are in degrees and
          max_theta_dot in rpm.
              p_next: Position of frame {i+1} in frame {i}, in metres.
              r_next: Orientation of frame {i+1} relative to frame {i}.
              axis_actuation: Axis of frame {i} the joint acts along (X, Y, Z).
              motion_sign: Direction along that axis (POSITIVE or NEGATIVE).

    Units:
        Every attribute and method works in SI units: rad and rad/s for
        revolute joints, m and m/s for prismatic ones. Prismatic values,
        theta_dot, default values and values assigned later (for example
        theta += theta_dot * delta_time) are never converted.

    Attributes:
        segment_type: Joint type, REVOLUTE or PRISMATIC.
        axis: Unit vector of the joint axis in frame {i}, with its sign.
        T_next: Pose of frame {i+1} in frame {i} at home (T_{i,i+1}), 4x4.
        theta: Current joint value. Not used by get_T_next or
            get_screw_array.
        theta_dot: Joint velocity.
        max_theta_dot: Maximum allowed joint velocity. Default: 10.
        delta_time: Time step for updating the joint value, in seconds.
        max_theta: Maximum allowed joint value. Default: no limit.
        min_theta: Minimum allowed joint value. Default: no limit.
        mass: Mass of the link the joint moves, in kg. Default: 0.
        com: Centre of mass of that link in frame {i}, in metres, (3,).
            Default: zeros.
        inertia: Inertia matrix of that link about its centre of mass, with
            the axes of frame {i}, in kg m^2, 3x3. Default: zeros.

    Methods:
        get_T_next: T_{i,i+1}, fixed transform from {i} to {i+1} at home.
        get_screw_array: Screw axis of joint i expressed in its own frame {i}.
            Revolute: (omega, 0). Prismatic: (0, v). The Arm maps it to the
            end-effector frame with Ad(M^-1 T_{0i}).
        set_theta_dot: Sets the joint velocity, clipped to max_theta_dot.
        update_theta: Moves the joint one time step.
        check_theta_limits: True if the next step would exceed the limits.
        get_G: 6x6 spatial inertia matrix about the origin of frame {i}.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)
    segment_type: SegmentType
    axis: np.ndarray
    T_next: np.ndarray
    theta: float = 0
    theta_dot: float = 0
    max_theta_dot: float = 10
    delta_time: float = DELTA_TIME
    max_theta: float = np.inf
    min_theta: float = -np.inf
    max_torque: float = np.inf
    mass: float = 0
    com: np.ndarray = Field(default_factory=lambda: np.zeros(3))
    inertia: np.ndarray = Field(default_factory=lambda: np.zeros((3, 3)))

    @model_validator(mode="before")
    @classmethod
    def convert_input(cls, data):
        """Accepts T_next and axis, or p_next, r_next, axis_actuation
        and motion_sign"""
        old_keys = {"p_next", "r_next", "axis_actuation", "motion_sign"}
        has_new = "T_next" in data or "axis" in data
        has_old = any(key in data for key in old_keys)
        if has_new == has_old:
            raise ValueError("Give either T_next and axis, or p_next, r_next,"
                             " axis_actuation and motion_sign")
        if has_new:
            return data
        missing = old_keys - data.keys()
        if missing:
            raise ValueError(f"Missing {sorted(missing)}")

        data = dict(data)
        p = Vector.model_validate(data.pop("p_next"))
        r = Rotation.model_validate(data.pop("r_next"))
        data["T_next"] = mr.RpToTrans(r.as_matrix(), p.as_vector())
        data["axis"] = cls.make_axis(data.pop("axis_actuation"),
                                     data.pop("motion_sign"))
        joint_type = data.get("segment_type")
        joint_type = getattr(joint_type, "name", joint_type)
        if str(joint_type).upper() == "REVOLUTE":
            to_si = {"theta": np.pi / 180,
                     "min_theta": np.pi / 180,
                     "max_theta": np.pi / 180,
                     "max_theta_dot": 2 * np.pi / 60}
            for key, factor in to_si.items():
                if isinstance(data.get(key), (int, float)):
                    data[key] = data[key] * factor
        return data

    @field_validator("theta", "max_theta", "min_theta", "max_theta_dot",
                     mode="before")
    def validate_numeric(cls, v):
        if not isinstance(v, (int, float)):
            raise ValueError("Joint values must be numeric")
        return v

    @field_validator("T_next")
    def validate_T_next(cls, v):
        if v.shape != (4, 4):
            raise ValueError("T_next must be a 4x4 matrix")
        return v

    @field_validator("mass", mode="before")
    def mass_greater_than_zero(cls, v):
        if v < 0:
            raise ValueError("Mass can't be negative.")
        return v

    @field_validator("com", mode="before")
    def com_valid(cls, v):
        if not isinstance(v, np.ndarray) or v.shape != (3,):
            raise ValueError("com must be a 3-element vector")
        return v

    @field_validator("inertia", mode="before")
    def inertia_valid(cls, v):
        if not isinstance(v, np.ndarray) or v.shape != (3, 3):
            raise ValueError("Inertia must be a 3x3 matrix")
        if not np.allclose(v, v.T):
            raise ValueError("Inertia matrix must be symmetric")
        return v

    @staticmethod
    def make_axis(axis_actuation, motion_sign):
        """Unit vector of the joint axis, from its letter and its sign"""
        axis = np.zeros(3)
        axis[Axis(axis_actuation).value] = MotionSign(motion_sign).value
        return axis

    def get_T_next(self):
        """Returns the homogeneous transformation matrix for the segment"""
        return self.T_next

    def get_screw_array(self):
        """Returns the screw axis for the segment in its own local frame"""
        zeros = np.zeros(3)
        if self.segment_type == SegmentType.REVOLUTE:
            return np.concatenate((self.axis, zeros))
        return np.concatenate((zeros, self.axis))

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

    def check_torque_limits(self, torque: float):
        """Checks if the applied torque would exceed the maximum
        allowed torque"""
        if abs(torque) > self.max_torque:
            return True
        return False

    def get_G(self):
        """Returns the 6x6 spatial inertia matrix of the segment, for twists
        (omega, v) expressed in frame {i}.

        It is about the origin of frame {i}, not about the centre of mass:
        the parallel-axis theorem moves the inertia, and the off-diagonal
        blocks are m*[com] and its transpose."""
        G = np.zeros((6, 6))
        m = self.mass
        In = self.inertia
        eye = np.eye(3)
        com = self.com
        G[:3, :3] = In + m * (np.dot(com, com) * eye - np.outer(com, com))
        G[:3, 3:] = m * np.cross(eye, com)
        G[3:, :3] = -m * np.cross(eye, com)
        G[3:, 3:] = m * eye
        return G
