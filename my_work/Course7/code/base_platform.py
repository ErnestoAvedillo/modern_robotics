""" class with the characteristics of the platform"""
from pydantic import (BaseModel,
                      ConfigDict,
                      Field,
                      field_validator,
                      model_validator)
import numpy as np
from constants import MIN_ROTATIONAL_VELOCITY, DELTA_TIME


class Wheel(BaseModel):
    """One wheel of the platform. All values in SI units.

    Attributes:
        x, y: Position of the wheel centre in the chassis frame {b}, in m.
        radius: Radius of the wheel, in m.
        beta: Angle from the x axis of {b} to the driving direction, in rad.
        gamma: Angle of the rollers, in rad. 0 for an omniwheel, +-pi/4 for
            a mecanum wheel.
        max_speed: Maximum speed, in rad/s. Default: no limit.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)
    x: float
    y: float
    radius: float
    beta: float = 0
    gamma: float = 0
    max_speed: float = np.inf
    speed: float = 0
    angle: float = 0
    delta_time: float = DELTA_TIME
    inertia: np.ndarray = Field(default_factory=lambda: np.zeros((3, 3)))

    def get_H_row(self):
        chassis_to_wheel = np.array([[-self.y, 1, 0],
                                     [self.x, 0, 1]])
        c = np.cos(self.beta)
        s = np.sin(self.beta)
        R_transposed = np.array([[c, s],
                                 [-s, c]])
        rollers = np.array([1, np.tan(self.gamma)]) / self.radius
        return rollers @ R_transposed @ chassis_to_wheel

    def set_speed(self, speed: float):
        self.speed = np.clip(speed, -self.max_speed, self.max_speed)

    def update_angle(self):
        self.angle += self.speed * self.delta_time


class Position(BaseModel):
    theta: float = 0.0
    x: float = 0.0
    y: float = 0.0

    @field_validator("theta", mode="before")
    def validate_theta(cls, v):
        if not isinstance(v, (int, float)):
            raise ValueError("Position values must be numeric")
        return np.radians(v)

    @field_validator("x", "y", mode="before")
    def validate_pos(cls, v):
        if not isinstance(v, (int, float)):
            raise ValueError("Position values must be numeric")
        return v

    def as_vector(self):
        return np.array([self.theta, self.x, self.y])

    def set(self, position: np.ndarray):
        self.theta = position[0]
        self.x = position[1]
        self.y = position[2]


class BasePlatform(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    wheels: list[Wheel]
    platform_height: float
    position: Position
    delta_position: Position = Position()
    velocity: Position = Position()
    delta_time: float = DELTA_TIME
    G: np.ndarray = Field(default_factory=lambda: np.zeros((6, 6)))

    @model_validator(mode="before")
    @classmethod
    def convert_input(cls, data):
        """Accepts wheels (SI units), or wheel_diameter, platform_length,
        platform_width and max_wheel_speed (rpm)"""
        old_keys = {"wheel_diameter", "platform_length", "platform_width"}
        has_old = any(key in data for key in old_keys)
        if ("wheels" in data) == has_old:
            raise ValueError("Give either wheels, or wheel_diameter,"
                             " platform_length and platform_width")
        if not has_old:
            return data
        for key in old_keys:
            if not isinstance(data.get(key), (int, float)):
                raise ValueError(f"{key} must be numeric")

        data = dict(data)
        max_speed = 10      # rad/s
        if "max_wheel_speed" in data:
            rpm = data.pop("max_wheel_speed")
            if not isinstance(rpm, (int, float)):
                raise ValueError("Max wheel speed must be numeric")
            max_speed = rpm * 2 * np.pi / 60
        data["wheels"] = cls.make_mecanum_wheels(data.pop("wheel_diameter"),
                                                 data.pop("platform_length"),
                                                 data.pop("platform_width"),
                                                 max_speed)
        return data

    @staticmethod
    def make_mecanum_wheels(diameter, length, width, max_speed):
        """Four mecanum wheels in a rectangle: front left, front right,
        rear right, rear left"""
        x = length / 2
        y = width / 2
        g = np.pi / 4
        return [Wheel(x=wheel_x, y=wheel_y, gamma=gamma,
                      radius=diameter / 2, max_speed=max_speed)
                for wheel_x, wheel_y, gamma in [(x, y, -g), (x, -y, g),
                                                (-x, -y, -g), (-x, y, g)]]

    @field_validator("platform_height", mode="before")
    def validate_height(cls, v):
        if not isinstance(v, (int, float)):
            raise ValueError("Platform height must be numeric")
        return v

    @property
    def wheel_velocity(self):
        """Speed of every wheel, in rad/s"""
        return np.array([wheel.speed for wheel in self.wheels])

    @property
    def wheel_angle(self):
        """Angle of every wheel, in rad"""
        return np.array([wheel.angle for wheel in self.wheels])

    def get_H(self):
        return np.array([wheel.get_H_row() for wheel in self.wheels])

    def get_F(self):
        return np.linalg.pinv(self.get_H())

    def get_Tsb(self, position: Position):
        """Returns the homogeneous transformation matrix
        from the body frame to the spatial frame including platform height
        parameters:
            position: Position object representing the platform's position
        returns:
            Tsb: 4x4 numpy array representing the homogeneous transformation
                matrix from the body frame to the spatial frame
        """
        theta = position.theta
        x = position.x
        y = position.y
        z = self.platform_height
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        Tsb = np.array([[cos_theta, -sin_theta, 0, x],
                        [sin_theta, cos_theta, 0, y],
                        [0, 0, 1, z],
                        [0, 0, 0, 1]])
        return Tsb

    def get_delta_position(self):
        """Calculates the new position of the platform given a
        change in position
        parameters:
            None
        returns:
            delta_position: Position object representing the change in position
        """
        if np.abs(self.velocity.theta) <= MIN_ROTATIONAL_VELOCITY:
            self.delta_position.set(self.velocity.as_vector() *
                                    self.delta_time)
        else:
            t = self.delta_time
            vx = self.velocity.x
            vy = self.velocity.y
            w = self.velocity.theta
            xb = (vx * np.sin(w * t) + vy * (np.cos(w * t) - 1)) / w
            yb = (vy * np.sin(w * t) + vx * (1 - np.cos(w * t))) / w
            self.delta_position.theta = w * self.delta_time
            self.delta_position.x = xb
            self.delta_position.y = yb
        return self.delta_position

    def update_position(self):
        """Updates the platform's position based on its velocity and the
        elapsed time

        parameters:
            None
        returns:
            None
        """
        p = self.position.as_vector()
        delta = self.delta_position.as_vector()
        self.position.set(p + self.get_R_sb() @ delta)

    def get_R_sb(self):
        """Returns the rotation matrix from the body frame
        to the spatial frame

        parameters:
            None
        returns:
            Rsb: 3x3 numpy array representing the rotation matrix
        """
        c = np.cos(self.position.theta)
        s = np.sin(self.position.theta)
        Rsb = np.array([[1, 0, 0],
                        [0, c, -s],
                        [0, s, c]])
        return Rsb

    def set_wheel_velocity(self, wheel_velocity):
        """Sets the wheel velocity, ensuring it stays within the allowed limits

        parameters:
            wheel_velocity: Desired wheel velocity
        returns:
            wheel_velocity: Clipped wheel velocity
        """
        for wheel, speed in zip(self.wheels, wheel_velocity, strict=True):
            wheel.set_speed(speed)

    def get_wheel_velocity(self):
        """Returns the current wheel velocity

        parameters:
            None
        returns:
            wheel_velocity: Current wheel velocity as a numpy array
        """
        return np.array([wheel.speed for wheel in self.wheels])

    def update_velocity(self):
        """Updates the platform's velocity based on the current wheel velocity

        parameters:
            None
        returns:
            velocity: Updated velocity object
        """
        v = self.get_F() @ self.get_wheel_velocity()
        self.velocity.set(v)
        return self.velocity

    def update_wheel_velocity(self):
        """Updates the wheel velocity based on the current platform velocity

        parameters:
            None
        returns:
            wheel_velocity: Updated wheel velocity
        """
        u = np.linalg.pinv(self.get_F()) @ self.velocity.as_vector()
        self.set_wheel_velocity(u)
        return self.get_wheel_velocity()

    def update_wheel_angle(self):
        """Updates the wheel angle based on the current wheel velocity

        parameters:
            None
        returns:
            wheel_angle: Updated wheel angle
        """
        for wheel, speed in zip(self.wheels,
                                self.get_wheel_velocity(),
                                strict=True):
            wheel.update_angle()
        return self.get_wheel_angle()

    def get_wheel_angle(self):
        """Returns the current wheel angle

        parameters:
            None
        returns:
            wheel_angle: Current wheel angle as a numpy array
        """
        return np.array([wheel.angle for wheel in self.wheels])

    def get_wheel_torques(self, chassis_force):
        """Calculates the torque of each wheel needed to push the chassis.
        The friction and the inertia of the turning wheels are not included.

        parameters:
            chassis_force: (Mz, Fx, Fy), torque about z (N m) and force (N),
                seen from the chassis frame {b}
        returns:
            one value per wheel, in N m, in the order of the columns of F
        """
        F = self.get_F()
        return F.T @ chassis_force

    def get_twist(self):
        """Returns the twist of the platform based on its velocity

        parameters:
            None
        returns:
            twist: 6x1 numpy array representing the platform twist
        """
        v = self.velocity.as_vector()
        return np.array([0, 0, v[0], v[1], v[2], 0])

    def get_F6(self):
        """Returns the 6x4 matrix mapping wheel velocities to platform twist

        parameters:
            None
        returns:
            F6: 6x4 numpy array representing the mapping from wheel velocities
            to platform twist
        """
        zeros = np.zeros(len(self.wheels))
        mat_F = self.get_F()
        F6 = np.vstack((zeros,
                        zeros,
                        mat_F[0],
                        mat_F[1],
                        mat_F[2],
                        zeros))
        return F6

    def step(self, wheel_velocity):
        """Performs a simulation step by updating the platform's state based
        on the given wheel velocity

        parameters:
            wheel_velocity: Desired wheel velocity
        returns:
            None
        """
        self.set_wheel_velocity(wheel_velocity)
        self.update_velocity()
        self.update_wheel_angle()
        self.get_delta_position()
        self.update_position()
