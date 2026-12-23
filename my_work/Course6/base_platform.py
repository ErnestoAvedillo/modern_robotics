""" class with the characteristics of the platform"""
from pydantic import BaseModel, ConfigDict, field_validator
import numpy as np
from constants import MIN_ROTATIONAL_VELOCITY, DELTA_TIME

NUM_WHEELS = 4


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
    wheel_diameter: float
    platform_length: float
    platform_width: float
    platform_height: float
    position: Position
    delta_position: Position = Position()
    velocity: Position = Position()
    wheel_velocity: np.ndarray = np.zeros(NUM_WHEELS)
    wheel_angle: np.ndarray = np.zeros(NUM_WHEELS)
    delta_time: float = DELTA_TIME
    max_wheel_speed: float = 10

    @field_validator("wheel_diameter",
                     "platform_length",
                     "platform_width",
                     "platform_height",
                     mode="before")
    def validate_dimensions(cls, v):
        if not isinstance(v, (int, float)):
            raise ValueError("Platform dimensions must be numeric")
        return v

    @field_validator("max_wheel_speed", mode="before")
    def validate_max_wheel_speed(cls, v):
        if not isinstance(v, (int, float)):
            raise ValueError("Max wheel speed must be numeric")
        rad = v * 360 / 60  # Convert rpm to degrees per second
        return np.radians(rad)

    def get_F(self):
        """obtains the Vb array to calculate the odometry of the platform"""
        r = self.wheel_diameter / 2
        a = 1/(self.platform_length / 2 + self.platform_width / 2)
        F_array = [[-a, a, a, -a],
                   [1, 1, 1, 1],
                   [-1, 1, -1, 1]]
        return r / 4 * np.array(F_array)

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
        self.wheel_velocity = np.clip(wheel_velocity,
                                      -self.max_wheel_speed,
                                      self.max_wheel_speed)
        return self.wheel_velocity

    def update_velocity(self):
        """Updates the platform's velocity based on the current wheel velocity

        parameters:
            None
        returns:
            velocity: Updated velocity object
        """
        v = self.get_F() @ self.wheel_velocity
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
        return self.wheel_velocity

    def update_wheel_angle(self):
        """Updates the wheel angle based on the current wheel velocity

        parameters:
            None
        returns:
            wheel_angle: Updated wheel angle
        """
        self.wheel_angle += self.delta_time * self.wheel_velocity
        return self.wheel_angle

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
        zeros = np.zeros(NUM_WHEELS)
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
