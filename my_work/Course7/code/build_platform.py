"""
Builds a BasePlatform from the wheels read from the URDF.
"""
import numpy as np
from base_platform import BasePlatform, Wheel
from inertia import make_G, transform_G
from urdf_loader import get_chain
from urdf_loader import get_carried_links


def get_pose(chain):
    """Pose of the last link of the chain seen from the first one, 4x4"""
    T = np.eye(4)
    for joint in chain:
        T = T @ joint.T
    return T


def build_wheel(chain, radius, gamma):
    """Builds a Wheel from the chain of joints that ends in it.

    parameters:
        chain: list of JointData, from the base to the wheel
        radius: radius of the wheel, in m
        gamma: angle of the rollers, in rad
    returns:
        wheel: Wheel
    """
    wheel_joint = chain[-1]
    T = get_pose(chain)
    # Turning axis of the wheel, in the axes of the base
    axis = T[:3, :3] @ wheel_joint.axis
    # The wheel drives perpendicular to its axis and to the vertical
    driving = np.cross(axis, [0, 0, 1])
    return Wheel(x=T[0, 3],
                 y=T[1, 3],
                 radius=radius,
                 beta=np.arctan2(driving[1], driving[0]),
                 gamma=gamma,
                 max_speed=wheel_joint.max_velocity)


def build_platform(links, joints, base_link, wheel_joints, roller_angles,
                   position, stop_names=()):
    """Builds a BasePlatform with one wheel per name in wheel_joints.

    parameters:
        links: dictionary of LinkData, from get_links
        joints: dictionary of JointData, from get_joints
        base_link: name of the link of the chassis frame {b}
        wheel_joints: names of the joints that turn the wheels
        roller_angles: angle of the rollers of each wheel, in degrees
        position: initial position {"theta" (degrees), "x", "y"}
        stop_names: names of the moving joints of the arm. What they carry is
            not part of the platform. Empty: the arm is included, as if it
            were rigid and all its joints were at 0
    returns:
        platform: BasePlatform. Its G is the spatial inertia of everything
            fixed to the chassis, wheels included, about the origin of {b}
    """
    wheels = []
    heights = []
    for name, gamma in zip(wheel_joints, roller_angles, strict=True):
        wheel_link = joints[name].child
        chain = get_chain(joints, base_link, wheel_link)
        radius = links[wheel_link].radius
        if radius is None:
            raise ValueError(f"The URDF has no radius for {wheel_link}")
        wheels.append(build_wheel(chain, radius, np.radians(gamma)))
        # The wheel touches the floor: height of {b} over its lowest point
        heights.append(radius - get_pose(chain)[2, 3])
    if not np.allclose(heights, heights[0]):
        raise ValueError(f"The wheels are not on the same floor: {heights}")
    G = np.zeros((6, 6))
    for name, T in get_carried_links(joints, base_link, stop_names):
        G += transform_G(make_G(links[name].mass,
                                links[name].com,
                                links[name].inertia), T)
    return BasePlatform(wheels=wheels,
                        platform_height=heights[0],
                        position=position,
                        G=G)


if __name__ == "__main__":
    from pathlib import Path
    from urdf_loader import load_urdf, get_links, get_joints

    root = Path(__file__).resolve().parent.parent / "description"
    urdf = load_urdf(root / "robots/youbot.urdf.xacro",
                     "youbot_description", root)
    platform = build_platform(
        get_links(urdf), get_joints(urdf), "base_link",
        ["wheel_joint_fl", "wheel_joint_fr",
         "wheel_joint_br", "wheel_joint_bl"],
        [-45, 45, -45, 45],
        {"theta": -30, "x": -0.5, "y": 0})
    for wheel in platform.wheels:
        print(wheel)
    print("height:", round(platform.platform_height, 4))
    print("F:")
    print(platform.get_F().round(5))
