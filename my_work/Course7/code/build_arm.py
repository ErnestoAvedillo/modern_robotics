"""
Builds an Arm from the chain of joints read from the URDF.
"""
import numpy as np
from segment import Segment, SegmentType
from arm import Arm
from inertia import (make_G,
                     split_G,
                     transform_G)
from urdf_loader import get_carried_links

# URDF joint types that move, and the segment type they become.
# A continuous joint is a revolute joint without limits.
SEGMENT_TYPES = {"revolute": SegmentType.REVOLUTE,
                 "continuous": SegmentType.REVOLUTE,
                 "prismatic": SegmentType.PRISMATIC}


def build_arm(chain, T_tool, initial_angles, links, joints):
    """Builds an Arm from a chain of joints.

    parameters:
        chain: list of JointData, from the base to the end effector
        T_tool: pose of {e} in the last link, 4x4
        initial_angles: one value per moving joint, in rad (m if prismatic)
        links: dictionary with the LinkData of every link of the robot, by
            link name
        joints: dictionary with the JointData of every joint of the robot, by
            joint name
    returns:
        arm: Arm with one segment per moving joint. Each segment takes the
            mass properties of the child link of its joint. Links attached
            to it by fixed joints (the gripper) are not included
    """
    # 1. Split the chain into sections, each one ending at a moving joint.
    #    T is the path travelled since the last moving joint. Fixed joints
    #    do not end a section: they only make it longer.
    moving_joints = []
    sections = []
    T = np.eye(4)
    for joint in chain:
        T = T @ joint.T
        if joint.type == "fixed":
            continue
        if joint.type not in SEGMENT_TYPES:
            raise ValueError(f"Joint {joint.name}: type {joint.type}"
                             " is not supported")
        moving_joints.append(joint)
        sections.append(T)
        T = np.eye(4)
    if not moving_joints:
        raise ValueError("The chain has no moving joints")
    sections.append(T @ T_tool)     # from the last moving joint to {e}

    if len(initial_angles) != len(moving_joints):
        raise ValueError(f"Expected {len(moving_joints)} initial angles,"
                         f" got {len(initial_angles)}")

    # 2. The first section goes from the base to the first moving joint.
    #    Each of the others goes from one moving joint to the next.
    T_b0 = sections[0]
    list_segments = []
    stop_names = [joint.name for joint in moving_joints]
    for joint, T_next, theta in zip(moving_joints, sections[1:],
                                    initial_angles):
        G = np.zeros((6, 6))
        for name, T in get_carried_links(joints, joint.child, stop_names):
            G += transform_G(make_G(links[name].mass,
                                    links[name].com,
                                    links[name].inertia), T)
        mass, com, inertia = split_G(G)
        segment = Segment(segment_type=SEGMENT_TYPES[joint.type],
                          T_next=T_next,
                          axis=joint.axis,
                          theta=theta,
                          min_theta=joint.lower,
                          max_theta=joint.upper,
                          max_theta_dot=joint.max_velocity,
                          mass=mass,
                          com=com,
                          inertia=inertia,
                          max_torque=joint.max_effort)
        list_segments.append(segment)

    return Arm(list_segments=list_segments, T_b0=T_b0)


if __name__ == "__main__":
    from pathlib import Path
    import modern_robotics as mr
    from urdf_loader import load_urdf, get_joints, get_chain, get_links

    root = Path(__file__).resolve().parent.parent / "description"
    urdf = load_urdf(root / "robots/youbot.urdf.xacro",
                     "youbot_description", root)
    chain = get_chain(get_joints(urdf), "base_link", "gripper_palm_link")
    links = get_links(urdf)
    T_tool = mr.RpToTrans(np.eye(3), [0, 0, 0.0876])
    # Arm pointing straight up
    angles = np.radians([170, 65, -146, 102.5, 167.5])

    arm = build_arm(chain, T_tool, angles, links, get_joints(urdf))
    print(len(arm.list_segments), "segments")
    print("T_b0:", arm.get_T_b0()[:3, 3].round(4))
    for segment in arm.list_segments:
        print("T_next:", segment.T_next[:3, 3].round(4),
              "axis:", segment.axis)
    print("T_be:")
    print((arm.get_T_b0() @ arm.get_T_0e()).round(4))
