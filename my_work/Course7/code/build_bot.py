"""
Builds a Bot from the configuration file and the URDF it points to.
"""
from pathlib import Path
import numpy as np
import modern_robotics as mr
from bot import Bot
from build_arm import build_arm
from build_platform import build_platform
from segment import Vector
from urdf_loader import load_urdf, get_links, get_joints, get_chain
from inertia import make_G, cube_inertia


def build_bot(config_data, config_dir):
    """Builds the Bot described in the configuration.

    parameters:
        config_data: dictionary read from the JSON file
        config_dir: folder of the JSON file. The paths of the "robot" block
            are relative to it
    returns:
        bot: Bot in its initial state
    """
    robot = config_data["robot"]        # which robot it is
    initial = config_data["bot"]        # how it starts
    config_dir = Path(config_dir).resolve()

    # 1. Read the URDF
    urdf = load_urdf(config_dir / robot["xacro_path"],
                     robot["package_name"],
                     config_dir / robot["package_path"])
    links = get_links(urdf)
    joints = get_joints(urdf)

    # 2. Arm
    chain = get_chain(joints, robot["base_link"], robot["ee_link"])
    tool_offset = Vector(**robot["tool_offset"]).as_vector()
    T_tool = mr.RpToTrans(np.eye(3), tool_offset)
    angles = [segment["theta"] for segment in initial["arm"]["list_segments"]]
    arm = build_arm(chain, T_tool, np.radians(angles), links, get_joints(urdf))

    # 3. Platform
    platform = build_platform(links, joints, robot["base_link"],
                              robot["wheel_joints"], robot["roller_angles"],
                              initial["platform"]["position"],
                              [joint.name for joint in chain
                               if joint.type != "fixed"])

    # 4. Bot
    trajectory = config_data.get("trajectory")
    task = trajectory.get("pick_and_place")
    mass = task.get("cube_mass")
    size = task.get("cube_size")
    cdm = np.zeros(3)
    inertia = cube_inertia(mass, size) if mass is not None else None
    payload_G = make_G(mass, cdm, inertia) if mass is not None else None
    return Bot(platform=platform,
               arm=arm,
               gripper=initial["gripper"],
               payload_G=payload_G)
