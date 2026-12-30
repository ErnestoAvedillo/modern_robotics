"""
URDF Loader module.
Reads the geometry, masses and inertias of a robot from a xacro/URDF file.
All values are in SI units (m, kg, rad), as in the URDF.
"""
from dataclasses import dataclass
import numpy as np
from xacrodoc import XacroDoc, packages
import yourdfpy


def get_carried_links(joints, link, stop_names):
    """Returns the links that move rigidly with a link, itself included.

    parameters:
        joints: dictionary of JointData, by name
        link: name of the first link
        stop_names: names of the joints of the arm, which are not crossed.
            Any other joint (such as the fingers) is taken as fixed at 0
    returns:
        list of (link name, pose of that link in the frame of the first one)
    """
    carried = [(link, np.eye(4))]
    for joint in joints.values():
        if joint.parent == link and joint.name not in stop_names:
            for name, T in get_carried_links(joints, joint.child, stop_names):
                carried.append((name, joint.T @ T))
    return carried


@dataclass
class LinkData:
    """Mass properties of a link, expressed in the link frame"""
    name: str
    mass: float
    com: np.ndarray         # centre of mass (3,)
    inertia: np.ndarray     # 3x3, about the com, link frame axes
    radius: float | None    # only if its collision is a cylinder or sphere


@dataclass
class JointData:
    """Joint between two links"""
    name: str
    type: str
    parent: str
    child: str
    T: np.ndarray           # child frame seen from the parent frame at q = 0
    axis: np.ndarray        # unit vector in the child frame
    lower: float
    upper: float
    max_velocity: float
    max_effort: float


def value_or(value, default):
    """Returns default if value is None"""
    return default if value is None else value


def load_urdf(xacro_path, package_name, package_path):
    """Converts the xacro file to URDF and parses it, without meshes"""
    packages.update_package_cache({package_name: package_path})
    doc = XacroDoc.from_file(str(xacro_path))
    with doc.temp_urdf_file_path() as urdf_path:
        return yourdfpy.URDF.load(urdf_path,
                                  load_meshes=False,
                                  build_scene_graph=False)


def get_radius(link):
    """Returns the radius of the first cylinder or sphere in the collision
    geometry of the link, or None"""
    for collision in link.collisions:
        shape = collision.geometry.cylinder or collision.geometry.sphere
        if shape is not None:
            return shape.radius
    return None


def get_links(urdf):
    """Returns {link name: LinkData}"""
    links = {}
    for link in urdf.robot.links:
        mass, com, inertia = 0.0, np.zeros(3), np.zeros((3, 3))
        if link.inertial is not None:
            T = value_or(link.inertial.origin, np.eye(4))
            R = T[:3, :3]
            mass = value_or(link.inertial.mass, 0.0)
            com = T[:3, 3]
            inertia = R @ value_or(link.inertial.inertia, inertia) @ R.T
        links[link.name] = LinkData(link.name, mass, com, inertia,
                                    get_radius(link))
    return links


def get_joints(urdf):
    """Returns {joint name: JointData}"""
    joints = {}
    for joint in urdf.robot.joints:
        limit = joint.limit
        # Continuous joints have no position limits, even if the file has them
        bounded = limit is not None and joint.type != "continuous"
        axis = np.array(value_or(joint.axis, [1, 0, 0]), dtype=float)
        joints[joint.name] = JointData(
            name=joint.name,
            type=joint.type,
            parent=joint.parent,
            child=joint.child,
            T=value_or(joint.origin, np.eye(4)),
            axis=axis / np.linalg.norm(axis),
            lower=value_or(limit.lower, 0.0) if bounded else -np.inf,
            upper=value_or(limit.upper, 0.0) if bounded else np.inf,
            max_velocity=value_or(limit.velocity, np.inf) if limit else np.inf,
            max_effort=value_or(limit.effort, np.inf) if limit else np.inf)
    return joints


def get_chain(joints, base_link, ee_link):
    """Returns the list of joints from base_link to ee_link, in order"""
    parent_joint = {joint.child: joint for joint in joints.values()}
    chain = []
    link = ee_link
    while link != base_link:
        if link not in parent_joint:
            raise ValueError(f"No chain from {base_link} to {ee_link}")
        chain.append(parent_joint[link])
        link = parent_joint[link].parent
    return chain[::-1]


if __name__ == "__main__":
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent / "description"
    urdf = load_urdf(root / "robots/youbot.urdf.xacro",
                     "youbot_description", root)
    links = get_links(urdf)
    joints = get_joints(urdf)
    print(len(links), "links,", len(joints), "joints")
    for joint in get_chain(joints, "base_link", "gripper_palm_link"):
        link = links[joint.child]
        print(f"{joint.name:20} {joint.type:9} axis={joint.axis} "
              f"p={joint.T[:3, 3].round(4)} {link.name}: m={link.mass} "
              f"com={link.com}")
