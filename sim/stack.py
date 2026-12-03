"""Panda and four free blocks on a physically driven slide."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np


TORQUE_LIMIT = np.array([87, 87, 87, 87, 12, 12, 12])
TRAVEL = 0.105
HOME = np.array([0.0, -0.35, 0.0, -2.15, 0.0, 1.80, np.pi / 4])
DOWN = np.diag([1.0, -1.0, -1.0])
PARK = np.array([0.43, -0.16, 0.37])


def build_model(*, configure_scene=None, arm_only=False):
    panda_dir = Path(__file__).resolve().parents[1] / "assets/franka_emika_panda"
    robot = ET.parse(panda_dir / "panda.xml").getroot()
    scene = ET.parse(Path(__file__).with_name("scene.xml")).getroot()
    if configure_scene is not None:
        configure_scene(scene)
    robot.set("model", scene.get("model"))
    robot.find("compiler").set("meshdir", str(panda_dir / "assets"))
    robot.find("option").attrib.update(scene.find("option").attrib)
    robot.remove(robot.find("keyframe"))
    if not arm_only:
        robot.append(scene.find("visual"))
        for section in ("asset", "worldbody"):
            robot.find(section).extend(scene.find(section))
    hand = robot.find(".//body[@name='hand']")
    ET.SubElement(hand, "site", name="tcp", pos="0 0 0.1029", size="0.004", rgba="0 0 0 0")
    actuators = robot.find("actuator")
    gripper = actuators[-1]
    actuators.clear()
    for joint, limit in enumerate(TORQUE_LIMIT, start=1):
        ET.SubElement(actuators, "motor", name=f"torque{joint}", joint=f"joint{joint}",
                      ctrlrange=f"{-limit} {limit}")
    gripper.set("gainprm", str(0.04 * 2000 / 255))
    gripper.set("biasprm", "0 -2000 -30")
    actuators.append(gripper)
    if not arm_only:
        actuators.extend(scene.find("actuator"))
    return mj.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))


class StackRun:
    """Physical plant and independent conveyor drive."""

    def __init__(self, period, *, tray_phase, surface_friction, model):
        self.model = model
        self.data = mj.MjData(self.model)
        self.dt = self.model.opt.timestep
        self.omega = 2 * np.pi / period
        self.period = period
        self.tray_phase = tray_phase
        self.tcp = self.model.site("tcp").id
        self.slide = self.model.joint("tray_slide").id
        self.slide_q = self.model.jnt_qposadr[self.slide]
        self.slide_v = self.model.jnt_dofadr[self.slide]
        self.tray_drive = self.model.actuator("tray_drive").id
        self.gripper = self.model.actuator("actuator8").id
        self.tray = self.model.body("tray").id
        self.arm_root = self.model.body("link0").id
        count = sum(
            self.model.body(i).name.startswith("block") for i in range(self.model.nbody)
        )
        self.blocks = [self.model.body(f"block{i}").id for i in range(1, count + 1)]
        self.cubes = [self.model.geom(f"cube{i}").id for i in range(1, count + 1)]
        self.supports = [self.model.geom("tray_top").id, *self.cubes[:-1]]
        if surface_friction is not None:
            cube_friction, tray_friction = surface_friction
            self.model.geom_friction[self.cubes, 0] = cube_friction
            self.model.geom_friction[self.supports[0], 0] = tray_friction
        self.fingers = {self.model.body(name).id for name in ("left_finger", "right_finger")}
        self.jacp = np.zeros((3, self.model.nv))
        self.jacr = np.zeros_like(self.jacp)
        self.force = np.zeros(6)
        self.reference = PARK.copy()
        self.follow = False

        self.data.qpos[self.slide_q], self.data.qvel[self.slide_v] = self.tray_reference()
        self.data.qpos[:7] = HOME
        self.data.qpos[7:9] = 0.04
        self._initialize_arm()

    @property
    def tray_velocity(self):
        return float(self.data.qvel[self.slide_v])

    def _orientation_error(self):
        rotation = self.data.site_xmat[self.tcp].reshape(3, 3)
        return 0.5 * np.cross(rotation.T, DOWN.T).sum(axis=0)

    def _jacobians(self):
        mj.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.tcp)
        return self.jacp[:, :7], self.jacr[:, :7]

    def _initialize_arm(self):
        """Find the initial parked pose. All later arm and tray motion uses actuators."""
        limits = self.model.jnt_range[:7]
        for _ in range(120):
            mj.mj_forward(self.model, self.data)
            error = np.r_[PARK - self.data.site_xpos[self.tcp], self._orientation_error()]
            if np.linalg.norm(error) < 1e-5:
                return
            jacobian = np.vstack(self._jacobians())
            delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 0.002 * np.eye(6), error)
            self.data.qpos[:7] += np.clip(delta, -0.07, 0.07)
            np.clip(self.data.qpos[:7], limits[:, 0] + 0.025, limits[:, 1] - 0.025, out=self.data.qpos[:7])
        raise RuntimeError("Park pose is unreachable")

    def tray_reference(self):
        angle = self.omega * self.data.time + self.tray_phase
        return TRAVEL * np.cos(angle), -TRAVEL * self.omega * np.sin(angle)

    def _tray_inertial_force(self, tray_mass, displacement_reference):
        return -tray_mass * self.omega**2 * displacement_reference

    def gripping(self, layer):
        touching_fingers = set()
        for contact in self.data.contact:
            if contact.geom1 == self.cubes[layer]:
                touching_fingers.add(self.model.geom_bodyid[contact.geom2])
            if contact.geom2 == self.cubes[layer]:
                touching_fingers.add(self.model.geom_bodyid[contact.geom1])
        return self.fingers <= touching_fingers
