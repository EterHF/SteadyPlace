"""Physical station. The robot sees only the Port returned by sensor_port()."""

from heapq import heappop, heappush

import cv2
import mujoco as mj
import numpy as np

from sim.calibration import (
    BARE,
    EMPTY,
    EYE,
    FEED,
    OPEN,
    PAD,
    POCKET,
    TABLE_Z,
    TAG_WIDTH,
    TOP,
    TRAY_LABEL,
    Label,
)
from sim.camera import RGBCamera
from sim.control import CartesianTrackingRun
from sim.model import CATALOG, package_model
from sim.placement import Port
from sim.vision import PredictiveTrayMotion, Sample, TopReader, TopVision


class PackageCell(CartesianTrackingRun):
    def __init__(self, job):
        case = job["case"]
        self.vision, self.reader = TopVision(PredictiveTrayMotion()), TopReader()
        self.queue = []
        self.tick = 0
        self.accepted = 0
        self.stage = "initialize"
        self.loaded = None
        n = len(job["items"])
        order = np.random.default_rng([case["seed"], 43]).permutation(n).tolist()
        self.stock_by_id = dict(zip(order, job["items"], strict=True))
        self.sequence = order
        self.stock = order.copy()
        pocket_rng = np.random.default_rng([case["seed"], 81])
        self.pick_offsets = {i: pocket_rng.uniform(-0.0015, 0.0015, 2) for i in order}
        self.camera_profile = dict(ms=100, bias_mm=5.0 * case["sign"], px=0.5)
        self.camera_seed = case["noise"]
        super().__init__(
            case["period"],
            tray_phase=case["phase"],
            surface_friction=(case["mu"], case["tray_mu"]),
            model=self.station_model(n),
        )
        self.model.body_pos[self.arm_root, 1] += case.get("mount_y_mm", 0.0) / 1000
        self.grip_delay = case.get("gripper_delay_s", 0.0)
        self.grip_queue = []
        self.last_grip_command = OPEN
        self.applied_grip = OPEN
        physical_origin = EYE + [0.0, self.camera_profile.get("bias_mm", 0.0) / 1000, 0.0]
        self.camera = RGBCamera(
            self.model, self.data, physical_origin=physical_origin, decals=self.decals()
        )
        self.arm_geoms = set(
            np.flatnonzero(self.model.body_rootid[self.model.geom_bodyid] == self.arm_root)
        )
        self.cube_ids = set(self.cubes)
        self.dt = 0.002
        self.substeps = round(self.dt / self.model.opt.timestep)
        self.refill()
        mj.mj_forward(self.model, self.data)

    def sensor_port(self):
        return Port(
            self.vision,
            lambda: float(self.data.time),
            lambda: self.arm.rotation.copy(),
            self.move_to,
            tcp_velocity=lambda: self.arm.velocity,
            tcp_position=lambda: self.arm.position.copy(),
        )

    def station_model(self, n):
        return package_model([self.stock_by_id[i] for i in range(n)])

    def part_half_height(self, i):
        return CATALOG[self.stock_by_id[i]].height_mm / 2000

    def order_clearance(self):
        half = np.array([self.part_half_height(i) for i in self.sequence])
        return (half[:-1] + half[1:]) / 2

    def decals(self):
        yield 0, TRAY_LABEL
        yield BARE, PAD
        yield EMPTY, POCKET
        for i, body in enumerate(self.blocks):
            yield (
                TOP,
                Label(
                    self.model.body(body).name,
                    (0, 0, self.part_half_height(i) + 0.00012),
                    (0, 1, 0),
                    (-1, 0, 0),
                    TAG_WIDTH,
                ),
            )

    def apply_actuators(self, effort, grip):
        self.data.ctrl[:7] = effort
        self.data.ctrl[self.gripper] = grip
        for _ in range(self.substeps):
            pos, vel = self.tray_reference()
            self.data.ctrl[self.tray_drive] = (
                self._tray_inertial_force(self.model.body_mass[self.tray], pos)
                + self.model.dof_damping[self.slide_v] * vel
                + 1100.0 * (pos - self.data.qpos[self.slide_q])
                + 62.0 * (vel - self.tray_velocity)
            )
            mj.mj_step(self.model, self.data)
        mj.mj_forward(self.model, self.data)
        self.read_encoders()

    def set_package(self, i, xyz, vy=0.0):
        joint = self.model.body_jntadr[self.blocks[i]]
        adr = self.model.jnt_qposadr[joint]
        v = self.model.jnt_dofadr[joint]
        self.data.qpos[adr : adr + 7] = [*xyz, 1, 0, 0, 0]
        self.data.qvel[v : v + 6] = [0, vy, 0, 0, 0, 0]

    def refill(self):
        # External one-pocket feeder introduces only untouched stock. Held/placed bodies stay dynamic.
        if self.stock:
            i = self.stock.pop(0)
            self.set_package(i, np.r_[FEED + self.pick_offsets[i], TABLE_Z + self.part_half_height(i)])
            self.loaded = i
            mj.mj_forward(self.model, self.data)
        else:
            self.loaded = None

    def close(self):
        self.camera.close()

    def capture(self):
        now = float(self.data.time)
        if now + 1e-8 >= self.tick * 0.1:
            tick = self.tick
            self.tick += 1
            rgb = self.camera.read(self.data)
            sigma = self.camera_profile.get("px", 0.0)
            if sigma:
                shift = np.random.default_rng([self.camera_seed, tick, 17]).normal(0, sigma, 2)
                warp = np.float32([[1.0, 0.0, shift[0]], [0.0, 1.0, shift[1]]])
                rgb = cv2.warpAffine(
                    rgb, warp, (rgb.shape[1], rgb.shape[0]), borderMode=cv2.BORDER_REPLICATE
                )
            delay = self.camera_profile.get("ms", 0) / 1000
            drop = self.camera_profile.get("drop", 0.0)
            if not drop or np.random.default_rng([self.camera_seed, tick, 97]).random() >= drop:
                heappush(
                    self.queue,
                    (now + delay, tick, now, rgb, self.arm.position.copy(), self.arm.rotation.copy()),
                )
        while self.queue and self.queue[0][0] <= now + 1e-9:
            _, _, stamp, rgb, position, rotation = heappop(self.queue)
            if self.vision.history and stamp <= self.vision.history[-1].stamp:
                continue
            rgb.setflags(write=False)
            self.vision.ingest(Sample(stamp, self.reader.read(rgb), position, rotation))
            self.accepted += 1

    def acceleration_reference(self, s, ds, dds):
        y, dy, ddy = self.optical_motion
        result = dds * self.segment_delta
        result[1] += (self.frame_start + self.frame_change * s) * ddy + self.frame_change * (
            2 * ds * dy + dds * y
        )
        return result

    def begin_measure(self, stage):
        """Evaluation hooks do not return data to the robot."""

    def score_motion(self, stage):
        """Evaluation installs a scorer. Training has no physical reward channel."""

    def deliver_gripper(self, command):
        now = self.data.time
        if command != self.last_grip_command:
            heappush(self.grip_queue, (now + self.grip_delay, command))
            self.last_grip_command = command
        while self.grip_queue and self.grip_queue[0][0] <= now + 1e-9:
            self.applied_grip = heappop(self.grip_queue)[1]
        return self.applied_grip

    def move_to(
        self,
        stage,
        target,
        duration,
        *,
        follow=False,
        grip=OPEN,
        payload=0.0,
        yaw=0.0,
        soft=False,
        vertical_reference=None,
        contact_control=None,
        impedance_control=None,
    ):
        self.stage = stage
        self.begin_measure(stage)
        ticks = max(1, round(duration / self.dt))
        self.segment_start = float(self.data.time)
        self.segment_duration = ticks * self.dt
        self.segment_delta = target - self.reference
        self.frame_start = int(self.follow)
        self.frame_change = int(follow) - int(self.follow)
        self.yaw_delta = yaw - self.last_yaw
        for tick in range(ticks):
            self.capture()
            self.optical_motion = (
                self.vision.motion.state(self.data.time) if self.follow or follow else (0.0, 0.0, 0.0)
            )
            s, ds, _ = self.motion_fraction()
            weight = self.frame_start + self.frame_change * s
            pos = self.reference + s * self.segment_delta
            vel = ds * self.segment_delta
            pos[1] += weight * self.optical_motion[0]
            vel[1] += weight * self.optical_motion[1] + self.frame_change * ds * self.optical_motion[0]
            command = grip(tick * self.dt) if callable(grip) else grip
            normal_acceleration = None
            if vertical_reference is not None:
                pos[2], vel[2], normal_acceleration = vertical_reference(float(self.data.time))
            load = payload(tick * self.dt) if callable(payload) else payload
            gain, rail = (
                (620.0 if soft else 1000.0, 0.0)
                if contact_control is None
                else contact_control(float(self.data.time))
            )
            impedance = None
            if impedance_control is not None:
                control = impedance_control(float(self.data.time))
                impedance = control.impedance
                pos[1] += control.offset
                if control.normal is not None:
                    pos[2], vel[2], normal_acceleration = control.normal
                command = control.grip
                load = control.payload
            super()._step(
                pos,
                vel,
                self.deliver_gripper(command),
                load,
                gain,
                vertical_acceleration=normal_acceleration,
                rail_acceleration=rail,
                impedance=impedance,
            )
            self.score_motion(stage)
        self.reference = target.copy()
        self.last_yaw = yaw
        self.follow = follow
        if vertical_reference is not None:
            self.reference[2] = pos[2]
        if stage == "retract":
            if (
                self.loaded is not None
                and np.linalg.norm(self.data.xpos[self.blocks[self.loaded], :2] - FEED) > 0.046
            ):
                self.refill()
