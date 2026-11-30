"""Third- and fourth-layer residual control with a fixed station timetable."""

import gymnasium as gym
import numpy as np

from sim.evaluate_contact_refinement import METHODS
from sim.learn_baselines import restore_placement, snapshot_placement
from sim.release_experiments import make_run
from sim.stack import BLOCK_COUNT, BLOCK_WIDTH, OPEN_LEAD_S, TABLE_Z
from sim.tracking_stack import TrackingStackRun


FIRST_CONTROLLED_LAYER = 2
MAX_OFFSET_M = 0.008
MAX_SHIFT_S = 0.12
STACK_SUCCESS_REWARD = 3.0
CANDIDATES = np.array([(0.0, 0.0), (-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)],
                      dtype=np.float32)
PREVIEW_OFFSETS_S = np.array([-0.18, -0.12, 0.0, 0.12, 0.24, 0.40])
STATE_SIZE = 6 + len(PREVIEW_OFFSETS_S) + 10 * BLOCK_COUNT
TRACKING = METHODS["higher_mass_with_damping"]


def make_residual_run(case):
    return make_run(case, controller=TrackingStackRun, **TRACKING)


def make_prefix(case):
    run = make_residual_run(case)
    layers = [run.place(i) for i in range(FIRST_CONTROLLED_LAYER)]
    placement = run.prepare_placement(FIRST_CONTROLLED_LAYER)
    return {"case": case, **snapshot_placement(run, placement, layers)}


class ResidualEnv(gym.Env):
    """A bounded placement action, with a propagated stack state at the next decision."""

    def __init__(self, snapshots, *, run=None):
        self.snapshots = snapshots
        self.run = make_residual_run(snapshots[0]["case"]) if run is None else run
        joints = self.run.model.body_jntadr[self.run.blocks]
        self.dofs = self.run.model.jnt_dofadr[joints][:, None] + np.arange(6)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-8.0, 8.0, shape=(STATE_SIZE,), dtype=np.float32)
        self.placement = None
        self.layers = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        index = options["case_index"] if options is not None else self.np_random.integers(len(self.snapshots))
        root = self.snapshots[index]
        case = root["case"]
        run = self.run
        run.period = case["period_s"]
        run.omega = 2 * np.pi / run.period
        run.tray_phase = np.radians(case["start_phase_deg"])
        cube_mu, tray_mu = case["surface_friction"] or (0.46, 0.48)
        run.model.geom_friction[run.cubes, 0] = cube_mu
        run.model.geom_friction[run.supports[0], 0] = tray_mu
        return self.restore(root), {}

    def restore(self, snapshot):
        self.placement = restore_placement(self.run, snapshot)
        self.layers = list(snapshot["layers"])
        return self.observe()

    def observe(self):
        run = self.run
        layer = self.placement.layer
        now = run.data.time
        phase = run.omega * now + run.tray_phase
        tray = run.data.xpos[run.tray]
        position = run.data.xpos[run.blocks] - [tray[0], tray[1], TABLE_Z]
        position[:, :2] /= BLOCK_WIDTH
        position[:, 2] = (position[:, 2] - (np.arange(BLOCK_COUNT) + 0.5) * BLOCK_WIDTH) / BLOCK_WIDTH
        velocity = run.data.qvel[self.dofs].copy()
        velocity[:, 1] -= run.tray_velocity
        tilt = run.data.xmat[run.blocks].reshape(BLOCK_COUNT, 3, 3)[:, :2, 2]
        physical = np.column_stack((position, velocity[:, :3] / 0.25, tilt / 0.2, velocity[:, 3:5] / 3.0))
        physical[layer + 1:] = 0.0
        command = [np.sin(phase), np.cos(phase), (run.period - 1.44) / 0.1,
                   run.tray_velocity / 0.5, run.data.qpos[run.slide_q] / 0.105,
                   float(layer == BLOCK_COUNT - 1)]
        preview = [run.reference_acceleration(now + OPEN_LEAD_S + dt) / 2.5 for dt in PREVIEW_OFFSETS_S]
        return np.clip(np.r_[command, preview, physical.ravel()], -8, 8).astype(np.float32)

    def step(self, action):
        if self.placement is None:
            raise RuntimeError("Reset is required before another placement")
        lateral, phase_shift = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        run = self.run
        current = self.placement.layer
        shift = round(phase_shift * MAX_SHIFT_S / run.dt) * run.dt
        offset = lateral * MAX_OFFSET_M
        placed = run.complete_placement(self.placement, xy_offset=(0.0, offset), descent_shift_s=shift)
        self.layers.append(placed)
        impulse = placed["touch_impulse_ns_100ms"] or 0.0
        reward = -0.05 * min(impulse / 0.15, 2.0) - 0.025 * (abs(lateral) + abs(phase_shift))
        info = {"layer": current + 1, "offset_y_mm": 1000 * offset, "descent_shift_s": shift,
                "success": False}
        if current < BLOCK_COUNT - 1:
            self.placement = run.prepare_placement(current + 1)
            prefix = run.data.xpos[run.blocks[:current + 1]]
            error = np.abs(np.diff(prefix[:, 1])).max()
            reward -= 0.08 * min(error / 0.020, 2.0)
            return self.observe(), float(reward), False, False, info

        slipped = 0.0
        initial = np.diff(run.data.xpos[run.blocks, 1])

        def post_contact(run, label):
            nonlocal slipped
            delta = np.diff(run.data.xpos[run.blocks, 1]) - initial
            slipped = max(slipped, float(np.abs(delta).max()))

        run.on_step = post_contact
        try:
            metrics = run.evaluate_stack(self.layers)
        finally:
            run.on_step = None
        cycle = metrics["post_release_cycle"]
        reward += (STACK_SUCCESS_REWARD * metrics["success"] + 0.40 * cycle["fraction_all_layers_supported"]
                   - 0.30 * min(slipped / 0.020, 2.0)
                   - 0.15 * min(cycle["max_interlayer_offset_mm"] / 20.0, 2.0))
        observation = self.observe()
        self.placement = None
        info.update(success=metrics["success"], metrics=metrics, post_release_slip_mm=1000 * slipped)
        return observation, float(reward), True, False, info
