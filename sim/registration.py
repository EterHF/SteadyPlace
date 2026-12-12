"""One placement-level decision, using delivered images and existing robot signals only."""

from functools import partial

import numpy as np

from sim.calibration import POCKET
from sim.policy import FeedbackPlacement, terminal_score
from sim.single import ResidualPlacement, _sample_slots, optical_fit

LIMIT = 0.003
OBS = 10
RESIDUALS = ("residual", "risk")
BALANCED = ("balance", "guard", *RESIDUALS)
OPTIONS = ("anchor", "center", "both", "learned", "active", *BALANCED)
BALANCE_OBS = OBS + 5


def zero_residual(obs):
    return np.zeros(1, dtype=np.float32)


def registration(readings):
    """Camera translation relative to a fixed, surveyed point on the station."""
    good = [(age, y) for age, y in readings if 0.0 <= age <= 0.80 and np.isfinite(y)]
    if len(good) < 3 or min(t for t, _ in good) > 0.40:
        return 0.0, False
    samples = np.array([y for _, y in good]) - POCKET.center[1]
    bias = float(np.median(samples))
    if abs(bias) > 0.010 or np.median(abs(samples - bias)) > 0.0015:
        return 0.0, False
    return bias, True


def witness(vision, support, now, grip, seen):
    points = [
        [float(now - f.stamp), float(f.view.pocket_y)]
        for f in vision.history
        if 0.0 <= now - f.stamp <= 0.80 and getattr(f.view, "pocket_y", None) is not None
    ]
    _, velocity, acceleration = vision.motion.state(now)
    return dict(
        anchor=points,
        y=float(support.center[1]),
        scatter=float(support.scatter),
        age=float(now - support.stamp),
        grip=float(grip[1]) if seen else 0.0,
        seen=bool(seen),
        height=float(2.0 * vision.held_half),
        velocity=float(velocity),
        acceleration=float(acceleration),
    )


def features(p):
    bias, valid = registration(p["anchor"])
    values = [
        p["y"] / 0.020,
        p["scatter"] / 0.006,
        p["age"] / 0.40,
        p["grip"] / 0.012,
        p["seen"],
        bias / 0.010,
        valid,
        p["height"] / 0.085,
        p["velocity"] / 0.45,
        p["acceleration"] / 2.5,
    ]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite visual alignment")
    return np.clip(values, -1.0, 1.0).astype(np.float32)


def prior(obs):
    # Minimize .65*u^2 + .35*(d+u)^2, where d excludes the uncertain part of the offset.
    y = float(obs[0]) * 0.020
    noise = max(0.0015, 1.5 * float(obs[1]) * 0.006)
    d = np.sign(y) * max(0.0, abs(y) - noise)
    return np.array([np.clip(-0.35 * d / LIMIT, -0.85, 0.85)], dtype=np.float32)


def decision(packet, option, actor=None, rng=None):
    if option not in OPTIONS:
        raise ValueError(option)
    bias, valid = registration(packet["anchor"])
    # The directly observed in-hand offset is already in the camera frame.
    # Applying the station correction a second time would introduce a bias.
    used = valid and not packet["seen"] and option != "center"
    correction = bias if used else 0.0
    obs = features(packet)
    action = np.zeros(1, dtype=np.float32)
    physics = None
    if option in ("center", "both", "active"):
        action = prior(obs)
    elif option == "learned":
        if actor is None and rng is None:
            raise ValueError("Evaluation requires a trained alignment policy")
        action = (
            rng.uniform(-1.0, 1.0, 1).astype(np.float32)
            if actor is None
            else actor.act(obs, prior(obs), rng)
        )
    offset = LIMIT * float(action[0])
    if option in BALANCED:
        from sim.balance import plan

        physics = plan(packet, LIMIT * float(prior(obs)[0]), correction)
        offset = physics["offset"]
        if option in RESIDUALS:
            if actor is None and rng is None:
                raise ValueError("Residual evaluation requires a trained actor")
            margin = physics["margin"]
            extra = [offset / LIMIT, (margin or 0.0) / 0.020, margin is not None,
                     physics["confidence"], physics["residual"] / 0.001]
            obs = np.clip(np.r_[obs, extra], -1.0, 1.0).astype(np.float32)
            # The action is a fraction of the observable remaining clearance.
            action = (rng.uniform(-1.0, 1.0, 1).astype(np.float32) if actor is None
                      else actor.act(obs, zero_residual(obs), rng))
            offset += physics["residual"] * float(action[0])
        else:
            action = np.array([offset / LIMIT], dtype=np.float32)
    target = np.clip(packet["y"] - packet["grip"] - correction + offset, -0.018, 0.018)
    return dict(
        packet=packet,
        observation=obs.tolist(),
        action=action.tolist(),
        valid=valid,
        used=used,
        correction=correction,
        target=float(target),
        physics=physics,
        offset_m=offset,
    )


class Guidance:
    """An isolated instance per job. The archived calls are never policy inputs."""

    def __init__(self, option, actor=None, exploration=None):
        self.option, self.actor = option, actor
        self.rng = np.random.default_rng(exploration) if exploration is not None else None
        self.calls = []
        self.rechecks = 0

    def wrap(self, policy):
        cls = {FeedbackPlacement: GuidedFeedback, ResidualPlacement: GuidedSingle}[policy.func]
        return partial(cls, guide=self, **policy.keywords)

    def select(self, packet):
        row = decision(packet, self.option, self.actor, self.rng)
        self.calls.append(row)
        return row

    def verify(self, calls, exploration=None):
        rng = np.random.default_rng(exploration) if exploration is not None else None
        for row in calls:
            if decision(row["packet"], self.option, self.actor, rng) != row:
                raise ValueError("Alignment decision does not replay from sensors")


class Alignment:
    def __init__(self, port, *, guide, **kwargs):
        self.guide = guide
        self.active_view = guide.option in ("active", "guard")
        if guide.option in BALANCED:
            from sim.balance import BalanceMemory

            self.memory = BalanceMemory()
        else:
            self.memory = None
        super().__init__(port, **kwargs)

    def pickup_and_place(self):
        try:
            return super().pickup_and_place()
        finally:
            self.guide.rechecks = self.rechecks

    def alignment(self, vision, support, now, grip, available):
        xy = super().alignment(vision, support, now, grip, available)
        packet = witness(vision, support, now, grip, available)
        if self.memory is not None:
            packet["balance"] = self.memory.observe(vision, now, support, self.base, self.rim)
        call = self.guide.select(packet)
        self.registration = call["correction"]
        xy[1] = call["target"]
        return xy


class GuidedSingle(Alignment, ResidualPlacement):
    pass


class GuidedFeedback(Alignment, FeedbackPlacement):
    def packet(self, now):
        p = super().packet(now)
        # TCP position relative to the corrected optical support. The deliberate
        # recentering command remains visible as a displacement to the SAC.
        p["offset"] += self.registration
        return p


def placement_reward(outcome):
    """Late RGB slot quality relative to the local face AND the tray centre."""
    quality, _ = optical_fit(outcome)
    tops = _sample_slots(outcome, 1.32) if outcome["open_s"] is not None else []
    centered = [max(0.0, 1.0 - abs(float(p[1])) / 0.020) for p in tops if p is not None]
    # Fixed denominator, no credit from occluded frames or a lone ambiguous tag.
    return float(quality + (sum(centered) / 5.0 if len(centered) >= 2 else 0.0) - 1.0)


def transitions(calls, records, stop, end, frames):
    if len(records) > len(calls) or len(calls) - len(records) > 1:
        raise ValueError("Placement record alignment changed")
    samples = []
    for i, call in enumerate(calls):
        finished = i + 1 == len(calls)
        reward = placement_reward(records[i]["outcome"]) if i < len(records) else -2.5
        if finished:
            if stop == "visible_empty" and len(calls) == len(records):
                reward += terminal_score(records[i]["outcome"], frames, end)[0]
            else:
                reward -= 1.0
        samples.append(
            dict(
                observation=call["observation"],
                action=call["action"],
                reward=reward,
                next_observation=None if finished else calls[i + 1]["observation"],
                done=finished,
            )
        )
    return samples
