"""Paired fitted values for the execution tolerance of the fourth placement."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sim.learn_baselines import snapshot_placement, train_actor, write_json
from sim.placement_study import match_clock, read_json, rollout
from sim.residual_task import MAX_OFFSET_M, MAX_SHIFT_S, ResidualEnv, STACK_SUCCESS_REWARD, STATE_SIZE, make_prefix


ZERO = np.zeros(2, dtype=np.float32)
GRID = np.array(list(product(np.linspace(-1., 1., 9), repeat=2)), dtype=np.float32)
DISCOUNT = 0.99


def settings(config):
    return read_json(config["protocol"])["tolerance"]


def noise_radius(spec):
    radius = np.array([spec["offset_mm"] / (MAX_OFFSET_M * 1000),
                       spec["timing_ms"] / (MAX_SHIFT_S * 1000)])
    if not np.all((0 < radius) & (radius < 1)):
        raise ValueError("Placement errors must fit inside the permitted residual range")
    return radius


def fourth_action(center, error, radius):
    # Reserve the same error margin for every commanded action, including SAC.
    return np.clip(center, -1, 1) * (1 - radius) + error


class ExecutionNoiseEnv(ResidualEnv):
    def __init__(self, snapshots, *, radius, error=None):
        super().__init__(snapshots)
        self.radius = radius
        self.error = error

    def step(self, action):
        if self.placement is not None and self.placement.layer == 3:
            error = self.np_random.uniform(-self.radius, self.radius) if self.error is None else self.error
            action = fourth_action(action, error, self.radius)
        return super().step(action)


def collect_case(item, *, radius):
    snapshot, seed = item
    rng = np.random.default_rng(seed)
    env = ResidualEnv([snapshot])
    first, _ = env.reset(options={"case_index": 0})
    branches = []
    for a3 in np.vstack((ZERO, rng.uniform(-1, 1, (2, 2)))):
        env.restore(snapshot)
        second, reward, done, _, _ = env.step(a3)
        if done:
            raise RuntimeError("The third layer must produce a fourth-layer state")
        branch = snapshot_placement(env.run, env.placement, env.layers)
        trials = []
        for center in np.vstack((ZERO, rng.uniform(-1, 1, (2, 2)))):
            error = rng.uniform(-radius, radius)
            returns, successes = [], []
            for perturbation in (ZERO, error, -error):
                env.restore(branch)
                _, r4, done, _, info = env.step(fourth_action(center, perturbation, radius))
                if not done:
                    raise RuntimeError("The fourth layer must end the episode")
                returns.append(r4)
                successes.append(info["success"])
            trials.append({"center": center.tolist(), "returns": returns, "success": successes})
        branches.append({"a3": a3.tolist(), "o4": second.tolist(), "r3": reward, "trials": trials})
    return {"case": snapshot["case"], "o3": first.tolist(), "branches": branches}


def collect(config):
    spec = settings(config)
    snapshots = read_json(config["bank"])["train"]
    if "cases" in config:
        # A small smoke run still needs distinct motion groups for cross-fitting.
        snapshots = snapshots[::3][:config["cases"]]
    seeds = range(spec["collection_seed"], spec["collection_seed"] + len(snapshots))
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        rows = list(pool.map(partial(collect_case, radius=noise_radius(spec)), zip(snapshots, seeds, strict=True)))
    decisions = sum(1 + sum(len(t["returns"]) for t in branch["trials"])
                    for row in rows for branch in row["branches"])
    budget = read_json(config["protocol"])["physics_budget"]
    if "cases" not in config and decisions != budget:
        raise RuntimeError(f"Expected {budget} physical decisions, executed {decisions}")
    write_json(Path("branches.json"), {"decisions": decisions, "rows": rows})
    print(f"Collected {decisions} physical decisions in {len(rows)} initial states.", flush=True)


def value_net(outputs):
    return nn.Sequential(nn.Linear(STATE_SIZE + 2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                         nn.Linear(64, outputs))


class ValueModel:
    def __init__(self, record):
        self.net = value_net(record["outputs"])
        self.net.load_state_dict(record["weights"])
        self.net.eval()
        self.mean = record["mean"]
        self.scale = record["scale"]

    def __call__(self, features):
        with torch.inference_mode():
            x = torch.as_tensor(features, dtype=torch.float32)
            return self.net(((x - self.mean) / self.scale).clamp(-8, 8)).numpy()


def train_value(features, targets, seed, epochs, *, probability=False):
    torch.manual_seed(seed)
    x = torch.as_tensor(features, dtype=torch.float32)
    y = torch.as_tensor(targets, dtype=torch.float32)
    center = x.mean(dim=0)
    scale = x.std(dim=0, unbiased=False).clamp(min=0.10)
    x = ((x - center) / scale).clamp(-8, 8)
    net = value_net(y.shape[-1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.002)
    for _ in range(epochs):
        for indices in torch.randperm(len(x)).split(64):
            pred = net(x[indices])
            expected = y[indices]
            if probability:
                loss = nn.functional.smooth_l1_loss(pred[:, :2], expected[:, :2], beta=0.35)
                loss += nn.functional.binary_cross_entropy_with_logits(pred[:, 2:], expected[:, 2:])
            else:
                loss = nn.functional.smooth_l1_loss(pred, expected, beta=0.35)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return {"weights": net.state_dict(), "mean": center, "scale": scale, "outputs": y.shape[-1]}


def final_scores(predictions):
    probability = 1 / (1 + np.exp(-np.clip(predictions[..., 2:], -35, 35)))
    return predictions[..., :2] + STACK_SUCCESS_REWARD * probability


def fit(config):
    torch.set_num_threads(1)
    data = read_json(config["branches"])
    rows = data["rows"]
    groups = [(r["case"]["period_s"], r["case"]["start_phase_deg"]) for r in rows]
    group_ids = {key: i for i, key in enumerate(sorted(set(groups)))}
    groups = np.array([group_ids[key] for key in groups])
    first = np.array([[r["o3"] + b["a3"] for b in r["branches"]] for r in rows])
    second = np.array([[[b["o4"] + t["center"] for t in b["trials"]] for b in r["branches"]] for r in rows])
    r3 = np.array([[b["r3"] for b in r["branches"]] for r in rows])
    r4 = np.array([[[t["returns"] for t in b["trials"]] for b in r["branches"]] for r in rows])
    success = np.array([[[t["success"] for t in b["trials"]] for b in r["branches"]] for r in rows])
    # Use the same terminal reward in every method. Separate its success
    # component for probability estimation, then add it back with the SAC weight.
    shaping = r4 - STACK_SUCCESS_REWARD * success
    labels = np.stack((shaping[..., 0], shaping[..., 1:].mean(axis=-1),
                       success[..., 0], success[..., 1:].mean(axis=-1)), axis=-1)
    logged = np.stack((r4[..., 0], r4[..., 1:].mean(axis=-1)), axis=-1)
    seed, epochs = config["seed"], config.get("epochs", 100)

    def fit_final(selected, model_seed):
        return train_value(second[selected].reshape(-1, STATE_SIZE + 2), labels[selected].reshape(-1, 4),
                           model_seed, epochs, probability=True)

    folds = np.array_split(np.random.default_rng(seed).permutation(len(group_ids)), 3)
    if any(not len(fold) for fold in folds):
        raise ValueError("At least three motion groups are needed for cross-fitting")
    leaves = np.empty((*r3.shape, 2))
    for index, fold in enumerate(folds):
        held = np.isin(groups, fold)
        predictor = ValueModel(fit_final(~held, seed + index + 1))
        choices = final_scores(predictor(second[held])).argmax(axis=-2)
        leaves[held] = np.take_along_axis(logged[held], choices[..., None, :], axis=-2).squeeze(-2)
    targets = r3[..., None] + DISCOUNT * leaves
    torch.save({"third": train_value(first.reshape(-1, STATE_SIZE + 2), targets.reshape(-1, 2), seed, epochs),
                "fourth": fit_final(np.ones(len(rows), dtype=bool), seed + 41)}, "policy.pt")
    write_json(Path("training.json"), {"seed": seed, "decisions": data["decisions"], "cases": len(rows),
                                       "crossfit_folds": len(folds), "success_reward": STACK_SUCCESS_REWARD,
                                       "epochs": epochs})
    print(f"Fitted shared nominal and tolerance targets with seed {seed}.", flush=True)


def train_sac(config):
    bank = read_json(config["bank"])
    constructor = partial(ExecutionNoiseEnv, radius=noise_radius(settings(config)))
    train_actor(config, bank["train"], constructor)


class PlacementPolicy:
    def __init__(self, checkpoint):
        self.third = ValueModel(checkpoint["third"])
        self.fourth = ValueModel(checkpoint["fourth"])

    def choose(self, observation, turn, *, fourth_robust, third_robust):
        def scores(actions):
            batch = np.column_stack((np.broadcast_to(observation, (len(actions), STATE_SIZE)), actions))
            if turn == 0:
                return self.third(batch)[:, int(third_robust)]
            return final_scores(self.fourth(batch))[:, int(fourth_robust)]

        grid_scores = scores(GRID)
        center = GRID[grid_scores.argmax()]
        fine = np.clip(center + GRID / 4, -1, 1)
        return fine[scores(fine).argmax()]


def init_evaluation(config):
    from stable_baselines3 import SAC

    global policies, radius
    torch.set_num_threads(1)
    radius = noise_radius(settings(config))
    checkpoint = torch.load(Path(config["fitted"]) / "policy.pt", map_location="cpu", weights_only=True)
    model = PlacementPolicy(checkpoint)
    actor = SAC.load(Path(config["sac"]) / "policy.zip", device="cpu")
    policies = {
        "feedforward": lambda obs, turn: ZERO,
        "nominal_q": partial(model.choose, fourth_robust=False, third_robust=False),
        "fourth_robust_q": partial(model.choose, fourth_robust=True, third_robust=False),
        "anticipatory_q": partial(model.choose, fourth_robust=True, third_robust=True),
        "sac": lambda obs, turn: actor.predict(obs, deterministic=True)[0],
    }


def evaluate_case(item):
    index, snapshot = item
    sign = -1 if index % 4 < 2 else 1
    probe = radius * [sign, 1]
    errors = {"clean": ZERO}
    if snapshot["case"]["condition"] == "low_friction":
        errors.update(early=-probe, late=probe)
    env = ExecutionNoiseEnv([snapshot], radius=radius, error=ZERO)
    methods = {}
    for label, error in errors.items():
        env.error = error
        decisions = {name: rollout(env, policy) for name, policy in policies.items()}
        match_clock(decisions.values())
        methods[label] = decisions
    return {"case": snapshot["case"], "results": methods}


def evaluate(config):
    snapshots = read_json(config["bank"])[config["split"]]
    if "cases" in config:
        snapshots = snapshots[:config["cases"]]
    fitted = read_json(Path(config["fitted"]) / "training.json")
    sac = read_json(Path(config["sac"]) / "training.json")
    if fitted["seed"] != sac["seed"] or fitted["decisions"] != sac["decisions"]:
        raise ValueError("Learning seeds and physical decision budgets must match")
    with ProcessPoolExecutor(max_workers=config["workers"], initializer=init_evaluation, initargs=(config,)) as pool:
        cases = list(pool.map(evaluate_case, enumerate(snapshots)))
    write_json(Path("summary.json"), {"seed": sac["seed"], "decisions": sac["decisions"],
                                      "split": config["split"], "cases": cases})
    for scenario in ("clean", "early", "late"):
        for condition in ("low_friction", "periodic"):
            records = [r["results"][scenario] for r in cases if r["case"]["condition"] == condition
                       and scenario in r["results"]]
            if records:
                print(scenario, condition, len(records),
                      {name: sum(r[name]["metrics"]["success"] for r in records) for name in records[0]}, flush=True)


def scan_branch(item, *, radius):
    phase, offset = item
    case = {"period_s": 1.385, "start_phase_deg": phase, "surface_friction": [0.22, 0.24],
            "condition": "low_friction"}
    env = ResidualEnv([make_prefix(case)])
    env.reset(options={"case_index": 0})
    env.step([offset, 0.0])
    branch = snapshot_placement(env.run, env.placement, env.layers)
    axis = np.linspace(-1, 1, 5)
    successes = []
    for marker in product(axis, repeat=2):
        env.restore(branch)
        _, _, terminal, _, info = env.step(np.array(marker) * radius)
        if not terminal:
            raise RuntimeError("A local four-layer probe must terminate")
        successes.append(info["success"])
    return {"case": case, "third_offset_mm": offset * MAX_OFFSET_M * 1000,
            "success": np.array(successes).reshape(5, 5).tolist()}


def scan(config):
    spec = settings(config)
    variants = ((52, 0), (52, -1), (196, 0), (196, 1))
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(partial(scan_branch, radius=noise_radius(spec)), variants))
    write_json(Path("scan.json"), {"offset_axis_mm": np.linspace(-spec["offset_mm"], spec["offset_mm"], 5).tolist(),
                                   "timing_axis_ms": np.linspace(-spec["timing_ms"], spec["timing_ms"], 5).tolist(),
                                   "development_only": True, "cases": rows})


if __name__ == "__main__":
    config = read_json("config.json")
    {"collect": collect, "fit": fit, "sac": train_sac, "evaluate": evaluate, "scan": scan}[config["stage"]](config)
