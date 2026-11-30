"""Learn to use short causal tray and stack motion histories for placement."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np

from sim.learn_baselines import snapshot_placement, train_actor, write_json
from sim.placement_study import match_clock, read_json, rollout, test_cases
from sim.residual_task import FIRST_CONTROLLED_LAYER, ResidualEnv, STATE_SIZE, make_residual_run
from sim.stack import BLOCK_WIDTH


FRAMES = 6
FEATURES = 6
HISTORY_WIDTH = 2 * FRAMES * FEATURES
SLIP_SCALE_M = 0.020
VARIANTS = ("instant", "history", "forecast")


def history_prefix(case, *, spec):
    run = make_residual_run(case)
    layers = [run.place(0)]
    history, future = [], []
    stride = round(spec["period_s"] / run.dt)
    latency = round(spec["latency_s"] / run.dt)
    camera_ticks = stride * np.arange(1, FRAMES + 1)
    last_arrival = int(camera_ticks[-1] + latency)
    future_ticks = last_arrival + stride * np.arange(FRAMES + 1)
    rng = np.random.default_rng([spec["seed"], round(case["period_s"] * 1e6),
                                 round(case["start_phase_deg"] * 1e3)])

    for layer in range(FIRST_CONTROLLED_LAYER):
        start = run.data.time
        previous_speed = run.tray_velocity
        samples, label_samples = [], []

        def observe(run, label):
            nonlocal previous_speed
            tick = round((run.data.time - start) / run.dt)
            if tick not in camera_ticks and tick not in future_ticks:
                return
            positions = run.data.xpos[run.blocks[:layer + 1], 1]
            tray = run.data.xpos[run.tray, 1]
            offsets = np.diff(np.r_[tray, positions])
            if tick in future_ticks:
                label_samples.append(offsets)
                return
            speed = run.tray_velocity
            acceleration = (speed - previous_speed) / (stride * run.dt)
            previous_speed = speed
            # A timestamped camera proxy. Noise on each visible block position
            # is added before taking differences with the tray or lower block.
            place_noise = rng.normal(0, spec["position_noise_mm"] * 0.001, len(positions))
            observed_offsets = np.diff(np.r_[tray, positions + place_noise])
            tilt = run.data.xmat[run.blocks[:layer + 1], 5]
            tilt += rng.normal(0, np.radians(spec["tilt_noise_deg"]), len(tilt))
            p = np.zeros(2)
            q = np.zeros(2)
            p[:layer + 1] = observed_offsets / BLOCK_WIDTH
            q[:layer + 1] = tilt / 0.2
            samples.append([acceleration / 2.5, speed / 0.5, *p, *q])

        run.on_step = observe
        placement = run.prepare_placement(layer + 1)
        run.on_step = None
        if len(samples) != FRAMES or len(label_samples) != FRAMES + 1:
            raise RuntimeError("Early motion observation window did not fit the pickup sequence")
        history.extend(samples)
        measured = np.stack(label_samples)
        future.append(float(np.clip(np.max(np.abs(measured - measured[0])) / SLIP_SCALE_M, 0, 2)))
        if layer + 1 < FIRST_CONTROLLED_LAYER:
            layers.append(run.complete_placement(placement))
    return {"case": case, **snapshot_placement(run, placement, layers),
            "history": np.clip(np.ravel(history), -8, 8).tolist(), "future_slip": future}


def forecasts(rows, selected):
    x = np.asarray([r["history"] for r in rows]).reshape(-1, 2, FRAMES * FEATURES)
    y = np.asarray([r["future_slip"] for r in rows])
    mean = x[selected].mean(axis=0)
    scale = x[selected].std(axis=0).clip(min=0.05)
    features = (x - mean) / scale
    intercept = y[selected].mean(axis=0)
    predictions = []
    # Fit each future response only from that layer's earlier sample window.
    for layer in range(2):
        x_train = features[selected, layer]
        coefficients = np.linalg.solve(x_train.T @ x_train + 5.0 * np.eye(features.shape[-1]),
                                       x_train.T @ (y[selected, layer] - intercept[layer]))
        predictions.append(intercept[layer] + features[:, layer] @ coefficients)
    return np.clip(np.column_stack(predictions), 0, 2)


def prepare(config):
    protocol = read_json(config["protocol"])
    original = read_json(config["bank"])
    train_cases = [s["case"] for s in original["train"]]
    evaluation_cases = test_cases(protocol, extra_friction=True)
    if "cases" in config:
        train_cases = train_cases[:config["cases"] * 3]
        evaluation_cases = []
        validation = original["validation"][:config["cases"] * 2]
        for low, nominal in zip(validation[::2], validation[1::2], strict=True):
            evaluation_cases.extend((low["case"], nominal["case"],
                                     {**low["case"], "condition": "intermediate_friction",
                                      "surface_friction": protocol["history_extra_friction"]}))
    capture = partial(history_prefix, spec=protocol["history"])
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        rows = list(pool.map(capture, [*train_cases, *evaluation_cases]))
    bank = assemble_history_bank(rows, original, len(train_cases), protocol["history"])
    write_json(Path("history_bank.json"), bank)


def assemble_history_bank(rows, original, train_count, spec):
    originals = {(s["case"]["period_s"], s["case"]["start_phase_deg"], s["case"]["condition"],
                  tuple(s["case"]["surface_friction"] or ())): s
                 for s in [*original["train"], *original["test"]]}
    for row in rows:
        c = row["case"]
        key = (c["period_s"], c["start_phase_deg"], c["condition"], tuple(c["surface_friction"] or ()))
        if key in originals:
            changed = [k for k in ("state", "layers", "placement") if row[k] != originals[key][k]]
            if changed:
                raise RuntimeError(f"History prefix differs from archived {changed} for {c}")

    train_mask = np.arange(len(rows)) < train_count
    groups = [(r["case"]["period_s"], r["case"]["start_phase_deg"]) for r in rows]
    motion_groups = {key: i for i, key in enumerate(sorted(set(groups[:train_count])))}
    group_ids = np.array([motion_groups.get(g, -1) for g in groups])
    if np.any(group_ids[~train_mask] >= 0):
        raise ValueError("Forecast training and test motion groups overlap")
    if len(motion_groups) < 3:
        raise ValueError("Forecast training requires at least three motion groups")
    predictions = forecasts(rows, train_mask)
    # Train policies on predictions produced without their own motion group.
    for hold in np.array_split(np.arange(len(motion_groups)), 3):
        select = np.isin(group_ids, hold)
        predictions[select] = forecasts(rows, train_mask & ~select)[select]
    for row, prediction in zip(rows, predictions, strict=True):
        row["forecast"] = prediction.tolist()

    target = np.asarray([r["future_slip"] for r in rows])
    mean_train = target[:train_count].mean(axis=0)
    test_targets = target[train_count:]
    mae_mm = np.abs(predictions[train_count:] - test_targets).mean(axis=0) * SLIP_SCALE_M * 1000
    constant_mae_mm = np.abs(mean_train - test_targets).mean(axis=0) * SLIP_SCALE_M * 1000
    return {"train": rows[:train_count], "test": rows[train_count:], "history_spec": spec,
            "forecast_mae_mm": mae_mm.tolist(), "constant_mae_mm": constant_mae_mm.tolist()}


class ContactHistoryEnv(ResidualEnv):
    def __init__(self, snapshots, *, variant):
        super().__init__(snapshots)
        self.variant = variant
        self.context = np.zeros(HISTORY_WIDTH + 2, dtype=np.float32)
        self.observation_space = gym.spaces.Box(-8., 8., (STATE_SIZE + self.context.size,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        index = options["case_index"] if options is not None else self.np_random.integers(len(self.snapshots))
        row = self.snapshots[index]
        context = row.get("substitute", row)
        self.context.fill(0)
        if self.variant in ("history", "forecast"):
            self.context[:HISTORY_WIDTH] = context["history"]
        if self.variant == "forecast":
            self.context[HISTORY_WIDTH:] = context["forecast"]
        return super().reset(options={"case_index": index})

    def observe(self):
        return np.concatenate((super().observe(), self.context))


def train(config):
    constructor = partial(ContactHistoryEnv, variant=config["variant"])
    train_actor(config, read_json(config["history_bank"])["train"], constructor)


def init_evaluation(config):
    from stable_baselines3 import SAC
    import torch

    global models
    torch.set_num_threads(1)
    models = {variant: SAC.load(Path(config["models"][variant]) / "policy.zip", device="cpu") for variant in VARIANTS}


def evaluate_case(pair):
    snapshot, other = pair
    results = {"feedforward": rollout(ResidualEnv([snapshot]), lambda observation, turn: np.zeros(2))}
    for method in (*VARIANTS, "forecast_shuffled"):
        variant = "forecast" if method == "forecast_shuffled" else method
        supplied = {**snapshot, "substitute": other} if method == "forecast_shuffled" else snapshot
        env = ContactHistoryEnv([supplied], variant=variant)
        results[method] = rollout(env, lambda obs, turn: models[variant].predict(obs, deterministic=True)[0])
    match_clock(results.values())
    return {"case": snapshot["case"], "history_source_when_shuffled": other["case"], "methods": results}


def evaluate(config):
    bank = read_json(config["history_bank"])
    training = [read_json(Path(config["models"][v]) / "training.json") for v in VARIANTS]
    if len({(r["seed"], r["decisions"]) for r in training}) != 1:
        raise ValueError("History baselines must share the training seed and budget")
    grouped = {}
    for row in bank["test"]:
        c = row["case"]
        grouped.setdefault((c["period_s"], c["start_phase_deg"]), []).append(row)
    pairs = []
    for rows in grouped.values():
        if len(rows) != 3:
            raise ValueError("Expected three surfaces under the same tray motion")
        pairs.extend(zip(rows, rows[1:] + rows[:1], strict=True))
    with ProcessPoolExecutor(max_workers=config["workers"], initializer=init_evaluation, initargs=(config,)) as pool:
        results = list(pool.map(evaluate_case, pairs))
    write_json(Path("summary.json"), {"cases": results, "training": training, "history_spec": bank["history_spec"],
                                      "forecast_mae_mm": bank["forecast_mae_mm"],
                                      "constant_mae_mm": bank["constant_mae_mm"]})


if __name__ == "__main__":
    config = read_json("config.json")
    {"prepare": prepare, "train": train, "evaluate": evaluate}[config["stage"]](config)
