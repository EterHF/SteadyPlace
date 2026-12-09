"""Deterministic physical cases. Only the simulator and experiment runner read these lists."""

from copy import deepcopy
from itertools import combinations_with_replacement, product

import numpy as np

from sim.model import HOUSEHOLD

PROFILES = ("quiet", "positive", "negative", "multiple")
SINGLE_BATCH = 12
FEEDBACK_BATCH = 8
ALIGNMENT_BATCH = 16


def fixture(cfg, i):
    rng = np.random.default_rng([cfg["seed"], i, 33])
    phase = float((i + rng.random()) * 2 * np.pi / cfg["pairs"])
    seed, noise = map(int, rng.integers(1, 2**31 - 1, size=2))
    return dict(
        seed=seed,
        noise=noise,
        phase=phase,
        sign=1 if i % 2 else -1,
        mount_y_mm=1.0 if i % 4 >= 2 else -1.0,
        gripper_delay_s=0.02 if i % 2 else 0.0,
        mu=0.22,
        tray_mu=0.24,
    )


def exploration_stream(seed, count):
    rng = np.random.default_rng(np.random.SeedSequence([835117, seed]))
    return rng.integers(1, 2**60, size=count, dtype=np.int64).tolist()


def design():

    # Split the multiset first: permutations of one bag of goods cannot cross a split.
    bags = list(combinations_with_replacement(sorted(HOUSEHOLD), 4))
    rng = np.random.default_rng(59367201)
    bags = [bags[i] for i in rng.permutation(len(bags))]
    partitions = {"test": bags[:16], "validation": bags[16:24], "train": bags[24:]}
    placement_rng = np.random.default_rng(1903764)
    permitted = set(partitions["train"])
    sequences = [seq for seq in product(HOUSEHOLD, repeat=4) if tuple(sorted(seq)) in permitted]

    def physical(pool_seed, i, size):
        return dict(fixture(dict(seed=pool_seed, pairs=size), i), period=1.75)

    def case(split, pair, seq, setup, order):
        return dict(key=f"{split}_{pair}_{order}", pair=pair, case=setup, items=list(seq))

    def paired_cases(split, seed):
        jobs = []
        for i, bag in enumerate(partitions[split]):
            items = list(placement_rng.permutation(bag))
            setup = physical(seed, i, len(partitions[split]))
            for order, sequence in (("drawn", items), ("reverse", list(reversed(items)))):
                jobs.append(case(split, f"P{i:02}", sequence, setup, order))
        return jobs

    test = paired_cases("test", 42091537)
    validation = paired_cases("validation", 58204691)
    count = 64 * SINGLE_BATCH
    train = []
    for i in range(count):
        seq = sequences[int(placement_rng.integers(len(sequences)))]
        train.append(case("train", f"T{i:04}", seq, physical(93657102, i, count), "drawn"))
    # Shuffle the independent phase strata before the first learning wave.
    train = [train[i] for i in np.random.default_rng(77103819).permutation(count)]
    return dict(train=train, validation=validation, test=test, object_bags=partitions)


def check_splits(plan):
    splits = ("train", "validation", "test")
    for i, a in enumerate(splits):
        jobs = plan[a]
        bags = {tuple(sorted(j["items"])) for j in jobs}
        if not bags <= {tuple(x) for x in plan["object_bags"][a]}:
            raise ValueError("Case is in the wrong object-composition partition")
        for b in splits[i + 1 :]:
            if bags & {tuple(sorted(j["items"])) for j in plan[b]}:
                raise ValueError("A package multiset crossed the split")
            for tag in ("seed", "noise"):
                if {j["case"][tag] for j in jobs} & {j["case"][tag] for j in plan[b]}:
                    raise ValueError("A physical or optical seed crossed the split")
    for name, count in (("train", 64 * SINGLE_BATCH), ("validation", 16), ("test", 32)):
        if len({j["key"] for j in plan[name]}) != count:
            raise ValueError("Incomplete registered case list")


TEST_FORCES = {
    "quiet": [],
    "positive": [[0.32, 0.46, 2.4]],
    "negative": [[0.32, 0.46, -2.4]],
    "multiple": [[0.25, 0.115, 3.2], [0.49, 0.135, -2.8], [0.775, 0.12, 3.0]],
}


def scenario(job, profile, index):
    job = deepcopy(job)
    rng = np.random.default_rng([5021361, index])
    train = profile == "train"
    ood = profile == "shift"
    if train or ood:
        case = job["case"]
        case["period"] = float(rng.uniform(1.74, 2.14)) if train else 1.93
        case["mu"] = float(rng.uniform(0.20, 0.31)) if train else 0.20
        case["tray_mu"] = case["mu"] + 0.02
        payload = [
            [float(rng.uniform(0.85, 1.15)), float(rng.uniform(-0.002, 0.002))] for _ in job["items"]
        ]
        modulation = [
            float(rng.uniform(0.02, 0.095)),
            float(rng.uniform(1.0, 2.0)),
            float(rng.uniform(0.0, 6.28)),
        ]
        delay = int(rng.choice([80, 100, 120])) if train else 150
        drop = 0.008 if train else 0.015
    else:
        payload, modulation, delay, drop = [], [0.0, 0.0, 0.0], 100, 0.0
    if train:
        sign = float(rng.choice([-1.0, 1.0]))
        kind = int(rng.integers(4))
        forces = []
        if kind in (1, 2):
            forces = [
                [
                    float(rng.uniform(0.23, 0.39)),
                    float(rng.uniform(0.30, 0.54)),
                    sign * float(rng.uniform(1.0, 3.0)),
                ]
            ]
        if kind == 3:
            forces = [
                [
                    float(t + rng.uniform(-0.04, 0.04)),
                    float(rng.uniform(0.08, 0.14)),
                    float(rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 3.5)),
                ]
                for t in (0.29, 0.53, 0.77)
            ]
    elif ood:
        forces = [[0.225, 0.11, -2.9], [0.605, 0.26, 2.25]]
    else:
        forces = TEST_FORCES[profile]
    return dict(
        job=job,
        profile=profile,
        plant=dict(payload=payload, modulation=modulation, delay_ms=delay, drop=drop, forces=forces),
    )


def schedule():
    plan = design()
    check_splits(plan)
    # Test bags remain disjoint from every training permutation, including the published single-action SAC.
    original = []
    for i, old in enumerate(plan["test"]):
        job = deepcopy(old)
        job["case"] = dict(fixture(dict(seed=63170491, pairs=16), i // 2), period=1.75)
        original.append(job)
    previous = [scenario(j, p, 30000 + i) for i, j in enumerate(original) for p in (*PROFILES, "shift")]
    feedback = [scenario(j, "train", i) for i, j in enumerate(plan["train"][:256])]
    # Camera translation is a continuous independent fixture perturbation, never a policy input.
    bias = np.random.default_rng(392551)
    alignment = []
    for i, job in enumerate(plan["train"][256:512]):
        case = scenario(job, "train", 40000 + i)
        case["job"]["case"]["sign"] = float(bias.uniform(-8.0, 8.0) / 5.0)
        alignment.append(case)
    fresh = []
    order = np.random.default_rng(5089206)
    for j, bag in enumerate(plan["object_bags"]["test"]):
        items = order.permutation(bag).tolist()
        env = dict(
            fixture(dict(seed=41594623, pairs=16), j),
            period=1.75,
            sign=float(bias.uniform(-8.0, 8.0) / 5.0),
        )
        for reverse in (False, True):
            i = 2 * j + int(reverse)
            job = deepcopy(plan["test"][i])
            job.update(case=env, items=items[::-1] if reverse else items)
            for profile in (*PROFILES, "shift"):
                fresh.append(scenario(job, profile, 50000 + i))
    for key in ("noise", "seed"):
        if {c["job"]["case"][key] for c in alignment + previous + feedback} & {
            c["job"]["case"][key] for c in fresh
        }:
            raise ValueError("A physical or optical seed crossed the split")
    return dict(single=plan["train"], train=feedback, alignment=alignment, test=previous, fresh=fresh)
