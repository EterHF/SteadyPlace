"""External case lists, independent random streams, and frozen comparisons."""
from itertools import combinations_with_replacement, product
import numpy as np

TRAIN_SEEDS = (419, 793, 1259)
WAVES = 64
JOBS_PER_WAVE = 12
DELAYS_MS = (100, 150, 200)
PLANNER_MODES = ("baseline", "fixed_split", "offset", "timing", "joint", "matched_wait")
# Five candidate settings per control family, each evaluated on the same validation cases.
CONSTANTS = ((0., 0., 0.), (-.75, 0., -.75), (.75, 0., -.75),
             (0., -.60, .50), (0., .60, .50))
ANALYTIC_SETTINGS = ((1., 0., 0.), (.55, 0., -.35), (1.35, 0., .35),
                     (1., -.30, -.20), (1., .30, -.20))


def select_analytic(base, index):
    gain, velocity_bias, opening_bias = ANALYTIC_SETTINGS[index]
    return np.clip(base * gain + [0., velocity_bias, opening_bias], -1., 1.)


def exploration_stream(seed, count):
    rng = np.random.default_rng(np.random.SeedSequence([835117, seed]))
    return rng.integers(1, 2**60, size=count, dtype=np.int64).tolist()


def design():
    from sim.capacity_design import fixture
    from sim.household_objects import HOUSEHOLD

    # Split the multiset first: permutations of one bag of goods cannot cross a split.
    bags = list(combinations_with_replacement(sorted(HOUSEHOLD), 4))
    rng = np.random.default_rng(59367201)
    bags = [bags[i] for i in rng.permutation(len(bags))]
    partitions = {"test": bags[:16], "validation": bags[16:24], "train": bags[24:]}
    placement_rng = np.random.default_rng(1903764)
    permitted = set(partitions["train"])
    sequences = [seq for seq in product(HOUSEHOLD, repeat=4) if tuple(sorted(seq)) in permitted]

    def physical(pool_seed, i, size):
        return dict(fixture(dict(seed=pool_seed, pairs=size), i), height=4, period=1.75)

    def case(split, pair, seq, setup, order):
        return dict(key=f"{split}_{pair}_{order}", pair=pair, ordering=order, count=4,
                    case=setup, family="household", speed="low", items=list(seq))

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
    count = WAVES * JOBS_PER_WAVE
    train = []
    for i in range(count):
        seq = sequences[int(placement_rng.integers(len(sequences)))]
        train.append(case("train", f"T{i:04}", seq, physical(93657102, i, count), "drawn"))
    # Shuffle the independent phase strata before the first learning wave.
    train = [train[i] for i in np.random.default_rng(77103819).permutation(count)]
    exploration = {str(seed): exploration_stream(seed, count) for seed in TRAIN_SEEDS}
    return dict(train=train, validation=validation, test=test, object_bags=partitions,
                exploration=exploration, train_seeds=list(TRAIN_SEEDS), waves=WAVES,
                jobs_per_wave=JOBS_PER_WAVE, delays_ms=list(DELAYS_MS))


def check_splits(plan):
    splits = ("train", "validation", "test")
    for i, a in enumerate(splits):
        jobs = plan[a]
        bags = {tuple(sorted(j["items"])) for j in jobs}
        if not bags <= {tuple(x) for x in plan["object_bags"][a]}:
            raise ValueError("Case is in the wrong object-composition partition")
        for b in splits[i+1:]:
            if bags & {tuple(sorted(j["items"])) for j in plan[b]}:
                raise ValueError("A package multiset crossed the split")
            for tag in ("seed", "noise"):
                if {j["case"][tag] for j in jobs} & {j["case"][tag] for j in plan[b]}:
                    raise ValueError("A physical or optical seed crossed the split")
    for name, count in (("train", WAVES*JOBS_PER_WAVE), ("validation", 16), ("test", 32)):
        if len({j["key"] for j in plan[name]}) != count:
            raise ValueError("Incomplete registered case list")


def evaluations(plan, modes):
    return [dict(key=f"{mode}_{delay}_{job['key']}", mode=mode, delay_ms=delay, job=job)
            for job in plan["test"] for delay in plan["delays_ms"] for mode in modes]
