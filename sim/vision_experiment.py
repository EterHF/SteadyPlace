"""Run the monocular camera pilot and its matched state-feedback reference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import gzip
import json
import multiprocessing
from pathlib import Path
import subprocess

import cv2
import numpy as np

from sim.arm_schedule import ArmPhaseSchedule
from sim.cartesian_tracking import CartesianTrackingRun
from sim.residual_task import TRACKING
from sim.rgb_camera import HEIGHT, WIDTH
from sim.visual_perception import TrackingLost
from sim.visual_stack import VisualStack

ROOT = Path(__file__).resolve().parents[1]
CORNERS = {"minus_minus": (-1, -1), "minus_plus": (-1, 1),
           "plus_minus": (1, -1), "plus_plus": (1, 1)}
METHODS = ("state", "rgb_raw", "rgb_refined")


class StateReference(ArmPhaseSchedule, CartesianTrackingRun):
    pass


def read(path):
    return json.loads((ROOT/path).read_text())


class CameraVideo:
    def __init__(self, path):
        self.path = path
        self.next = 0.
        self.saved = False
        self.pipe = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", "10", "-i", "-",
            "-an", "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def record(self, run, rgb, obs):
        if run.data.time < self.next - 1.e-7:
            return
        self.next += .1
        view = rgb.copy()
        for tag, points in obs.tags.items():
            points = points.round().astype(np.int32)
            cv2.polylines(view, [points], True, (255, 208, 56), 1, cv2.LINE_AA)
            cv2.putText(view, "Tray" if not tag else f"B{(tag+1)//2}",
                        (points[0, 0]-2, points[0, 1]-4), cv2.FONT_HERSHEY_SIMPLEX,
                        .42, (255, 232, 113), 1, cv2.LINE_AA)
        cv2.rectangle(view, (0, 0), (WIDTH, 38), (25, 31, 40), -1)
        cv2.putText(view, f"Input camera   |   {run.data.time:05.2f} s   |   {run.stage}   |   {len(obs.tags)} tags",
                    (16, 25), cv2.FONT_HERSHEY_SIMPLEX, .64, (245, 246, 242), 1, cv2.LINE_AA)
        self.pipe.stdin.write(view.tobytes())
        if not self.saved and run.stage == "4/4  Open gripper":
            cv2.imwrite(str(self.path.with_suffix(".jpg")), cv2.cvtColor(view, cv2.COLOR_RGB2BGR))
            self.saved = True

    def close(self):
        self.pipe.stdin.close()
        if self.pipe.wait():
            raise RuntimeError("ffmpeg failed")


class CameraScores:
    """Evaluation sink only. Its outputs never enter arm decisions."""
    def __init__(self, video):
        self.video = video
        self.landings = []
        self.tray_errors = []

    def on_image(self, run, rgb, obs):
        if self.video:
            self.video.record(run, rgb, obs)
        if run.stage.endswith("Measure handoff"):
            layer = int(run.stage[0])-1
            record = {"layer": layer+1, "visible_tags": sorted(obs.tags)}
            for role, block in (("held", layer), ("support", layer-1)):
                if block >= 0 and block in obs.blocks:
                    pose = obs.blocks[block]
                    delta = pose.center-run.data.xpos[run.blocks[block]]
                    record[role+"_xyz_error_mm"] = (1000*delta).tolist()
            self.landings.append(record)

    def on_step(self, run, label):
        if run.tracker.fit is not None:
            y = run.tracker.state(run.data.time)[0] if run.data.time-run.tracker.last_seen <= .45 else None
            if y is not None:
                self.tray_errors.append(1000*(y-run.data.qpos[run.slide_q]))


def rollout(period, phase, corner, method, video_path=None):
    cv2.setNumThreads(1)
    variant = read("results/stack_target90/selection.json")["variant"]
    cfg = read("configs/stack_target90.json")
    options = dict(tray_phase=np.radians(phase), surface_friction=cfg["friction"], spec=
                   read("configs/placement_study.json")["load_transfer"], tuning=variant["inverse"],
                   schedule=variant["schedule"], **TRACKING)
    result = {"period_s": period, "phase_deg": phase, "corner": corner, "method": method,
              "success": False, "slip_mm": None, "peak_n": None, "finish_s": None}
    with ExitStack() as stack:
        if method == "state":
            run = StateReference(period, **options)
            diag = None
        else:
            video = CameraVideo(video_path) if video_path else None
            if video:
                stack.callback(video.close)
            diag = CameraScores(video)
            shutter = {"blackout": 0., "in_motion_blackout": 3.}.get(method)
            run = VisualStack(period, image_sink=diag.on_image, refine=method != "rgb_raw",
                              blackout_at_s=shutter, **options)
            stack.callback(run.camera.close)
            run.on_step = diag.on_step
        stages = []
        try:
            for layer in range(4):
                placement = run.prepare_placement(layer)
                dy, dt = CORNERS[corner] if layer == 3 else (0, 0)
                stages.append(run.complete_placement(placement,
                    xy_offset=(0., dy*cfg["execution_error"]["offset_mm"]/1000),
                    descent_shift_s=dt*cfg["execution_error"]["timing_ms"]/1000))
            initial = np.diff(run.data.xpos[run.blocks, 1])
            slip = 0.

            def score_cycle(run, label):
                nonlocal slip
                if diag:
                    diag.on_step(run, label)
                slip = max(slip, float(np.max(np.abs(np.diff(run.data.xpos[run.blocks, 1])-initial))))

            run.on_step = score_cycle
            metrics = run.evaluate_stack(stages)
            cycle = metrics["post_release_cycle"]
            result.update(success=bool(metrics["success"]), slip_mm=1000*slip,
                          peak_n=stages[-1]["touch_peak_n_100ms"], finish_s=metrics["task_finished_s"],
                          ordered=cycle["ordered"], support_fraction=cycle["fraction_all_layers_supported"],
                          arm_contact_steps=cycle["arm_contact_steps"])
        except TrackingLost as exc:
            result["tracking_stop"] = str(exc)
            result["stopped_at_s"] = float(run.data.time)
        result["layers"] = [{"grasped": s["grasped"], "lift_height_mm": s["lift_height_mm"],
                             "supported_after_retract": s["supported_after_retract"]} for s in stages]
        if diag:
            errors = np.array(diag.tray_errors)
            result["camera"] = {"frames": run.frames, "tray_detections": run.tray_detections,
                "tray_tracking_rms_mm": float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
                "handoffs": run.events, "pose_errors": diag.landings}
    return result


def pilot_cases(bins):
    # The six phase values are selected by bin index only. No trial outcome is read here.
    spec = read("configs/stack_target90.json")
    n = spec["confirmation_phase_bins"]
    rng = np.random.default_rng(spec["confirmation_phase_seed"])
    for period in spec["periods_s"]:
        phases = (np.arange(n)+rng.uniform(.02, .98, n))*360/n
        for index in bins:
            for corner in CORNERS:
                yield period, round(float(phases[index]), 5), corner


def archive_check(rows):
    with gzip.open(ROOT/"results/stack_target90/confirmation.json.gz", "rt") as f:
        archived = json.load(f)["rows"]
    truth = {(r["case"]["period_s"], r["case"]["start_phase_deg"]): r["trials"]["fixed"]
             for r in archived if r["variant"] == "primary" and r["case"]["condition"] == "low_friction"}
    for row in rows:
        if row["method"] == "state":
            old = truth[row["period_s"], row["phase_deg"]][row["corner"]]
            for key in ("success", "slip_mm", "peak_n", "finish_s"):
                np.testing.assert_allclose(row[key], old[key], rtol=0., atol=1.e-8)


def summarize(rows):
    summary = {}
    for method in dict.fromkeys(r["method"] for r in rows):
        arm = [r for r in rows if r["method"] == method]
        stats = {"successes": sum(r["success"] for r in arm), "n": len(arm)}
        for key in ("slip_mm", "peak_n", "finish_s"):
            values = [r[key] for r in arm if r[key] is not None]
            stats[key] = {"n": len(values), "median": float(np.median(values)) if values else None,
                          "p90": float(np.percentile(values, 90)) if values else None}
        summary[method] = stats
    return summary


def job(args):
    return rollout(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("calibration", "pilot", "crossing", "blackout"), default="calibration")
    parser.add_argument("--output", type=Path, default=Path("runs/vision"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--video", action="store_true", help="Record both camera variants of the calibration case.")
    args = parser.parse_args()
    if args.video and args.suite != "calibration":
        parser.error("--video is for calibration")
    args.output.mkdir(parents=True, exist_ok=True)
    phase_bins = {"pilot": (0, 12), "crossing": (6, 18)}
    cases = (list(pilot_cases(phase_bins[args.suite])) if args.suite in phase_bins
             else [(1.387, 54.5, "minus_plus")])
    methods = ("blackout", "in_motion_blackout") if args.suite == "blackout" else METHODS
    jobs = [(*case, method, args.output/f"{method}.mp4" if args.video and method != "state" else None)
            for case in cases for method in methods]
    if args.workers == 1:
        rows = list(map(job, jobs))
    else:
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            rows = list(pool.map(job, jobs))
    if args.suite in phase_bins:
        archive_check(rows)
    if args.suite == "blackout":
        assert not rows[0]["success"] and rows[0]["camera"]["tray_detections"] == 0 and rows[0]["tracking_stop"]
        assert (not rows[1]["success"] and rows[1]["camera"]["tray_detections"] > 0
                and rows[1]["tracking_stop"] == "tray motion unavailable" and 3. <= rows[1]["stopped_at_s"] < 3.5)
    out = {"suite": args.suite, "paired_cases": len(cases), "summary": summarize(rows), "rows": rows}
    (args.output/f"{args.suite}.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    print(json.dumps(out["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
