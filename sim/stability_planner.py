"""Choose an in-air landing offset and a release window using delivered RGB and encoders."""
from functools import partial

import numpy as np

from sim.contact_transition import ContactPlacement, TOUCH_BUDGET
from sim.local_visual_control import PredictiveTrayMotion
from sim.stability_vision import ContourReader, footprint
from sim.visual_perception import TrackingLost
from sim.workcell import DESCEND_S, HOLD, SETTLE_S


MODES = ("fixed_split", "offset", "timing", "joint", "matched_wait")
OFFSETS = (0., -.003, .003, -.006, .006)
WAITS = (0., .10, .20)
CLEARANCE_TIMES = (0., .08, .16, .24, .34, .44)


def init_camera(cell):
    if not isinstance(cell.reader, ContourReader):
        cell.reader = ContourReader(cell.reader)


def make_policy(mode, records):
    if mode not in MODES:
        raise ValueError(mode)
    return partial(StabilityPlacement, planner_mode=mode, records=records)


def fit_track(values, ticks):
    """Second-order local position recurrence. Its coefficients are fit anew from pixels."""
    centered = values - values[-1]
    X = np.column_stack((centered[1:-1], centered[:-2]))
    y = centered[2:]
    avg = X.mean(axis=0)
    A = X - avg
    ridge = len(X) * .00055**2
    w = np.linalg.solve(A.T @ A + ridge*np.eye(2), A.T @ (y-y.mean()) + ridge*np.array([2., -1.]))
    if max(abs(np.roots([1., -w[0], -w[1]]))) > 1.035:
        return None
    intercept = y.mean()-avg @ w
    pred = [centered[-2], 0.]
    for _ in range(ticks+2):
        pred.append(w[0]*pred[-1]+w[1]*pred[-2]+intercept)
    return np.asarray(pred) + values[-1]


class AccelerationForecast:
    def __init__(self, samples):
        self.samples = list(samples)
        self.short = PredictiveTrayMotion()
        for t, y in self.samples:
            self.short.update(t, y)
        self.cache = {}
        self.backtests = []
        self.track = None
        self.envelope = None
        if len(samples) < 6:
            return
        times, pos = np.array(samples).T
        gaps = np.flatnonzero(np.diff(times) > .13)
        if len(gaps):
            times, pos = times[gaps[-1]+1:], pos[gaps[-1]+1:]
        if len(times) < 6:
            return
        self.dt = float(np.median(np.diff(times)))
        if not .075 <= self.dt <= .125:
            return
        count = int((times[-1]-times[0])/self.dt+1.e-6) + 1
        self.times = times[-1] - self.dt*np.arange(count)[::-1]
        self.pos = np.interp(self.times, times, pos)
        self.stamp = float(times[-1])
        self.observed_a = np.diff(self.pos, 2) / self.dt**2
        self.envelope = max(.50, float(max(abs(self.observed_a))+.50))
        if len(self.pos) < 16:
            return
        ticks = int(np.ceil(1.90 / self.dt))
        self.track = fit_track(self.pos, ticks)
        for end in range(12, len(self.pos)-2):
            curve = fit_track(self.pos[:end], ticks)
            if curve is not None:
                self.backtests.append((end-1, curve))

    def band(self, query):
        key = round(query, 6)
        if key in self.cache:
            return self.cache[key]
        band = self._estimate(query)
        self.cache[key] = band
        return band

    def _estimate(self, query):
        if self.envelope is None:
            return dict(source="unavailable", lo=None, hi=None)
        try:
            a = float(self.short.state(query)[2])
            return dict(source="short_rgb", lo=a-.45, hi=a+.45)
        except TrackingLost:
            pass
        dt = self.dt
        k = (query-self.stamp)/dt
        fallback = dict(source="two_sided", lo=-self.envelope, hi=self.envelope)
        if self.track is None or not 0 <= k < len(self.track)-3:
            return fallback
        pos_errors, acc_errors = [], []
        for end, curve in self.backtests:
            # Every validation target lies strictly after its prefix and has
            # both neighbouring observations already delivered by this decision.
            j = end+k
            if j > len(self.pos)-2:
                continue
            x = np.interp(k+1, np.arange(len(curve)), curve)
            a = np.interp(k, np.arange(len(curve)-2), np.diff(curve,2)/dt**2)
            pos_errors.append(abs(x-np.interp(j, np.arange(len(self.pos)), self.pos)))
            acc_errors.append(abs(a-np.interp(j-1, np.arange(len(self.observed_a)), self.observed_a)))
        info = dict(validation=len(acc_errors), horizon_s=float(k*dt))
        if len(acc_errors) < 4:
            return dict(fallback, **info)
        error_x, error_a = float(max(pos_errors)), float(max(acc_errors))
        info.update(max_pos_error_m=error_x, max_acc_error_m_s2=error_a)
        if error_x > .012 or error_a > .90:
            return dict(fallback, **info)
        pred = float(np.interp(k, np.arange(len(self.track)-2), np.diff(self.track,2)/dt**2))
        width = max(.30, error_a+.18)
        return dict(source="validated_history", lo=pred-width, hi=pred+width, **info)


def observed_track(vision, now):
    samples = [(float(f.stamp), float(f.view.displacement)) for f in vision.history
               if 0 <= now-f.stamp <= 3.65 and f.view.displacement is not None]
    return samples if samples and now-samples[-1][0] <= .40 else []


def margin(bands, geometry, offset):
    upper = geometry["bottom"]
    lower = geometry["support"]
    center = geometry["error_y"]+offset
    left = max(lower[0], center+upper[0])
    right = min(lower[1], center+upper[1])
    # The unknown horizontal COM is allowed to vary within the central 30% of
    # the estimated base, vertically between 20% and 85% of the optical height.
    com_uncertainty = .15*(upper[1]-upper[0])+.0015
    heights = (.20*geometry["height"], .85*geometry["height"])
    margins = []
    for band in bands:
        if band["lo"] is None:
            return None
        shifts = [h*a/9.81 for h in heights for a in (band["lo"],band["hi"])]
        p_min = center - com_uncertainty - max(shifts)
        p_max = center + com_uncertainty - min(shifts)
        margins.append(min(p_min-left, right-p_max))
    return margins


def choose(geometry, forecast, now, until_open, offsets, waits):
    evidence = []
    if not geometry["valid"]:
        return 0., 0., dict(reason="geometry_unavailable", forecasts=[], candidates=[])
    for wait in waits:
        bands = [forecast.band(now+until_open+wait+s) for s in CLEARANCE_TIMES]
        evidence.append(dict(wait_s=wait, bands=bands))
    choices = []
    for offset in offsets:
        if abs(geometry["baseline_y"]+offset) > .018+1e-9:
            continue
        for window in evidence:
            margins = margin(window["bands"], geometry, offset)
            if margins is None:
                continue
            choices.append(dict(offset=offset, wait=window["wait_s"], worst=float(min(margins)),
                                mean=float(np.mean(margins))))
    if not choices:
        return 0., 0., dict(reason="forecast_unavailable", forecasts=evidence, candidates=[])
    # First require a 2 mm worst-case margin. If impossible, retain only
    # actions within 0.6 mm of the largest worst-case margin.
    floor = min(.002, max(c["worst"] for c in choices)-.0006)
    viable = [c for c in choices if c["worst"] >= floor]
    best = max(c["mean"] for c in viable)
    tied = [c for c in viable if c["mean"] >= best-.0008]
    winner = min(tied, key=lambda c:(c["wait"], abs(c["offset"]), -c["mean"]))
    return winner["offset"], winner["wait"], dict(reason="margin", forecasts=evidence, candidates=choices)


class StabilityPlacement(ContactPlacement):
    def __init__(self, port, *, planner_mode, records):
        super().__init__(port, mode="fixed_split", records=[])
        self.planner_mode = planner_mode
        self.log = records
        self.offset = 0.

    def pickup_geometry(self, source):
        p = self.sensors
        self.offset = 0.
        self.bottom, self.bottom_rec = footprint(p.vision, p.now, source=source)
        first = p.vision.surface(p.now)
        self.cached = None
        if first is not None:
            interval, rec = footprint(p.vision, p.now, support=first)
            if interval is not None:
                self.cached = (first.center.copy(), first.on_tray, p.now, interval, rec)
        return super().pickup_geometry(source)

    def alignment(self, vision, support, now, grip, available):
        action, residual, history = super().alignment(vision, support, now, grip, available)
        rim, rec = footprint(vision, now, support=support)
        cached = False
        if rim is None and self.cached is not None:
            xyz, pad, stamp, old_rim, old_rec = self.cached
            if (now-stamp <= 5. and pad == support.on_tray and abs(xyz[2]-support.center[2]) < .009
                    and np.linalg.norm(xyz[:2]-support.center[:2]) < .012):
                rim, rec, cached = old_rim, old_rec, True
        error = action + grip[:2] - support.center[:2]
        fk_samples = [f for f in vision.history if 0 <= now-f.stamp <= .25]
        clearance = None
        if fk_samples:
            # Exposure-synchronized TCP height, visually estimated in-hand offset
            # and package height. Align occurs above the support during following.
            clearance = float(fk_samples[-1].tcp[2]+grip[2]-vision.held_half-support.center[2])
        self.geometry = dict(bottom=self.bottom, support=rim, height=float(2*vision.held_half),
                             error_y=float(error[1]), baseline_y=float(action[1]),
                             valid=bool(rim is not None and self.bottom is not None and available and abs(error[0])<=.005))
        self.edge_evidence = dict(bottom=self.bottom_rec, support=rec, support_cached=cached,
                                  transverse_error_m=float(error[0]), grip_visible=bool(available),
                                  measured_clearance_m=clearance,
                                  fk_exposure_s=fk_samples[-1].stamp if fk_samples else None)
        return action, residual, history

    def move(self, stage, target, duration, **opts):
        p = self.sensors
        if stage == "descend":
            samples = observed_track(p.vision, p.now)
            forecast = AccelerationForecast(samples)
            clearance = self.edge_evidence["measured_clearance_m"]
            allow_offset = clearance is not None and clearance >= .055
            offsets = OFFSETS if allow_offset and self.planner_mode in ("offset","joint") else (0.,)
            waits = WAITS if self.planner_mode == "joint" else (0.,)
            self.offset, proposed, detail = choose(self.geometry, forecast, p.now,
                                                 DESCEND_S+TOUCH_BUDGET+SETTLE_S, offsets, waits)
            self.log.append(dict(stage="alignment", time_s=p.now, offset_mm=1000*self.offset,
                                 geometry_valid=self.geometry["valid"], geometry=self.geometry,
                                 edges=self.edge_evidence, shift_end_s=p.now+DESCEND_S, allow_offset=allow_offset,
                                 proposed_wait_s=proposed, track=samples, **detail))
        if stage in ("descend", "touch", "settle", "open") and self.offset:
            target = target.copy()
            target[1] += self.offset
        if stage == "open":
            waited, updates = 0., []
            if self.planner_mode == "matched_wait":
                p.move("settle", target, .1, follow=True, grip=HOLD, payload=.085, yaw=opts.get("yaw",0.), soft=True)
                waited = .10
            elif self.planner_mode in ("timing", "joint"):
                while waited < .20-1e-8:
                    samples = observed_track(p.vision, p.now)
                    forecast = AccelerationForecast(samples)
                    waits = tuple(w for w in WAITS if waited+w <= .20+1.e-8)
                    _, extra, detail = choose(self.geometry, forecast, p.now, 0., (self.offset,), waits)
                    updates.append(dict(time_s=p.now, track=samples, recommended_wait_s=extra, **detail))
                    if extra < .10:
                        break
                    # New images may arrive during each 100 ms wait; never move
                    # the frozen target sideways after beginning the final descent.
                    p.move("settle", target, .10, follow=True, grip=HOLD, payload=.085,
                           yaw=opts.get("yaw",0.), soft=True)
                    waited += .10
            self.log.append(dict(stage="release_plan",time_s=p.now,wait_s=waited,forecasts=updates,
                                 reason=updates[-1]["reason"] if updates else self.planner_mode))
        super().move(stage, target, duration, **opts)
