"""Causal camera tracking and one centering rule for every visible support."""
from collections import deque

import numpy as np

from sim.anonymous_policy import BlindStop, SharedPlacement
from sim.visual_perception import TrackingLost


class LocalTrayMotion:
    """Short-window kinematics from exposure times and detected marker displacement in metres."""
    max_age_s = .40

    def __init__(self):
        self.samples = deque(maxlen=6)
        self.coefficients = None

    def update(self, stamp, displacement):
        if displacement is None or (self.samples and stamp <= self.samples[-1][0]):
            return
        if self.samples and stamp - self.samples[-1][0] > self.max_age_s:
            self.samples.clear()
            self.coefficients = None
        self.samples.append((stamp, displacement))
        if len(self.samples) < self.samples.maxlen:
            return
        times, positions = np.asarray(self.samples).T
        self.coefficients = np.polynomial.polynomial.polyfit(times - stamp, positions, 3)

    def state(self, now):
        if self.coefficients is None:
            raise TrackingLost('tray_motion_unobservable')
        dt = now - self.samples[-1][0]
        if not 0 <= dt <= self.max_age_s:
            raise TrackingLost('tray_motion_unobservable')
        p, v, a, j = self.coefficients[:4]
        q = self.coefficients[4] if len(self.coefficients)==5 else 0.
        return (p+dt*(v+dt*(a+dt*(j+dt*q))), v+dt*(2*a+dt*(3*j+4*dt*q)), 2*a+dt*(6*j+12*dt*q))


class PredictiveTrayMotion(LocalTrayMotion):
    """Learn local increments from past pixels. No conveyor trajectory or frequency is supplied."""
    def __init__(self):
        super().__init__()
        self.history=deque(maxlen=32)

    def update(self, stamp, displacement):
        if displacement is None or self.history and stamp<=self.history[-1][0]:
            return
        if self.history and stamp-self.history[-1][0]>self.max_age_s:
            self.history.clear()
        self.history.append((stamp,displacement))
        super().update(stamp,displacement)
        if len(self.history)<14:
            return
        times, positions=np.asarray(self.history).T
        step=np.median(np.diff(times))
        count=min(32,int((stamp-times[0])/step+1e-7)+1)
        if count<8:return
        grid=stamp-step*np.arange(count)[::-1]
        increments=np.diff(np.interp(grid,times,positions))
        windows=np.lib.stride_tricks.sliding_window_view(increments,5)
        past, next_step=windows[:,:4],windows[:,4]
        mean=past.mean(axis=0)
        centered=past-mean
        # A finite regularizer favours persistence when the observed motion has little variation.
        prior=np.array([0.,0.,0.,1.])
        ridge=len(past)*.001**2
        weights=np.linalg.solve(centered.T@centered+ridge*np.eye(4),
                                centered.T@(next_step-next_step.mean())+ridge*prior)
        intercept=next_step.mean()-mean@weights
        history=list(increments[-4:])
        # Forward knots are predictions made at this exposure, never later camera measurements.
        knots=list(np.interp(stamp+step*np.arange(-2,1),times,positions))
        for _ in range(5):
            delta=float(np.dot(history[-4:],weights)+intercept)
            knots.append(knots[-1]+delta)
            history.append(delta)
        self.coefficients=np.polynomial.polynomial.polyfit(step*np.arange(-2,6),knots,4)


class VisualCentering(SharedPlacement):
    """Use the measured support and grasp offset. The low-level servo follows local visual motion."""
    def __init__(self, port):
        super().__init__(port)
        self.last_support_age_s = None

    def alignment(self, vision, support, now, grip, available):
        age = now - support.stamp
        self.last_support_age_s = age
        if not 0 <= age <= LocalTrayMotion.max_age_s:
            raise BlindStop('support_observation_expired')
        motion = vision.motion.state(now)
        correction = np.clip(support.center[:2] - grip[:2], -.018, .018)
        sensor_input = dict(support_xyz_m=support.center.tolist(), support_age_s=age,
                            grasp_offset_m=grip.tolist(), grasp_visible=bool(available),
                            tray_y_m=float(motion[0]), tray_v_m_s=float(motion[1]),
                            tray_a_m_s2=float(motion[2]), tray_age_s=now-vision.motion.samples[-1][0])
        return correction, np.zeros(2), dict(sensor_input=sensor_input, command_xy_m=correction.tolist())
