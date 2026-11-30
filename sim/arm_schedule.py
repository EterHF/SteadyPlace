"""Synchronize the arm's transfer with a periodic encoder signal at fixed station cadence."""

import numpy as np

from sim.stack import OPEN_LEAD_S


class ArmPhaseSchedule:
    """Exchange transport and empty retreat time within a layer; leave the slide command unchanged."""

    def __init__(self, period, *, schedule, **kwargs):
        self.schedule = schedule
        self.transfer_shift = 0.
        self.shifts = []
        super().__init__(period, **kwargs)

    def move(self, label, target, duration, **kwargs):
        stage = label.split("  ")[-1]
        if stage == "Match tray motion":
            layer = int(label[0]) - 1
            self.transfer_shift = 0.
            if self.period <= self.schedule.get("cutoff", 2.) and layer in self.schedule.get("layers", [0, 1, 2, 3]):
                end = self.data.time + duration + OPEN_LEAD_S
                phase = self.omega * end + self.tray_phase
                target_phase = np.radians(self.schedule["phase_deg"])
                limit = self.schedule["limit_s"]
                if self.schedule.get("blind", False):
                    shift = self.schedule.get("blind_s", 0.)
                else:
                    # Both travel directions are admissible. Select the closest equivalent phase.
                    error = (target_phase - phase + np.pi/2) % np.pi - np.pi/2
                    shift = error / self.omega
                self.transfer_shift = round(np.clip(shift, -limit, limit) / self.dt) * self.dt
            self.shifts.append(self.transfer_shift)
            duration += self.transfer_shift
        elif stage == "Retract":
            duration -= self.transfer_shift
            if duration < .10 - 1.e-8:
                raise ValueError("Retimed physical retreat is too short")
        return super().move(label, target, duration, **kwargs)
