"""Reference for a one-way tray transfer within the existing slide travel."""

from dataclasses import dataclass
from math import cos, pi, sin


@dataclass(frozen=True)
class ConveyorMotion:
    departure_s: float
    cruise_speed_m_s: float
    ramp_s: float
    travel_m: float = 0.21
    station_s: float = 23.0
    wait_limit_s: float = 0.40

    # The tray keeps moving slowly while the robot stacks the first three blocks.
    creep_speed_m_s = 0.004
    creep_ramp_s = 0.20

    def __post_init__(self):
        if not (self.departure_s > self.creep_ramp_s and self.ramp_s > 0
                and self.cruise_speed_m_s > self.creep_speed_m_s):
            raise ValueError("Expected positive forward travel and a departure after the creep ramp")
        if not (self.cruise_s >= 0 and self.stop_s < self.station_s):
            raise ValueError("The tray must complete acceleration and braking within the station")

    @property
    def departure_m(self):
        return self.creep_speed_m_s * (self.departure_s - self.creep_ramp_s / 2)

    @property
    def cruise_s(self):
        ramp_distance = (self.creep_speed_m_s / 2 + self.cruise_speed_m_s) * self.ramp_s
        return (self.travel_m - self.departure_m - ramp_distance) / self.cruise_speed_m_s

    @property
    def brake_start_s(self):
        return self.departure_s + self.ramp_s + self.cruise_s

    @property
    def stop_s(self):
        return self.brake_start_s + self.ramp_s

    @property
    def acceleration_peak(self):
        return pi * self.cruise_speed_m_s / (2 * self.ramp_s)

    @staticmethod
    def _ramp(t, duration, initial, final):
        angle = pi * t / duration
        delta = final - initial
        distance = initial * t + 0.5 * delta * (t - duration * sin(angle) / pi)
        return distance, initial + 0.5 * delta * (1 - cos(angle)), delta * pi * sin(angle) / (2 * duration)

    def state(self, time_s):
        """Slide position, velocity, and acceleration in SI units."""
        start = -self.travel_m / 2
        if time_s < self.creep_ramp_s:
            x, v, a = self._ramp(max(0.0, time_s), self.creep_ramp_s, 0.0, self.creep_speed_m_s)
            return start + x, v, a
        if time_s < self.departure_s:
            return start + self.creep_speed_m_s * (time_s - self.creep_ramp_s / 2), self.creep_speed_m_s, 0.0

        start += self.departure_m
        elapsed = time_s - self.departure_s
        speed = self.cruise_speed_m_s
        if elapsed < self.ramp_s:
            x, v, a = self._ramp(elapsed, self.ramp_s, self.creep_speed_m_s, speed)
            return start + x, v, a
        start += (self.creep_speed_m_s + speed) * self.ramp_s / 2
        elapsed -= self.ramp_s
        if elapsed < self.cruise_s:
            return start + speed * elapsed, speed, 0.0
        start += speed * self.cruise_s
        elapsed -= self.cruise_s
        if elapsed < self.ramp_s:
            x, v, a = self._ramp(elapsed, self.ramp_s, speed, 0.0)
            return start + x, v, a
        return self.travel_m / 2, 0.0, 0.0
