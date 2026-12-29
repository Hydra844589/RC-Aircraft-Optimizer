from __future__ import annotations

from dataclasses import dataclass

from WingModeler import interpolate1d


@dataclass
class ThrustPoint:
    speedMph: float
    rpm: float
    thrustN: float
    thrustLbf: float
    currentA: float
    powerElecW: float
    shaftPowerW: float = 0.0
    efficiencyPct: float = 0.0

    def csvFields(self):
        return {
            "speedMph": self.speedMph, "rpm": self.rpm,
            "thrustN": self.thrustN, "thrustLbf": self.thrustLbf,
            "currentA": self.currentA, "powerElecW": self.powerElecW,
            "shaftPowerW": self.shaftPowerW, "efficiencyPct": self.efficiencyPct,
        }


class ThrustAvailable:

    def __init__(self, points):
        if not points:
            raise ValueError("Cannot build ThrustAvailable from an empty point list")
        self.points = sorted(points, key=lambda p: p.speedMph)
        self.speeds = [p.speedMph for p in self.points]
        self.thrustsLbf = [p.thrustLbf for p in self.points]
        self.currentsA = [p.currentA for p in self.points]
        self.rpms = [p.rpm for p in self.points]
        self.shaftPowersW = [p.shaftPowerW for p in self.points]
        self.efficienciesPct = [p.efficiencyPct for p in self.points]

    def thrustLbfAt(self, speedMph: float) -> float:
        return interpolate1d(speedMph, self.speeds, self.thrustsLbf)

    def currentAAt(self, speedMph: float) -> float:
        return interpolate1d(speedMph, self.speeds, self.currentsA)

    def rpmAt(self, speedMph: float) -> float:
        return interpolate1d(speedMph, self.speeds, self.rpms)

    def shaftPowerWAt(self, speedMph: float) -> float:
        return interpolate1d(speedMph, self.speeds, self.shaftPowersW)

    def efficiencyPctAt(self, speedMph: float) -> float:
        return interpolate1d(speedMph, self.speeds, self.efficienciesPct)

    @property
    def maxSpeedMph(self) -> float:
        return self.speeds[-1]
