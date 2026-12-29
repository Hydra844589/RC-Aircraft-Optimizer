from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from WingModeler import atmosphere, mphToFps
from AircraftModeler import AircraftReport
from PropulsionModeler import ThrustAvailable


@dataclass
class TakeoffConfig:
    aircraftReport: AircraftReport
    thrustAvailable: ThrustAvailable
    weight: float  # lbf
    targetHeightFt: float
    targetDistanceFt: float
    flapDeltaClMax: float = 0.4
    clDuringGroundRoll: Optional[float] = None  # raw override, bypasses groundRollAoaDeg entirely
    groundRollAoaDeg: float = 0.0  # Eq 18-7: clTO = cl0 + clAlpha*aoaTO (ground effect ignored)
    groundFrictionCoefficient: float = 0.04  # Table 18-4, dry paved, brakes off
    smallAircraft: bool = True  # Eq 18-25 (True, SROT=VLOF) vs 18-26 (False, 3*VLOF)
    altitudeFt: float = 0.0
    timeStepS: float = 0.1
    maxTimeS: float = 60.0
    maxGroundRunFt: float = 5000.0


@dataclass
class TakeoffResult:
    succeeded: bool
    failureReason: Optional[str]
    vStallFps: float
    vLiftoffFps: float
    clMaxTO: float
    groundRunFt: float
    timeToRotationS: float
    rotationFt: float
    transitionFt: float
    climbAngleDeg: float
    transitionHeightFt: float
    obstacleClearedDuringTransition: bool
    climbFt: float
    totalDistanceFt: float
    marginFt: float  # targetDistanceFt - totalDistanceFt (negative = over budget)

    def csvFields(self):
        return {
            "succeeded": self.succeeded, "failureReason": self.failureReason or "",
            "vStallFps": self.vStallFps, "vLiftoffFps": self.vLiftoffFps,
            "clMaxTO": self.clMaxTO, "groundRunFt": self.groundRunFt,
            "timeToRotationS": self.timeToRotationS, "rotationFt": self.rotationFt,
            "transitionFt": self.transitionFt, "climbAngleDeg": self.climbAngleDeg,
            "transitionHeightFt": self.transitionHeightFt,
            "obstacleClearedDuringTransition": self.obstacleClearedDuringTransition,
            "climbFt": self.climbFt, "totalDistanceFt": self.totalDistanceFt,
            "marginFt": self.marginFt,
        }


takeoffCsvFieldnames = [
    "succeeded", "failureReason", "vStallFps", "vLiftoffFps", "clMaxTO",
    "groundRunFt", "timeToRotationS", "rotationFt", "transitionFt",
    "climbAngleDeg", "transitionHeightFt", "obstacleClearedDuringTransition",
    "climbFt", "totalDistanceFt", "marginFt",
]


def writeTakeoffCsv(result: TakeoffResult, path: str):
    from TailModeler import writeReportCsv
    writeReportCsv(path, result.csvFields(), takeoffCsvFieldnames)


def _failResult(reason: str, vStall=0.0, clMaxTO=0.0) -> TakeoffResult:
    return TakeoffResult(
        succeeded=False, failureReason=reason, vStallFps=vStall, vLiftoffFps=0.0,
        clMaxTO=clMaxTO, groundRunFt=0.0, timeToRotationS=0.0, rotationFt=0.0,
        transitionFt=0.0, climbAngleDeg=0.0, transitionHeightFt=0.0,
        obstacleClearedDuringTransition=False, climbFt=0.0, totalDistanceFt=0.0,
        marginFt=0.0,
    )


@dataclass
class GroundRunResult:
    succeeded: bool
    failureReason: Optional[str]
    distanceFt: float
    vEndFps: float
    timeS: float
    mAh: float
    reachedLiftoff: bool


def integrateGroundRun(aircraftReport: AircraftReport, thrustAvailable: ThrustAvailable,
                        weight: float, altitudeFt: float, clGroundRoll: float,
                        vLiftoffFps: float, groundFrictionCoefficient: float,
                        timeStepS: float, maxTimeS: float, maxGroundRunFt: float,
                        distanceCapFt: Optional[float] = None) -> GroundRunResult:
    g = 32.174  # ft/s^2
    _temperatureR, rho, _speedOfSound = atmosphere(altitudeFt)
    wing = aircraftReport.wing
    S = wing.geometry.wingArea
    cd0 = aircraftReport.cd0Aircraft
    k = wing.inducedDragK
    W = weight
    mu = groundFrictionCoefficient

    t, V, Sdist, mAh = 0.0, 0.0, 0.0, 0.0
    dt = timeStepS

    while t < maxTimeS and Sdist < maxGroundRunFt:
        if distanceCapFt is not None and Sdist >= distanceCapFt:
            return GroundRunResult(True, None, distanceCapFt, V, t, mAh, False)

        q = 0.5 * rho * V ** 2  # Eq 18-14
        L = q * S * clGroundRoll  # Eq 18-8
        cdGroundRoll = cd0 + k * clGroundRoll ** 2
        D = q * S * cdGroundRoll  # Eq 18-11

        speedMph = V / 1.46667
        if speedMph > thrustAvailable.maxSpeedMph:
            return GroundRunResult(
                False, f"thrust-available curve has no solved point past "
                       f"{thrustAvailable.maxSpeedMph:.1f} mph, but ground run "
                       f"only reached {speedMph:.1f} mph -- motor/prop combo can't "
                       f"sustain acceleration to rotation speed",
                Sdist, V, t, mAh, False,
            )
        T = thrustAvailable.thrustLbfAt(speedMph)
        currentA = thrustAvailable.currentAAt(speedMph)

        a = (g / W) * (T - D - mu * (W - L))  # Eq 18-4/18-15
        if a <= 0:
            return GroundRunResult(
                False, f"acceleration reached zero at V={V:.1f} ft/s ({speedMph:.1f} mph) "
                       f"before rotation speed ({vLiftoffFps:.1f} ft/s) -- thrust available "
                       f"cannot overcome drag and rolling friction at this weight",
                Sdist, V, t, mAh, False,
            )

        V = V + a * dt  # Eq 18-16
        Sdist = Sdist + (V - a * dt) * dt + 0.5 * a * dt ** 2  # Eq 18-17
        mAh = mAh + currentA * (dt / 3600.0) * 1000.0
        t = t + dt

        if V >= vLiftoffFps:
            return GroundRunResult(True, None, Sdist, V, t, mAh, True)

    return GroundRunResult(
        False, f"did not reach rotation speed ({vLiftoffFps:.1f} ft/s) within "
               f"maxTimeS={maxTimeS}s / maxGroundRunFt={maxGroundRunFt}ft",
        Sdist, V, t, mAh, False,
    )


@dataclass
class ClimbProfileResult:
    succeeded: bool
    failureReason: Optional[str]
    rotationFt: float
    vLiftoffFps: float  # constant speed held through rotation
    transitionFt: float
    vTRFps: float  # constant speed held through transition AND climb
    climbAngleDeg: float
    transitionHeightFt: float
    obstacleClearedDuringTransition: bool
    climbFt: float


def computeClimbProfile(aircraftReport: AircraftReport, thrustAvailable: ThrustAvailable,
                         weight: float, altitudeFt: float, vStallFps: float, vLiftoffFps: float,
                         targetHeightFt: float, smallAircraft: bool = True) -> ClimbProfileResult:
    _temperatureR, rho, _speedOfSound = atmosphere(altitudeFt)
    wing = aircraftReport.wing
    S = wing.geometry.wingArea
    cd0 = aircraftReport.cd0Aircraft
    k = wing.inducedDragK
    W = weight

    rotationFt = vLiftoffFps if smallAircraft else 3 * vLiftoffFps

    vTR = 1.15 * vStallFps
    clTR = 2 * W / (rho * vTR ** 2 * S)
    cdTR = cd0 + k * clTR ** 2
    liftToDragTR = clTR / cdTR
    thrustTR = thrustAvailable.thrustLbfAt(vTR / 1.46667)

    sinClimb = thrustTR / W - 1.0 / liftToDragTR  # Eq 19-27
    sinClimb = max(-1.0, min(1.0, sinClimb))
    climbAngleRad = math.asin(sinClimb)
    climbAngleDeg = math.degrees(climbAngleRad)

    R = 0.2156 * vStallFps ** 2  # Eq 18-27
    hTR = R * (1 - math.cos(climbAngleRad))  # Eq 18-29

    if climbAngleDeg <= 0:
        return ClimbProfileResult(
            False, f"climb angle at transition is {climbAngleDeg:.2f} deg (<=0) -- "
                   f"thrust at VTR cannot sustain a positive climb gradient",
            rotationFt, vLiftoffFps, 0.0, vTR, climbAngleDeg, hTR, False, 0.0,
        )

    if hTR < targetHeightFt:
        transitionFt = R * sinClimb  # Eq 18-28
        obstacleClearedDuringTransition = False
        climbFt = (targetHeightFt - hTR) / math.tan(climbAngleRad)  # Eq 18-32
    else:
        # obstacle cleared during the transition arc itself, Eq 18-31
        transitionFt = math.sqrt(max(0.0, R ** 2 - (R - targetHeightFt) ** 2))
        obstacleClearedDuringTransition = True
        climbFt = 0.0

    return ClimbProfileResult(
        True, None, rotationFt, vLiftoffFps, transitionFt, vTR, climbAngleDeg, hTR,
        obstacleClearedDuringTransition, climbFt,
    )


def computeTakeoff(config: TakeoffConfig) -> TakeoffResult:
    _temperatureR, rho, _speedOfSound = atmosphere(config.altitudeFt)

    wing = config.aircraftReport.wing
    S = wing.geometry.wingArea
    cd0 = config.aircraftReport.cd0Aircraft
    k = wing.inducedDragK
    W = config.weight

    clMaxTO = wing.clMaxZero + config.flapDeltaClMax  # Section 10 flap rule, simplified
    vStall = math.sqrt(2 * W / (rho * S * clMaxTO))
    vLiftoff = 1.1 * vStall  # Eq 18-18 (VR assumed = VLOF, small aircraft convention)

    clGroundRoll = (
        config.clDuringGroundRoll if config.clDuringGroundRoll is not None
        else wing.clZero + wing.clAlphaPerRad * math.radians(config.groundRollAoaDeg)  # Eq 18-7
    )

    groundResult = integrateGroundRun(
        config.aircraftReport, config.thrustAvailable, W, config.altitudeFt,
        clGroundRoll, vLiftoff, config.groundFrictionCoefficient,
        config.timeStepS, config.maxTimeS, config.maxGroundRunFt,
    )
    if not groundResult.succeeded:
        return _failResult(groundResult.failureReason, vStall, clMaxTO)

    groundRunFt = groundResult.distanceFt
    timeToRotationS = groundResult.timeS

    climb = computeClimbProfile(
        config.aircraftReport, config.thrustAvailable, W, config.altitudeFt,
        vStall, vLiftoff, config.targetHeightFt, config.smallAircraft,
    )
    if not climb.succeeded:
        return _failResult(climb.failureReason, vStall, clMaxTO)

    rotationFt = climb.rotationFt
    transitionFt = climb.transitionFt
    climbAngleDeg = climb.climbAngleDeg
    hTR = climb.transitionHeightFt
    obstacleClearedDuringTransition = climb.obstacleClearedDuringTransition
    climbFt = climb.climbFt

    totalDistanceFt = groundRunFt + rotationFt + transitionFt + climbFt
    marginFt = config.targetDistanceFt - totalDistanceFt
    succeeded = marginFt >= 0

    return TakeoffResult(
        succeeded=succeeded,
        failureReason=None if succeeded else (
            f"total distance {totalDistanceFt:.0f} ft exceeds target "
            f"{config.targetDistanceFt:.0f} ft by {-marginFt:.0f} ft"
        ),
        vStallFps=vStall, vLiftoffFps=vLiftoff, clMaxTO=clMaxTO,
        groundRunFt=groundRunFt, timeToRotationS=timeToRotationS, rotationFt=rotationFt,
        transitionFt=transitionFt, climbAngleDeg=climbAngleDeg, transitionHeightFt=hTR,
        obstacleClearedDuringTransition=obstacleClearedDuringTransition,
        climbFt=climbFt, totalDistanceFt=totalDistanceFt, marginFt=marginFt,
    )
