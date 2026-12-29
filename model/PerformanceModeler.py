from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

from AircraftModeler import boomCd0Contribution
from FuselageModeler import loadFuselagePolar
from BldcMotorModeler import PowerSystem, Propeller, findMotor, loadMotors, solveOperatingPoint
from PropulsionModeler import ThrustAvailable, ThrustPoint
from TailModeler import tailSurfaceAero
from TakeoffCalculator import TakeoffConfig, computeTakeoff, integrateGroundRun
from WingModeler import AirfoilPolarFamily, WingModeler, atmosphere

gravity = 32.174
mphToFps = 1.46667
newtonToLbf = 0.224809


@dataclass
class AircraftSettings:
    motorCsv: str
    propFile: str
    wingPolarFolder: str
    wingAirfoilDat: str
    tailPolarFolder: str
    fuselageDragCsv: str
    motorName: str
    motorKv: float
    weightLb: float
    wingSpanFt: float
    wingRootChordIn: float
    wingTipChordIn: float
    wingSweepDeg: float
    flapDeltaClMax: float
    horizontalTailSpanIn: float
    horizontalTailChordIn: float
    verticalTailSpanIn: float
    verticalTailChordIn: float
    tailBoomLengthIn: float
    tailBoomDiameterIn: float
    fuselageAreaFt2: float
    fuselageCd: float
    dragCrudFactor: float
    clMaxFactor: float
    turnOswaldE: float
    motorCount: int
    batteryCells: int
    batteryCapacityMah: float
    batteryUseFraction: float
    cellResistanceOhm: float
    wireResistanceOhm: float
    motorLeadOhm: float
    motorPoles: int
    motorInductanceUh: float
    escDrive: str
    escTimingDeg: float
    escSwitchOhm: float
    escPwmKhz: float
    windingTempC: float
    propTorqueFactor: float
    altitudeFt: float
    groundFriction: float
    obstacleHeightFt: float
    cruiseHeightFt: float
    cruiseSpeedMph: float
    speedStepMph: float
    minCruiseStallRatio: float = 1.2
    turnSpeedsMph: list = field(default_factory=list)
    turnBankAnglesDeg: list = field(default_factory=list)
    turnStallMarginPct: float = 10.0
    maxLoadFactor: float = 0.0


class Aircraft:
    """Lift and drag at any speed, re-evaluated at that speed's Reynolds number."""

    def __init__(self, s: AircraftSettings):
        self.s = s
        root, tip = s.wingRootChordIn / 12.0, s.wingTipChordIn / 12.0
        self.wingAreaFt2 = s.wingSpanFt * (root + tip) / 2.0
        self.aspectRatio = s.wingSpanFt ** 2 / self.wingAreaFt2
        self.wing = WingModeler(aspectRatio=self.aspectRatio, taperRatio=tip / root, span=s.wingSpanFt,
                                polarFamily=AirfoilPolarFamily(s.wingPolarFolder),
                                sweepC4Deg=s.wingSweepDeg, airfoilDatPath=s.wingAirfoilDat,
                                clMaxFactor=s.clMaxFactor)
        self.tailPolars = AirfoilPolarFamily(s.tailPolarFolder, symmetric=True)
        self.rho = atmosphere(s.altitudeFt)[1]
        cd = loadFuselagePolar(s.fuselageDragCsv).cd0At(0.0) if s.fuselageDragCsv else s.fuselageCd
        self.fuselageCd0 = cd * s.fuselageAreaFt2 / self.wingAreaFt2
        self.cache = {}

    def at(self, speedMph: float):
        key = round(speedMph, 3)
        if key not in self.cache:
            s = self.s
            wing = self.wing.evaluate(speedMph=speedMph, altitudeFt=s.altitudeFt)
            tailCd0 = 0.0
            for label, spanIn, chordIn in (("ht", s.horizontalTailSpanIn, s.horizontalTailChordIn),
                                           ("vt", s.verticalTailSpanIn, s.verticalTailChordIn)):
                if spanIn > 0 and chordIn > 0:
                    aero = tailSurfaceAero(label, spanIn / 12.0, chordIn / 12.0, spanIn / chordIn,
                                           self.tailPolars, speedMph=speedMph, altitudeFt=s.altitudeFt)
                    tailCd0 += 1.05 * aero.cdZero * spanIn * chordIn / 144.0 / self.wingAreaFt2
            boomCd0 = boomCd0Contribution(s.tailBoomLengthIn / 12.0, s.tailBoomDiameterIn / 24.0,
                                          s.tailBoomDiameterIn / 24.0, self.wingAreaFt2, speedMph, s.altitudeFt)
            cd0 = (wing.cdZero + tailCd0 + self.fuselageCd0 + boomCd0) * s.dragCrudFactor
            self.cache[key] = SimpleNamespace(wing=wing, cd0Aircraft=cd0)
        return self.cache[key]

    def dynamicPressure(self, speedMph: float) -> float:
        return 0.5 * self.rho * (speedMph * mphToFps) ** 2

    def dragLbf(self, speedMph: float, loadFactor: float = 1.0) -> float:
        report = self.at(speedMph)
        qS = self.dynamicPressure(speedMph) * self.wingAreaFt2
        k = report.wing.inducedDragK
        if loadFactor > 1.0 and self.s.turnOswaldE > 0:
            k = max(k, 1.0 / (math.pi * self.aspectRatio * self.s.turnOswaldE))
        cl = loadFactor * self.s.weightLb / qS
        lowLift = self.wing.polars.lowLiftDragRise(report.wing.reynoldsMgc, cl) * self.s.dragCrudFactor
        return qS * (report.cd0Aircraft + lowLift + k * cl ** 2)

    def stallSpeedMph(self, deltaClMax: float = 0.0) -> float:
        speed = 25.0
        for _ in range(60):
            clMax = self.at(speed).wing.clMaxZero + deltaClMax
            new = math.sqrt(2 * self.s.weightLb / (self.rho * self.wingAreaFt2 * clMax)) / mphToFps
            if abs(new - speed) < 0.01:
                return new
            speed = 0.5 * (speed + new)
        return speed


class Powertrain:
    """Motor, prop, ESC and battery at any speed, throttle and state of charge."""

    def __init__(self, s: AircraftSettings, rho: float):
        self.s = s
        self.motor = findMotor(loadMotors(s.motorCsv), s.motorName, s.motorKv)
        self.motor.poles = s.motorPoles
        if s.motorInductanceUh > 0:
            self.motor.inductanceH = s.motorInductanceUh * 1e-6
        self.propeller = Propeller(s.propFile, rho)

    def operate(self, speedMph: float, throttle: float, soc: float):
        s = self.s
        system = PowerSystem(
            cells=s.batteryCells, socFraction=soc, cellResistanceOhm=s.cellResistanceOhm,
            dcWireOhm=s.wireResistanceOhm, motorLeadOhm=s.motorLeadOhm, numMotors=s.motorCount,
            driveType=s.escDrive, currentLeadDeg=s.escTimingDeg, fetOhm=s.escSwitchOhm, pwmHz=s.escPwmKhz * 1000.0,
            windingTempC=s.windingTempC)
        state = solveOperatingPoint(
            self.motor, system, lambda rpm: self.propeller.at(rpm, speedMph)[0] * s.propTorqueFactor, throttle)
        if state is None:
            return None
        packCurrent = state["currentA"] * s.motorCount
        packVolts = system.openCircuitVoltage - packCurrent * s.cellResistanceOhm * s.batteryCells
        thrustLbf = self.propeller.at(state["rpm"], speedMph)[1] * s.motorCount
        batteryW = packVolts * packCurrent
        return SimpleNamespace(
            throttle=throttle, rpm=state["rpm"], thrustLbf=thrustLbf, packCurrentA=packCurrent,
            motorCurrentA=state["currentA"], packVolts=packVolts, batteryW=batteryW,
            shaftW=state["shaftPowerW"] * s.motorCount, motorInputW=state["motorInputW"],
            propDataInRange=self.propeller.inRange(state["rpm"], speedMph),
            motorEfficiencyPct=100.0 * state["motorEfficiency"],
            totalEfficiencyPct=100.0 * thrustLbf * speedMph * mphToFps * 1.355818 / batteryW)

    def holdThrust(self, speedMph: float, thrustLbf: float, soc: float):
        """Throttle that makes exactly this thrust, or None if full throttle is not enough."""
        full = self.operate(speedMph, 1.0, soc)
        if full is None or full.thrustLbf < thrustLbf:
            return None
        low, high, best = 0.02, 1.0, full
        lowGap, highGap = None, full.thrustLbf - thrustLbf
        for step in range(40):
            useSecant = lowGap is not None and step % 3 != 2
            middle = low + (high - low) * (-lowGap / (highGap - lowGap) if useSecant else 0.5)
            point = self.operate(speedMph, middle, soc)
            gap = None if point is None else point.thrustLbf - thrustLbf
            if gap is not None and abs(gap) < 1e-4 * max(thrustLbf, 0.01):
                return point
            if gap is None or gap < 0:
                low, lowGap = middle, gap
            else:
                high, highGap, best = middle, gap, point
            if high - low < 1e-6:
                break
        return best

    def fullThrottleCurve(self, speedsMph, soc: float = 1.0) -> ThrustAvailable:
        points = []
        for speed in speedsMph:
            p = self.operate(speed, 1.0, soc)
            if p is None:
                raise ValueError(f"{self.s.motorName} cannot turn this prop at full throttle at {speed:.0f} mph. "
                                 f"The prop is too large for the motor and battery.")
            points.append(ThrustPoint(
                speedMph=speed, rpm=p.rpm, thrustN=p.thrustLbf / newtonToLbf,
                thrustLbf=p.thrustLbf, currentA=p.packCurrentA, powerElecW=p.batteryW,
                shaftPowerW=p.shaftW, efficiencyPct=p.motorEfficiencyPct))
        return ThrustAvailable(points)


def findTopSpeed(aircraft: Aircraft, curve: ThrustAvailable, stallMph: float) -> float:
    """Highest speed where full-throttle thrust still equals drag. 0 = cannot hold level flight."""
    speed, top = stallMph, 0.0
    while speed <= curve.maxSpeedMph:
        if curve.thrustLbfAt(speed) >= aircraft.dragLbf(speed):
            top = speed
        speed += 0.25
    if top == 0.0:
        return 0.0
    low, high = top, top + 0.25
    for _ in range(20):
        middle = 0.5 * (low + high)
        if curve.thrustLbfAt(middle) >= aircraft.dragLbf(middle):
            low = middle
        else:
            high = middle
    return low


def cruiseOnBattery(aircraft: Aircraft, powertrain: Powertrain, speedMph: float, startSoc: float,
                    endSoc: float, steps: int = 8):
    """Holds one speed while the battery drains. Current rises as the voltage falls."""
    drag = aircraft.dragLbf(speedMph)
    points = []
    for i in range(steps + 1):
        soc = startSoc + (endSoc - startSoc) * i / steps
        point = powertrain.holdThrust(speedMph, drag, soc)
        if point is None:
            if points:   # find the charge where full throttle stops being enough
                high, low, last = points[-1][0], soc, None
                for _ in range(10):
                    middle = 0.5 * (high + low)
                    trial = powertrain.holdThrust(speedMph, drag, middle)
                    if trial:
                        high, last = middle, (middle, trial)
                    else:
                        low = middle
                if last:
                    points.append(last)
            break
        points.append((soc, point))
    if not points:
        return None
    hours = 0.0
    capacityAh = aircraft.s.batteryCapacityMah / 1000.0
    for (socA, a), (socB, b) in zip(points, points[1:]):
        hours += capacityAh * (socA - socB) * 0.5 * (1.0 / a.packCurrentA + 1.0 / b.packCurrentA)
    usedAh = capacityAh * (points[0][0] - points[-1][0])
    return SimpleNamespace(
        speedMph=speedMph, dragLbf=drag, first=points[0][1], last=points[-1][1], minutes=hours * 60.0,
        rangeMiles=speedMph * hours, usedMah=usedAh * 1000.0,
        averageCurrentA=usedAh / hours if hours > 0 else points[0][1].packCurrentA,
        reachedReserve=abs(points[-1][0] - endSoc) < 1e-9)


def turnAt(aircraft: Aircraft, powertrain: Powertrain, curve: ThrustAvailable, speedMph: float, bankDeg: float):
    s = aircraft.s
    v = speedMph * mphToFps
    loadFactor = 1.0 / math.cos(math.radians(bankDeg))                         # Eq 20-62
    turnTerm = gravity * math.sqrt(max(1e-12, loadFactor ** 2 - 1.0))
    rateDegS = math.degrees(turnTerm / v)                                     # Eq 20-65
    drag = aircraft.dragLbf(speedMph, loadFactor)                             # Eq 20-66
    thrust = curve.thrustLbfAt(speedMph)
    clMax = aircraft.at(speedMph).wing.clMaxZero
    cl = loadFactor * s.weightLb / (aircraft.dynamicPressure(speedMph) * aircraft.wingAreaFt2)
    stallMargin = 100.0 * (1.0 - cl / clMax)
    held = None
    if stallMargin < s.turnStallMarginPct:
        status = "stall"
    elif s.maxLoadFactor > 0 and loadFactor > s.maxLoadFactor:
        status = "over g limit"
    else:
        held = powertrain.holdThrust(speedMph, drag, 1.0)
        status = "sustained" if held else "loses speed"
    current = held.packCurrentA if held else (curve.currentAAt(speedMph) if status == "loses speed" else None)
    return {
        "speedMph": speedMph, "bankDeg": bankDeg, "status": status, "loadFactorG": loadFactor,
        "turnRateDegS": rateDegS, "radiusFt": v ** 2 / turnTerm, "secondsPer360": 360.0 / rateDegS,
        "cl": cl, "stallMarginPct": stallMargin, "dragLbf": drag, "fullThrottleThrustLbf": thrust,
        "speedChangeMphPerS": (
            0.0 if held else gravity * (thrust - drag) / s.weightLb / mphToFps if current else None),
        "throttlePct": 100.0 * held.throttle if held else (100.0 if current else None),
        "packCurrentA": current,
        "mahPer360": current * 360.0 / rateDegS / 3.6 if held else None,
    }


def turnLimitsAt(aircraft: Aircraft, curve: ThrustAvailable, speedMph: float):
    s = aircraft.s
    v = speedMph * mphToFps
    report = aircraft.at(speedMph)
    qS = aircraft.dynamicPressure(speedMph) * aircraft.wingAreaFt2
    stallN = qS * report.wing.clMaxZero * (1.0 - s.turnStallMarginPct / 100.0) / s.weightLb
    maxN = min(stallN, s.maxLoadFactor) if s.maxLoadFactor > 0 else stallN
    if maxN < 1.0:
        return None
    thrust = curve.thrustLbfAt(speedMph)
    sustainedN = 0.0
    if aircraft.dragLbf(speedMph) <= thrust:
        low, high = 1.0, maxN
        if aircraft.dragLbf(speedMph, maxN) <= thrust:
            low = maxN
        else:
            for _ in range(40):
                middle = 0.5 * (low + high)
                if aircraft.dragLbf(speedMph, middle) <= thrust:
                    low = middle
                else:
                    high = middle
        sustainedN = low

    def turn(n):
        if n <= 1.0:
            return 0.0, None, 0.0
        term = gravity * math.sqrt(n ** 2 - 1.0)
        return math.degrees(term / v), v ** 2 / term, math.degrees(math.acos(1.0 / n))

    maxRate, maxRadius, maxBank = turn(maxN)
    rate, radius, bank = turn(sustainedN)
    return {"speedMph": speedMph, "maxLoadFactorG": maxN, "maxBankDeg": maxBank, "maxTurnRateDegS": maxRate,
            "minRadiusFt": maxRadius, "sustainedLoadFactorG": sustainedN or None, "sustainedBankDeg": bank,
            "sustainedTurnRateDegS": rate, "sustainedRadiusFt": radius}


def speedGrid(low: float, high: float, step: float) -> list:
    first = math.ceil(low / step) * step
    count = int((high - first) / step + 1e-9)
    return [round(first + i * step, 4) for i in range(count + 1)] if high >= first else []


def analyzeAircraft(s: AircraftSettings):
    aircraft = Aircraft(s)
    powertrain = Powertrain(s, aircraft.rho)
    curve = powertrain.fullThrottleCurve([float(v) for v in range(0, 201, 2)])
    stallClean = aircraft.stallSpeedMph()
    stallFlaps = aircraft.stallSpeedMph(s.flapDeltaClMax)
    topSpeed = findTopSpeed(aircraft, curve, stallClean)
    if topSpeed <= 0.0:
        raise ValueError(f"Full throttle cannot hold level flight at any speed above the "
                         f"{stallClean:.0f} mph stall speed.")
    midCurve = powertrain.fullThrottleCurve([float(v) for v in range(0, 201, 4)], soc=0.5)
    topSpeedHalf = findTopSpeed(aircraft, midCurve, stallClean)

    # takeoff
    reportTakeoff = aircraft.at(stallFlaps)
    takeoff = computeTakeoff(TakeoffConfig(
        aircraftReport=reportTakeoff, thrustAvailable=curve, weight=s.weightLb,
        targetHeightFt=s.obstacleHeightFt, targetDistanceFt=1e9, flapDeltaClMax=s.flapDeltaClMax,
        groundFrictionCoefficient=s.groundFriction, altitudeFt=s.altitudeFt, timeStepS=0.01))
    takeoffMah = 0.0
    if takeoff.succeeded:
        takeoffMah = integrateGroundRun(
            reportTakeoff, curve, s.weightLb, s.altitudeFt, reportTakeoff.wing.clZero, takeoff.vLiftoffFps,
            s.groundFriction, 0.01, 60.0, 5000.0).mAh

    # climb
    speeds = sorted(set(speedGrid(stallClean, topSpeed, s.speedStepMph)
                        + ([s.cruiseSpeedMph] if stallClean <= s.cruiseSpeedMph <= topSpeed else [])))
    if not speeds:
        raise ValueError("speedStepMph is larger than the gap between stall and top speed")

    def climbFpm(speed):
        sine = min(1.0, (curve.thrustLbfAt(speed) - aircraft.dragLbf(speed)) / s.weightLb)
        return speed * mphToFps * sine * 60.0

    climbSpeed = max(speeds, key=climbFpm)
    climbRate = climbFpm(climbSpeed)
    climbCurrent = curve.currentAAt(climbSpeed)
    climbMah = climbCurrent * (s.cruiseHeightFt / climbRate / 60.0) * 1000.0 if climbRate > 0 else 0.0

    # level flight
    startSoc = 1.0 - (takeoffMah + climbMah) / s.batteryCapacityMah
    endSoc = 1.0 - s.batteryUseFraction
    if startSoc <= endSoc:
        raise ValueError("Takeoff and climb use all of the usable battery.")
    cruises, levelRows = {}, []
    for speed in speeds:
        cruise = cruiseOnBattery(aircraft, powertrain, speed, startSoc, endSoc)
        if cruise is None:
            continue
        cruises[speed] = cruise
        p = cruise.first
        qS = aircraft.dynamicPressure(speed) * aircraft.wingAreaFt2
        levelRows.append({
            "speedMph": speed, "cl": s.weightLb / qS, "liftToDrag": s.weightLb / cruise.dragLbf,
            "dragLbf": cruise.dragLbf, "fullThrottleThrustLbf": curve.thrustLbfAt(speed),
            "throttlePct": 100.0 * p.throttle, "rpm": p.rpm, "startCurrentA": p.packCurrentA,
            "averageCurrentA": cruise.averageCurrentA, "endCurrentA": cruise.last.packCurrentA,
            "fullThrottleCurrentA": curve.currentAAt(speed), "batteryPowerW": p.batteryW,
            "motorEfficiencyPct": p.motorEfficiencyPct, "totalEfficiencyPct": p.totalEfficiencyPct,
            "enduranceMin": cruise.minutes, "rangeMiles": cruise.rangeMiles, "batteryUsedMah": cruise.usedMah,
            "mahPerMile": cruise.usedMah / cruise.rangeMiles if cruise.rangeMiles else None,
            "climbRateFpm": climbFpm(speed), "reachedReserve": cruise.reachedReserve})
    if not cruises:
        raise ValueError("The aircraft cannot hold level flight after takeoff and climb.")
    safe = [c for v, c in cruises.items() if v >= s.minCruiseStallRatio * stallClean] or list(cruises.values())
    bestRange = max(safe, key=lambda c: c.rangeMiles)
    bestEndurance = max(safe, key=lambda c: c.minutes)
    cruise = cruises.get(s.cruiseSpeedMph, bestRange)

    # turns
    turnSpeeds = list(s.turnSpeedsMph) or [int(stallClean + (topSpeed - stallClean) * i / 8.0) for i in range(1, 9)]
    turnRows = [turnAt(aircraft, powertrain, curve, float(v), float(b))
                for v in turnSpeeds for b in s.turnBankAnglesDeg]
    limitRows = [r for r in (turnLimitsAt(aircraft, curve, v)
                             for v in speedGrid(stallClean, topSpeed, min(1.0, s.speedStepMph))) if r]
    bankLines = []
    for row in limitRows:
        for bank in s.turnBankAnglesDeg:
            term = gravity * math.tan(math.radians(bank))
            v = row["speedMph"] * mphToFps
            bankLines.append({"speedMph": row["speedMph"], "bankDeg": bank,
                              "turnRateDegS": math.degrees(term / v), "radiusFt": v ** 2 / term})
    peak = max(curve.points, key=lambda p: p.currentA)

    result = SimpleNamespace(
        settings=s, aircraft=aircraft, powertrain=powertrain, motor=powertrain.motor, curve=curve, stallClean=stallClean,
        stallFlaps=stallFlaps, topSpeed=topSpeed, topSpeedHalf=topSpeedHalf, takeoff=takeoff,
        takeoffMah=takeoffMah, climbSpeed=climbSpeed, climbRate=climbRate, climbCurrent=climbCurrent,
        climbMah=climbMah, levelRows=levelRows, bestRange=bestRange, bestEndurance=bestEndurance,
        cruise=cruise, turnRows=turnRows, limitRows=limitRows,
        bankLines=bankLines, peak=peak)
    result.warnings = findWarnings(result)
    return result


def findWarnings(r) -> list:
    s, notes = r.settings, []
    motorPeak = r.peak.currentA / s.motorCount
    if 0 < r.motor.maxCurrentA < motorPeak:
        notes.append(f"Full throttle draws {motorPeak:.0f} A per motor, over its {r.motor.maxCurrentA:.0f} A limit.")
    motorPower = max(r.powertrain.operate(p.speedMph, 1.0, 1.0).motorInputW for p in (r.curve.points[0], r.peak))
    if 0 < r.motor.maxPowerW < motorPower:
        notes.append(f"Full throttle draws {motorPower:.0f} W per motor, over its {r.motor.maxPowerW:.0f} W limit.")
    if 0 < r.motor.maxCells < s.batteryCells:
        notes.append(f"{s.batteryCells} cells is over the motor's {r.motor.maxCells:.0f} cell limit.")
    for label, speed in (("standing still", 0.0), ("top speed", r.topSpeed)):
        if not r.powertrain.operate(speed, 1.0, 1.0).propDataInRange:
            notes.append(f"Full throttle at {label} is outside the prop file's data, so that thrust is a rough guess.")
    if not r.takeoff.succeeded:
        notes.append(f"Takeoff failed: {r.takeoff.failureReason}")
    if s.cruiseSpeedMph > 0 and s.cruiseSpeedMph != r.cruise.speedMph:
        notes.append(f"cruiseSpeedMph is outside the {r.stallClean:.0f}-{r.topSpeed:.0f} mph level flight range, "
                     f"so the best range speed is used.")
    if not r.cruise.reachedReserve:
        notes.append("At the cruise speed the battery voltage gets too low to hold speed before the reserve "
                     "is reached.")
    polars = r.aircraft.wing.polars.points
    low = r.aircraft.at(r.stallClean).wing.reynoldsMgc
    high = r.aircraft.at(r.topSpeed).wing.reynoldsMgc
    if low < 0.95 * polars[0].reynolds or high > 1.05 * polars[-1].reynolds:
        notes.append(f"The wing flies at Reynolds {low:,.0f}-{high:,.0f}, outside the polar files "
                     f"({polars[0].reynolds:,.0f}-{polars[-1].reynolds:,.0f}). The nearest polar is used.")
    return notes
