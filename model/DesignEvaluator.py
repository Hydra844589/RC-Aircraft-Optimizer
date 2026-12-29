from __future__ import annotations

import ast
import csv
import glob
import math
import os
import re
from functools import lru_cache

import PerformanceModeler
from PerformanceModeler import (Aircraft, AircraftSettings, Powertrain, cruiseOnBattery, mphToFps,
                                turnLimitsAt)
from PropulsionModeler import ThrustAvailable, ThrustPoint
from TakeoffCalculator import TakeoffConfig, computeTakeoff, integrateGroundRun
from XfoilRunner import readCoordinates

# Reading each input file once per worker makes a design about 10 times faster to test
for name in ("AirfoilPolarFamily", "loadMotors", "loadFuselagePolar", "Propeller"):
    setattr(PerformanceModeler, name, lru_cache(None)(getattr(PerformanceModeler, name)))

gramsPerLb = 453.59237
rangeNames = ["wingAspectRatio", "wingSpanFt", "wingTaper", "wingSweepDeg", "payloadLb", "batteryCells",
              "batteryCapacityMah", "motorCount", "horizontalTailVolume", "verticalTailVolume", "tailArmChords"]
wholeNumbers = {"batteryCells", "motorCount"}
levelNames = ["rangeMiles", "rangeSpeedMph", "enduranceMin", "enduranceSpeedMph"]
resultNames = ["weightLb", "emptyWeightLb", "wingAreaFt2", "wingLoadingOzFt2", "batteryWh", "stallSpeedMph",
               "topSpeedMph", "staticThrustLb", "thrustToWeight", "peakCurrentA", "climbRateFpm", "takeoffFt",
               *levelNames, "turnRateDegS"]
scoreNames = set(rangeNames) | set(resultNames)
scoreFunctions = {"min": min, "max": max, "abs": abs, "sqrt": math.sqrt}

# APC RPM limits rev 5, limit x diameter in inches. Longer endings first
propRpmLimits = [("MRF", 105000), ("MR", 105000), ("SF", 65000), ("F", 120000), ("E", 150000), ("", 190000)]


def compileScore(text: str):
    tree = ast.parse(text, mode="eval")
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load, ast.Constant, ast.operator,
               ast.unaryop)
    used = set()
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError("score can only use names, numbers, + - * / ** and min, max, abs, sqrt")
        if isinstance(node, ast.Name) and node.id not in scoreFunctions:
            if node.id not in scoreNames:
                raise ValueError(f"score uses an unknown name: {node.id}")
            used.add(node.id)
    return compile(tree, "score", "eval"), used


def propInfo(path: str):
    name = os.path.splitext(os.path.basename(path))[0].replace("PER3_", "")
    match = re.match(r"(\d+(?:\.\d+)?)x(\d+(?:\.\d+)?)(.*)", name)
    if not match:
        return None
    ending = re.sub(r"[^A-Z]", "", match.group(3).upper())
    limit = next(value for text, value in propRpmLimits if ending.startswith(text))
    return {"path": path, "name": name, "diameterIn": float(match.group(1)), "pitchIn": float(match.group(2)),
            "maxRpm": limit / float(match.group(1))}


def airfoilShape(datPath: str):
    """Area and outline length of the airfoil with a chord of 1."""
    points = readCoordinates(datPath)
    pairs = list(zip(points, points[1:] + points[:1]))
    area = 0.5 * abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in pairs))
    return area, sum(math.dist(a, b) for a, b in pairs[:-1])


def pick(items, fraction):
    return items[min(int(fraction * len(items)), len(items) - 1)]


class DesignEvaluator:

    def __init__(self, settings: dict):
        self.s = settings
        self.scoreCode, used = compileScore(settings["score"])
        self.needLevel = bool(used & set(levelNames)) or settings["minRangeMiles"] > 0 or settings["minEnduranceMin"] > 0
        self.needTurn = "turnRateDegS" in used or settings["minTurnRateDegS"] > 0
        self.motors = [m for m in PerformanceModeler.loadMotors(settings["motorCsv"])
                       if m.weightG > 0 and m.maxCurrentA > 0
                       and (not settings["motorNames"]
                            or any(n.lower() in m.name.lower() for n in settings["motorNames"]))]
        paths = sorted(glob.glob(os.path.join(settings["propFolder"], "*.dat")))
        self.props = [p for p in map(propInfo, paths) if p]
        with open(settings["fuselageCsv"], newline="", encoding="utf-8-sig") as fileHandle:
            self.fuselages = {row["name"].strip(): row for row in csv.DictReader(fileHandle) if row["name"].strip()}
        self.shapes = {name: airfoilShape(files[1]) for name, files in settings["airfoilFiles"].items()}
        self.tailShape = airfoilShape(settings["tailFiles"][1])
        self.matches = settings.get("matches", {})

    def options(self, name):
        value = self.s[name]
        if not isinstance(value, (tuple, list)):
            return [value]
        low, high, step = value
        return [round(low + i * step, 6) for i in range(int((high - low) / step + 1e-6) + 1)]

    # Motor and prop pairs
    def matchProp(self, cells, count, propIndex):
        """Motors that stay inside their limits on this prop, weakest first."""
        s, prop, found = self.s, self.props[propIndex], []
        capacity = min(self.options("batteryCapacityMah"))
        for motorIndex, motor in enumerate(self.motors):
            if cells > motor.maxCells > 0:
                continue
            train = Powertrain(self.aircraftSettings(cells, count, capacity, motor, prop), self.rho())
            static = train.operate(0.0, 1.0, 1.0)
            if static is None or self.powertrainExcess(motor, prop, static) > 0:
                continue
            found.append((static.thrustLbf, motorIndex))
        return [motorIndex for _, motorIndex in sorted(found)]

    def powertrainExcess(self, motor, prop, point):
        s = self.s
        excess = [point.motorCurrentA / (motor.maxCurrentA * s["motorLimitFactor"]) - 1.0]
        if motor.maxPowerW > 0:
            excess.append(point.motorInputW / (motor.maxPowerW * s["motorLimitFactor"]) - 1.0)
        if s["checkPropRpm"]:
            excess.append(point.rpm / prop["maxRpm"] - 1.0)
        return max(0.0, *excess)

    def rho(self):
        return PerformanceModeler.atmosphere(self.s["altitudeFt"])[1]

    # Turning the search numbers into a design
    def resolve(self, params: dict) -> dict:
        design = {name: params.get(name, self.options(name)[0]) for name in rangeNames}
        for name in wholeNumbers:
            design[name] = int(round(design[name]))
        design["wingAirfoil"] = params.get("wingAirfoil", next(iter(self.shapes)))
        design["fuselage"] = params.get("fuselage", next(iter(self.fuselages)))
        matches = self.matches.get((design["batteryCells"], design["motorCount"]), {})
        usable = [i for i in matches if matches[i]]
        if not usable:
            return None
        diameter = min((self.props[i]["diameterIn"] for i in usable),
                       key=lambda d: (abs(d - params["propDiameterIn"]), d))
        sameSize = sorted((i for i in usable if self.props[i]["diameterIn"] == diameter),
                          key=lambda i: (self.props[i]["pitchIn"], self.props[i]["name"]))
        design["propIndex"] = pick(sameSize, params["propPitchPick"])
        design["motorIndex"] = pick(matches[design["propIndex"]], params["motorPick"])
        design["prop"] = self.props[design["propIndex"]]["name"]
        motor = self.motors[design["motorIndex"]]
        design["motor"], design["motorKv"] = motor.name, motor.kv
        return design

    def aircraftSettings(self, cells, count, capacityMah, motor, prop, **airframe) -> AircraftSettings:
        s = self.s
        values = dict(
            motorCsv=s["motorCsv"], propFile=prop["path"], wingPolarFolder="", wingAirfoilDat="",
            tailPolarFolder=s["tailFiles"][0], fuselageDragCsv="", motorName=motor.name, motorKv=motor.kv,
            weightLb=1.0, wingSpanFt=1.0, wingRootChordIn=1.0, wingTipChordIn=1.0, wingSweepDeg=0.0,
            flapDeltaClMax=s["flapDeltaClMax"], horizontalTailSpanIn=0.0, horizontalTailChordIn=0.0,
            verticalTailSpanIn=0.0, verticalTailChordIn=0.0, tailBoomLengthIn=0.0,
            tailBoomDiameterIn=s["tailBoomDiameterIn"], fuselageAreaFt2=0.0, fuselageCd=0.0,
            dragCrudFactor=s["dragCrudFactor"], clMaxFactor=s["clMaxFactor"], turnOswaldE=s["turnOswaldE"],
            motorCount=count, batteryCells=cells, batteryCapacityMah=capacityMah,
            batteryUseFraction=s["batteryUseFraction"], cellResistanceOhm=s["cellMilliohmAh"] / capacityMah,
            wireResistanceOhm=s["wireResistanceOhm"], motorLeadOhm=s["motorLeadOhm"], motorPoles=s["motorPoles"],
            motorInductanceUh=0.0, escDrive=s["escDrive"], escTimingDeg=s["escTimingDeg"],
            escSwitchOhm=s["escSwitchOhm"], escPwmKhz=s["escPwmKhz"], windingTempC=(s["windingTempF"] - 32.0) / 1.8,
            propTorqueFactor=s["propTorqueFactor"], altitudeFt=s["altitudeFt"], groundFriction=s["groundFriction"],
            obstacleHeightFt=50.0, cruiseHeightFt=s["cruiseHeightFt"], cruiseSpeedMph=0.0, speedStepMph=1.0,
            minCruiseStallRatio=s["minCruiseStallRatio"], turnBankAnglesDeg=[15, 30, 45, 60, 70, 75],
            turnStallMarginPct=s["turnStallMarginPct"], maxLoadFactor=s["maxLoadFactor"])
        values.update(airframe)
        return AircraftSettings(**values)

    def surfaceLb(self, areaFt2, chordFt, shape):
        areaFraction, outline = shape
        return (self.s["skinOzPerFt2"] / 16.0 * outline * areaFt2
                + self.s["internalLbPerFt3"] * areaFraction * areaFt2 * chordFt)

    def buildAircraft(self, design: dict):
        s = self.s
        span, taper = design["wingSpanFt"], design["wingTaper"]
        area = span ** 2 / design["wingAspectRatio"]
        root = 2.0 * area / (span * (1.0 + taper))
        chord = 2.0 / 3.0 * root * (1 + taper + taper ** 2) / (1 + taper)
        arm = design["tailArmChords"] * chord
        htArea = design["horizontalTailVolume"] * area * chord / arm  # Eq 11-20
        vtArea = design["verticalTailVolume"] * area * span / arm  # Eq 11-23
        htSpan = math.sqrt(s["horizontalTailAspectRatio"] * htArea)
        vtSpan = math.sqrt(s["verticalTailAspectRatio"] * vtArea)
        fuselage = self.fuselages[design["fuselage"]]
        motor, prop = self.motors[design["motorIndex"]], self.props[design["propIndex"]]
        hasBoom = s["tailBoomDiameterIn"] > 0
        batteryWh = design["batteryCells"] * 3.7 * design["batteryCapacityMah"] / 1000.0
        weights = {
            "wingWeightLb": self.surfaceLb(area, chord, self.shapes[design["wingAirfoil"]]),
            "tailWeightLb": (self.surfaceLb(htArea, htArea / htSpan, self.tailShape)
                             + self.surfaceLb(vtArea, vtArea / vtSpan, self.tailShape)),
            "boomWeightLb": s["tailBoomOzPerFt"] / 16.0 * arm if hasBoom else 0.0,
            "fuselageWeightLb": float(fuselage["weightLb"]),
            "motorWeightLb": motor.weightG / gramsPerLb * design["motorCount"],
            "batteryWeightLb": batteryWh / s["batteryWhPerLb"],
            "fixedWeightLb": s["fixedWeightLb"]}
        empty = sum(weights.values())
        dragCsv = (fuselage.get("dragCsv") or "").strip()
        aircraft = self.aircraftSettings(
            design["batteryCells"], design["motorCount"], design["batteryCapacityMah"], motor, prop,
            wingPolarFolder=s["airfoilFiles"][design["wingAirfoil"]][0],
            wingAirfoilDat=s["airfoilFiles"][design["wingAirfoil"]][1],
            weightLb=empty + design["payloadLb"], wingSpanFt=span, wingRootChordIn=12.0 * root,
            wingTipChordIn=12.0 * root * taper, wingSweepDeg=design["wingSweepDeg"],
            horizontalTailSpanIn=12.0 * htSpan, horizontalTailChordIn=12.0 * htArea / htSpan,
            verticalTailSpanIn=12.0 * vtSpan, verticalTailChordIn=12.0 * vtArea / vtSpan,
            tailBoomLengthIn=12.0 * arm if hasBoom else 0.0, fuselageAreaFt2=float(fuselage["refAreaFt2"]),
            fuselageCd=float(fuselage.get("cd") or 0.0),
            fuselageDragCsv=os.path.join(os.path.dirname(s["fuselageCsv"]), dragCsv) if dragCsv else "")
        return aircraft, {**weights, "emptyWeightLb": empty, "weightLb": empty + design["payloadLb"],
                          "wingAreaFt2": area, "wingLoadingOzFt2": 16.0 * (empty + design["payloadLb"]) / area,
                          "batteryWh": batteryWh, "tailArmFt": arm}

    # Testing a design. Cheap checks come first, and a design stops at the first group it fails
    def evaluate(self, params: dict) -> dict:
        design = self.resolve(params)
        if design is None:
            return {"design": {}, "results": {}, "violation": 10.0, "problem": "no motor fits this battery"}
        s = self.s
        aircraftSettings, r = self.buildAircraft(design)
        checks, stage = [], 0

        def over(text, value, limit):
            if limit > 0 and value > limit:
                checks.append((value / limit - 1.0, text))

        def under(text, value, limit):
            if limit > 0 and value < limit:
                checks.append((1.0 - value / limit, text))

        def finish():
            violation = 0.0
            if checks:
                violation = 4.0 - stage + sum(min(size, 1.0) for size, _ in checks) / len(checks)
            result = {"design": design, "results": r, "violation": violation,
                      "problem": max(checks)[1] if checks else ""}
            if not checks:
                result["score"] = float(eval(self.scoreCode, {"__builtins__": {}},
                                             {**scoreFunctions, **design, **r}))
                if not math.isfinite(result["score"]):
                    result.update(violation=1.0, problem="score is not a number")
            return result

        # Weight and stall
        aircraft = Aircraft(aircraftSettings)
        weight = aircraftSettings.weightLb
        stallClean = aircraft.stallSpeedMph()
        r["stallSpeedMph"] = aircraft.stallSpeedMph(s["flapDeltaClMax"])
        over("stall speed", r["stallSpeedMph"], s["maxStallSpeedMph"])
        over("weight", weight, s["maxWeightLb"])
        over("wingspan", design["wingSpanFt"], s["maxWingspanFt"])
        if checks:
            return finish()

        # Full throttle
        stage = 1
        train = Powertrain(aircraftSettings, aircraft.rho)
        motor, prop = self.motors[design["motorIndex"]], self.props[design["propIndex"]]
        points, speed = [], 0.0
        while speed <= 200.0:
            point = train.operate(speed, 1.0, 1.0)
            if point is None:
                break
            points.append((speed, point))
            if speed > stallClean and point.thrustLbf < aircraft.dragLbf(speed):
                break
            speed += 5.0
        if len(points) < 2:
            checks.append((1.0, "motor cannot turn the prop"))
            return finish()
        curve = ThrustAvailable([ThrustPoint(
            speedMph=v, rpm=p.rpm, thrustN=p.thrustLbf / 0.224809, thrustLbf=p.thrustLbf, currentA=p.packCurrentA,
            powerElecW=p.batteryW) for v, p in points])
        flying = [v for v, p in points if v >= stallClean and p.thrustLbf >= aircraft.dragLbf(v)]
        low = flying[-1] if flying else stallClean
        if curve.thrustLbfAt(low) < aircraft.dragLbf(low):
            checks.append((1.0, "not enough thrust to fly"))
            return finish()
        high = min(low + 5.0, curve.maxSpeedMph)
        for _ in range(12):
            middle = 0.5 * (low + high)
            if curve.thrustLbfAt(middle) >= aircraft.dragLbf(middle):
                low = middle
            else:
                high = middle
        topSpeed = low
        r["topSpeedMph"], r["staticThrustLb"] = topSpeed, points[0][1].thrustLbf
        r["thrustToWeight"] = r["staticThrustLb"] / weight
        inFlight = [p for v, p in points if v <= topSpeed + 5.0]
        r["peakCurrentA"] = max(p.packCurrentA for p in inFlight)
        excess = max(self.powertrainExcess(motor, prop, p) for p in inFlight)
        if excess > 0:
            checks.append((excess, "motor or prop limit"))
        if not train.propeller.inRange(points[0][1].rpm, 0.0):
            checks.append((0.5, "RPM outside the prop file"))
        over("battery discharge rate", r["peakCurrentA"] / (design["batteryCapacityMah"] / 1000.0), s["maxBatteryC"])
        under("top speed", topSpeed, s["minTopSpeedMph"])
        under("thrust to weight", r["thrustToWeight"], s["minThrustToWeight"])
        if checks:
            return finish()

        # Takeoff and climb
        stage = 2

        def climbFpm(speed):
            sine = min(1.0, (curve.thrustLbfAt(speed) - aircraft.dragLbf(speed)) / weight)
            return speed * mphToFps * sine * 60.0

        climbSpeed = max((stallClean + (topSpeed - stallClean) * i / 12.0 for i in range(13)), key=climbFpm)
        r["climbRateFpm"] = climbFpm(climbSpeed)
        atStall = aircraft.at(r["stallSpeedMph"])
        takeoff = computeTakeoff(TakeoffConfig(
            aircraftReport=atStall, thrustAvailable=curve, weight=weight, targetHeightFt=50.0, targetDistanceFt=1e9,
            flapDeltaClMax=s["flapDeltaClMax"], groundFrictionCoefficient=s["groundFriction"],
            altitudeFt=s["altitudeFt"], timeStepS=0.02))
        if not takeoff.succeeded:
            checks.append((1.0, "takeoff"))
            return finish()
        r["takeoffFt"] = takeoff.groundRunFt
        over("takeoff distance", r["takeoffFt"], s["maxTakeoffFt"])
        under("climb rate", r["climbRateFpm"], s["minClimbRateFpm"])
        if checks:
            return finish()

        # Range and endurance
        stage = 3
        if self.needLevel:
            takeoffMah = integrateGroundRun(
                atStall, curve, weight, s["altitudeFt"], atStall.wing.clZero, takeoff.vLiftoffFps,
                s["groundFriction"], 0.02, 60.0, 5000.0).mAh
            climbMah = curve.currentAAt(climbSpeed) * s["cruiseHeightFt"] / max(r["climbRateFpm"], 1.0) / 60.0 * 1000.0
            startSoc = 1.0 - (takeoffMah + climbMah) / design["batteryCapacityMah"]
            endSoc = 1.0 - s["batteryUseFraction"]
            if startSoc <= endSoc:
                checks.append((1.0, "battery too small for takeoff and climb"))
                return finish()
            slowest = min(max(s["minCruiseStallRatio"] * stallClean, stallClean), topSpeed)
            power = {}

            def powerAt(speed):
                if speed not in power:
                    point = train.holdThrust(speed, aircraft.dragLbf(speed), 0.5 * (startSoc + endSoc))
                    power[speed] = point.batteryW if point else math.inf
                return power[speed]

            grid = [slowest + (topSpeed - slowest) * i / 8.0 for i in range(9)]
            for kind, unit, cost in (("endurance", "enduranceMin", powerAt),
                                     ("range", "rangeMiles", lambda v: powerAt(v) / v)):
                best, step = min(grid, key=cost), (topSpeed - slowest) / 8.0
                for _ in range(3):
                    step *= 0.5
                    best = min((v for v in (best - step, best, best + step) if slowest <= v <= topSpeed), key=cost)
                cruise = cruiseOnBattery(aircraft, train, best, startSoc, endSoc, 4)
                if cruise is None:
                    checks.append((1.0, "cannot hold level flight"))
                    return finish()
                r[unit] = cruise.minutes if kind == "endurance" else cruise.rangeMiles
                r[kind + "SpeedMph"] = best
            under("range", r["rangeMiles"], s["minRangeMiles"])
            under("endurance", r["enduranceMin"], s["minEnduranceMin"])
            if checks:
                return finish()

        # Turns
        stage = 4
        if self.needTurn:
            rows = [turnLimitsAt(aircraft, curve, stallClean + (topSpeed - stallClean) * i / 16.0)
                    for i in range(1, 17)]
            r["turnRateDegS"] = max((row["sustainedTurnRateDegS"] for row in rows if row), default=0.0)
            under("turn rate", r["turnRateDegS"], s["minTurnRateDegS"])
        return finish()
