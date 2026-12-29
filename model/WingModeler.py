from __future__ import annotations

import csv
import glob
import math
import os
import re
from dataclasses import dataclass, field
from typing import Optional


def atmosphere(altitudeFt: float):
    tau = 1.0 - 6.87559e-6 * altitudeFt
    temperatureR = 518.67 * tau
    density = 0.0023769 * tau ** 4.2561
    speedOfSound = math.sqrt(1.4 * 1716.59 * temperatureR)
    return temperatureR, density, speedOfSound


def reynoldsNumber(speedFps: float, chordFt: float, altitudeFt: float) -> float:
    temperatureR, density, _speedOfSound = atmosphere(altitudeFt)
    viscosity = 3.170e-11 * temperatureR ** 1.5 * 734.7 / (temperatureR + 216.0)  # Sutherland, slug/(ft s)
    return density * speedFps * chordFt / viscosity


def mphToFps(speedMph: float) -> float:
    return speedMph * 1.46667


def interpolate1d(x, xs, ys):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:]):
        if x0 <= x <= x1:
            t = (x - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return ys[-1]


# Airfoil polar family
@dataclass
class AirfoilPolarPoint:
    reynolds: float
    mach: float
    clAlpha: float           # per radian
    alphaZeroLift: float      # radians
    clZero: float
    clMax: float
    cdMin: float
    cMac: float
    bucketCls: list = field(default_factory=list)  # low-lift side of the drag curve, up to minimum drag
    bucketCds: list = field(default_factory=list)

    def lowLiftDragRise(self, cl: float) -> float:
        """Drag above cdMin when flying at less lift than the minimum drag point."""
        if not self.bucketCls or cl >= self.bucketCls[-1]:
            return 0.0
        return interpolate1d(cl, self.bucketCls, self.bucketCds) - self.cdMin


class AirfoilPolarFamily:

    machReLine = re.compile(
        r"Mach\s*=\s*([\d.]+)\s*Re\s*=\s*([\d.]+)\s*e\s*([+-]?\d+)", re.IGNORECASE
    )

    def __init__(self, polarDir: str, symmetric: bool = False):
        self.symmetric = symmetric
        self.points: list[AirfoilPolarPoint] = []
        files = sorted(glob.glob(os.path.join(polarDir, "*.txt")))
        if not files:
            raise FileNotFoundError(f"No .txt polar files found in {polarDir}")
        for filePath in files:
            point = self.parsePolarFile(filePath)
            if point is not None:
                self.points.append(point)
        if not self.points:
            raise ValueError(f"Parsed 0 usable polars from {polarDir}")
        self.points.sort(key=lambda p: p.reynolds)

    def parsePolarFile(self, path: str) -> Optional[AirfoilPolarPoint]:
        with open(path, "r", errors="ignore") as fileHandle:
            lines = fileHandle.readlines()

        reynolds = mach = None
        headerIndex = None
        for i, line in enumerate(lines):
            match = self.machReLine.search(line)
            if match:
                mach = float(match.group(1))
                reynolds = float(match.group(2)) * (10 ** float(match.group(3)))
            if line.strip().lower().startswith("alpha") and "cl" in line.lower():
                headerIndex = i
        if reynolds is None or headerIndex is None:
            return None

        alphas, cls, cds, cms = [], [], [], []
        for line in lines[headerIndex + 2:]:
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                alphaVal, clVal, cdVal, _cdp, cmVal = (float(x) for x in parts[:5])
            except ValueError:
                continue
            alphas.append(alphaVal)
            cls.append(clVal)
            cds.append(cdVal)
            cms.append(cmVal)

        if len(alphas) < 5:
            return None
        return self.deriveProperties(reynolds, mach, alphas, cls, cds, cms, self.symmetric)

    @staticmethod
    def deriveProperties(reynolds, mach, alphas, cls, cds, cms, symmetric=False) -> AirfoilPolarPoint:
        window = (-5.0, 5.0) if symmetric else (-3.0, 5.0)
        linAlpha, linCl, linCm = [], [], []
        for a, cl, cm in zip(alphas, cls, cms):
            if window[0] <= a <= window[1]:
                linAlpha.append(math.radians(a))
                linCl.append(cl)
                linCm.append(cm)
        if len(linAlpha) < 3:
            linAlpha = [math.radians(a) for a in alphas]
            linCl = cls
            linCm = cms

        n = len(linAlpha)
        meanAlpha = sum(linAlpha) / n
        meanCl = sum(linCl) / n
        numerator = sum((a - meanAlpha) * (cl - meanCl) for a, cl in zip(linAlpha, linCl))
        denominator = sum((a - meanAlpha) ** 2 for a in linAlpha)
        clAlpha = numerator / denominator

        if symmetric:
            clZero = 0.0
            alphaZeroLift = 0.0
            cMac = 0.0
        else:
            clZero = meanCl - clAlpha * meanAlpha
            alphaZeroLift = -clZero / clAlpha
            cMac = sum(linCm) / len(linCm)

        clMax = max(cls)
        cdMin = min(cds)
        minIndex = cds.index(cdMin)
        bucket = []
        for cl, cd in sorted(zip(cls[:minIndex + 1], cds[:minIndex + 1]), reverse=True):
            if cl <= cls[minIndex]:
                bucket.insert(0, (cl, cd))

        return AirfoilPolarPoint(
            reynolds=reynolds, mach=mach, clAlpha=clAlpha, alphaZeroLift=alphaZeroLift,
            clZero=clZero, clMax=clMax, cdMin=cdMin, cMac=cMac,
            bucketCls=[p[0] for p in bucket], bucketCds=[p[1] for p in bucket],
        )

    def lowLiftDragRise(self, reynoldsQuery: float, cl: float) -> float:
        return interpolate1d(reynoldsQuery, [p.reynolds for p in self.points],
                             [p.lowLiftDragRise(cl) for p in self.points])

    def propertiesAt(self, reynoldsQuery: float) -> AirfoilPolarPoint:
        points = self.points
        reMin, reMax = points[0].reynolds, points[-1].reynolds
        if reynoldsQuery <= reMin:
            return points[0]
        if reynoldsQuery >= reMax:
            return points[-1]

        for lowPoint, highPoint in zip(points, points[1:]):
            if lowPoint.reynolds <= reynoldsQuery <= highPoint.reynolds:
                t = (reynoldsQuery - lowPoint.reynolds) / (highPoint.reynolds - lowPoint.reynolds)
                blend = lambda a, b: a + t * (b - a)
                return AirfoilPolarPoint(
                    reynolds=reynoldsQuery,
                    mach=blend(lowPoint.mach, highPoint.mach),
                    clAlpha=blend(lowPoint.clAlpha, highPoint.clAlpha),
                    alphaZeroLift=blend(lowPoint.alphaZeroLift, highPoint.alphaZeroLift),
                    clZero=blend(lowPoint.clZero, highPoint.clZero),
                    clMax=blend(lowPoint.clMax, highPoint.clMax),
                    cdMin=blend(lowPoint.cdMin, highPoint.cdMin),
                    cMac=blend(lowPoint.cMac, highPoint.cMac),
                )
        raise RuntimeError("Re interpolation failed unexpectedly.")


# DATCOM CLmax method, Gudmundsson Section 9.5.5
def parseAirfoilUpperSurface(datPath: str):
    """Selig format: TE to LE along upper surface, then back along lower."""
    with open(datPath, "r", errors="ignore") as fileHandle:
        lines = fileHandle.readlines()

    points = []
    for line in lines[1:]:
        parts = line.split()
        if len(parts) == 2:
            try:
                points.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    if len(points) < 10:
        raise ValueError(f"Could not parse coordinates from {datPath}")

    leIndex = min(range(len(points)), key=lambda i: points[i][0])
    upper = points[: leIndex + 1]
    return sorted(upper, key=lambda p: p[0])


def leadingEdgeParameter(datPath: str) -> float:
    upper = parseAirfoilUpperSurface(datPath)
    xs = [p[0] for p in upper]
    ys = [p[1] for p in upper]
    yAt015 = interpolate1d(0.015, xs, ys)
    yAt06 = interpolate1d(0.060, xs, ys)
    return 100.0 * (yAt06 - yAt015)


class DatcomModel:

    sweepsTable = [0, 10, 20, 30, 40, 50, 60]
    maxLiftRatioTable = {
        1.4: [0.89, 0.90, 0.93, 0.97, 1.03, 1.13, 1.28],
        1.6: [0.89, 0.89, 0.91, 0.94, 0.99, 1.05, 1.13],
        1.8: [0.89, 0.88, 0.89, 0.90, 0.93, 0.95, 0.98],
        2.0: [0.89, 0.88, 0.87, 0.86, 0.85, 0.84, 0.83],
        2.2: [0.89, 0.87, 0.84, 0.81, 0.78, 0.74, 0.70],
        2.4: [0.89, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60],
        2.6: [0.89, 0.83, 0.76, 0.70, 0.64, 0.57, 0.52],
    }

    machsTable = [0.2, 0.3, 0.4, 0.5, 0.6]
    machCorrTableSweep0 = {
        2.0: [0.0, -0.01, -0.02, -0.03, -0.05],
        2.25: [0.0, -0.05, -0.10, -0.15, -0.20],
        3.0: [0.0, -0.10, -0.20, -0.30, -0.40],
        4.0: [0.0, -0.15, -0.32, -0.48, -0.62],
        4.5: [0.0, -0.18, -0.38, -0.56, -0.72],
    }
    machCorrTableSweep20 = {
        2.0: [0.0, -0.01, -0.03, -0.04, -0.05],
        2.25: [0.0, -0.06, -0.11, -0.15, -0.15],
        2.5: [0.0, -0.08, -0.15, -0.20, -0.25],
        3.0: [0.0, -0.12, -0.22, -0.29, -0.35],
        4.0: [0.0, -0.18, -0.35, -0.47, -0.55],
        4.5: [0.0, -0.22, -0.43, -0.58, -0.68],
    }

    @classmethod
    def tableLookup(cls, table, keyVal, x, xs):
        keys = sorted(table.keys())
        if keyVal <= keys[0]:
            return interpolate1d(x, xs, table[keys[0]])
        if keyVal >= keys[-1]:
            return interpolate1d(x, xs, table[keys[-1]])
        for k0, k1 in zip(keys, keys[1:]):
            if k0 <= keyVal <= k1:
                y0 = interpolate1d(x, xs, table[k0])
                y1 = interpolate1d(x, xs, table[k1])
                t = (keyVal - k0) / (k1 - k0)
                return y0 + t * (y1 - y0)
        return interpolate1d(x, xs, table[keys[-1]])

    @staticmethod
    def taperRatioCorrectionFactor(taperRatio: float) -> float:
        base = 1 - taperRatio
        exponent = 1.5 + 0.8 * math.sin(math.pi * base ** 2) ** 0.4
        return 0.5 * math.sin(math.pi * base ** exponent)

    @classmethod
    def isHighAr(cls, aspectRatio, taperRatio, sweepLeDeg):
        c1 = cls.taperRatioCorrectionFactor(taperRatio)
        threshold = 4.0 / ((c1 + 1) * math.cos(math.radians(sweepLeDeg)))
        return aspectRatio > threshold, threshold

    @classmethod
    def maxLiftRatio(cls, dyPercent, sweepLeDeg):
        sweepClamped = max(0.0, min(60.0, sweepLeDeg))
        return cls.tableLookup(cls.maxLiftRatioTable, dyPercent, sweepClamped, cls.sweepsTable)

    @classmethod
    def machCorrection(cls, dyPercent, sweepLeDeg, mach):
        if mach <= 0.2:
            return 0.0
        machClamped = min(0.6, mach)
        corrAtSweep0 = cls.tableLookup(cls.machCorrTableSweep0, dyPercent, machClamped, cls.machsTable)
        if sweepLeDeg <= 0:
            return corrAtSweep0
        corrAtSweep20 = cls.tableLookup(cls.machCorrTableSweep20, dyPercent, machClamped, cls.machsTable)
        if sweepLeDeg >= 20:
            if sweepLeDeg > 20:
                print(f"[warn] sweep {sweepLeDeg:.1f} deg exceeds the 20 deg panel, extrapolating.")
            return corrAtSweep20
        t = sweepLeDeg / 20.0
        return corrAtSweep0 + t * (corrAtSweep20 - corrAtSweep0)

    @staticmethod
    def deltaAlphaStallDeg(dyPercent, sweepLeDeg):
        sweep = sweepLeDeg

        def curveUnder12(s):
            return 0.003020 * s ** 2 + 0.01954 * s + 1.729

        def curveAt2(s):
            return 0.001256 * s ** 2 + 0.09095 * s + 0.02991

        def curveAt3(s):
            return 0.0007883 * s ** 2 + 0.04332 * s + 1.212

        def curveAt4(s):
            return 0.00057 * s ** 2 - 0.01497 * s + 2.179

        anchorsDy = [1.2, 2.0, 3.0, 4.0]
        anchorsVal = [curveUnder12(sweep), curveAt2(sweep), curveAt3(sweep), curveAt4(sweep)]
        return interpolate1d(dyPercent, anchorsDy, anchorsVal)

    @classmethod
    def compute(cls, clMaxAirfoil, aspectRatio, taperRatio, sweepLeDeg, mach, dyPercent):
        passesCheck, threshold = cls.isHighAr(aspectRatio, taperRatio, sweepLeDeg)
        ratio = cls.maxLiftRatio(dyPercent, sweepLeDeg)
        deltaClMax = cls.machCorrection(dyPercent, sweepLeDeg, mach)
        clMaxZero = ratio * clMaxAirfoil + deltaClMax  # Eq 9-90
        deltaAlphaStall = cls.deltaAlphaStallDeg(dyPercent, sweepLeDeg)
        return {
            "clMaxZero": clMaxZero,
            "ratioClMaxClmax": ratio,
            "deltaClMaxMach": deltaClMax,
            "highArCheckPasses": passesCheck,
            "highArThreshold": threshold,
            "deltaAlphaStallDeg": deltaAlphaStall,
            "lepPercent": dyPercent,
        }


# Wing geometry, Section 9.2
@dataclass
class WingGeometry:
    aspectRatio: float
    taperRatio: float
    span: float

    wingArea: float = field(init=False)
    chordRoot: float = field(init=False)
    chordTip: float = field(init=False)
    chordMgc: float = field(init=False)
    yMgc: float = field(init=False)

    def __post_init__(self):
        self.wingArea = self.span ** 2 / self.aspectRatio  # Eq 9-28, rearranged
        self.chordRoot = 2 * self.wingArea / ((1 + self.taperRatio) * self.span)  # Eq 9-32
        self.chordTip = self.taperRatio * self.chordRoot  # Eq 9-10
        self.chordMgc = (2.0 / 3.0) * self.chordRoot * (
            1 + self.taperRatio + self.taperRatio ** 2
        ) / (1 + self.taperRatio)
        self.yMgc = (self.span / 6.0) * (1 + 2 * self.taperRatio) / (1 + self.taperRatio)


# Wing modeler
@dataclass
class WingReport:
    geometry: WingGeometry
    reynoldsMgc: float
    mach: float
    clAlphaPerRad: float
    clAlphaPerDeg: float
    clZero: float
    clMaxZero: float
    alphaZeroLiftDeg: float
    alphaStallDeg: float
    cdZero: float
    oswaldE: float
    inducedDragK: float
    cMac: float
    acOverChord: float
    clMaxMethod: str = "rapid"
    datcomInfo: Optional[dict] = None

    def csvFields(self):
        g = self.geometry
        fields = {
            "wingArea": g.wingArea,
            "aspectRatio": g.aspectRatio,
            "taperRatio": g.taperRatio,
            "span": g.span,
            "chordRoot": g.chordRoot,
            "chordTip": g.chordTip,
            "chordMgc": g.chordMgc,
            "yMgc": g.yMgc,
            "reynoldsMgc": self.reynoldsMgc,
            "mach": self.mach,
            "clAlphaPerRad": self.clAlphaPerRad,
            "clAlphaPerDeg": self.clAlphaPerDeg,
            "clZero": self.clZero,
            "clMaxZero": self.clMaxZero,
            "alphaZeroLiftDeg": self.alphaZeroLiftDeg,
            "alphaStallDeg": self.alphaStallDeg,
            "cdZero": self.cdZero,
            "oswaldE": self.oswaldE,
            "inducedDragK": self.inducedDragK,
            "cMac": self.cMac,
            "acOverChord": self.acOverChord,
            "clMaxMethod": self.clMaxMethod,
        }
        if self.datcomInfo:
            for key, value in self.datcomInfo.items():
                fields[f"datcom{key[0].upper()}{key[1:]}"] = value
        return fields

    def writeCsv(self, path):
        fields = self.csvFields()
        fileExists = os.path.exists(path)
        with open(path, "a", newline="") as fileHandle:
            writer = csv.DictWriter(fileHandle, fieldnames=list(fields.keys()))
            if not fileExists:
                writer.writeheader()
            writer.writerow(fields)


class WingModeler:

    def __init__(self, aspectRatio, taperRatio, span, polarFamily,
                 sweepC4Deg=0.0, sweepLeDeg=None, airfoilDatPath=None, clMaxFactor=1.0):
        self.geometry = WingGeometry(
            aspectRatio=aspectRatio, taperRatio=taperRatio, span=span
        )
        self.polars = polarFamily
        self.clMaxFactor = clMaxFactor
        self.sweepC4Rad = math.radians(sweepC4Deg)
        self.sweepLeDeg = sweepLeDeg if sweepLeDeg is not None else sweepC4Deg
        self.airfoilDatPath = airfoilDatPath
        self.lepPercent = (
            leadingEdgeParameter(airfoilDatPath) if airfoilDatPath else None
        )

    def evaluate(self, speedMph, altitudeFt=0.0) -> WingReport:
        g = self.geometry
        speedFps = mphToFps(speedMph)
        _temperatureR, _density, speedOfSound = atmosphere(altitudeFt)
        mach = speedFps / speedOfSound

        reynoldsMgc = reynoldsNumber(speedFps, g.chordMgc, altitudeFt)
        airfoil = self.polars.propertiesAt(reynoldsMgc)

        # Eq 9-72
        beta = math.sqrt(max(1e-6, 1 - mach ** 2))
        kappa = airfoil.clAlpha / (2 * math.pi)
        inner = 4 + (g.aspectRatio * beta / kappa) ** 2 * (
            1 + (math.tan(self.sweepC4Rad) ** 2) / beta ** 2
        )
        clAlpha = 2 * math.pi * g.aspectRatio / (2 + math.sqrt(inner))
        clAlphaPerDeg = math.radians(clAlpha)

        clZero = abs(airfoil.alphaZeroLift) * clAlpha  # Eq 9-67

        datcomInfo = None
        if self.lepPercent is not None:
            datcomInfo = DatcomModel.compute(
                clMaxAirfoil=self.clMaxFactor * airfoil.clMax, aspectRatio=g.aspectRatio, taperRatio=g.taperRatio,
                sweepLeDeg=self.sweepLeDeg, mach=mach, dyPercent=self.lepPercent,
            )
            clMaxZero = datcomInfo["clMaxZero"]
            alphaStallDeg = (
                clMaxZero / clAlphaPerDeg
                + math.degrees(airfoil.alphaZeroLift)
                + datcomInfo["deltaAlphaStallDeg"]
            )
            method = "datcom"
        else:
            clMaxZero = 0.9 * self.clMaxFactor * airfoil.clMax  # Eq 9-78
            alphaStallDeg = math.degrees(clMaxZero / clAlpha + airfoil.alphaZeroLift)
            method = "rapid"

        oswaldE = 1.78 * (1 - 0.045 * g.aspectRatio ** 0.68) - 0.64  # Section 9.5.12
        inducedDragK = 1.0 / (math.pi * g.aspectRatio * oswaldE)

        return WingReport(
            geometry=g,
            reynoldsMgc=reynoldsMgc,
            mach=mach,
            clAlphaPerRad=clAlpha,
            clAlphaPerDeg=clAlphaPerDeg,
            clZero=clZero,
            clMaxZero=clMaxZero,
            alphaZeroLiftDeg=math.degrees(airfoil.alphaZeroLift),
            alphaStallDeg=alphaStallDeg,
            cdZero=airfoil.cdMin,
            oswaldE=oswaldE,
            inducedDragK=inducedDragK,
            cMac=airfoil.cMac,
            acOverChord=0.25,
            clMaxMethod=method,
            datcomInfo=datcomInfo,
        )
