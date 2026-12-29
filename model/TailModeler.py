from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass

from WingModeler import AirfoilPolarFamily, atmosphere, mphToFps, reynoldsNumber


@dataclass
class WingReference:
    wingArea: float
    span: float
    chordMgc: float


def loadWingFromCsv(path: str, rowIndex: int = 0) -> WingReference:
    with open(path, "r", newline="") as fileHandle:
        rows = list(csv.DictReader(fileHandle))
    if not rows:
        raise ValueError(f"No rows found in {path}")
    if rowIndex >= len(rows):
        raise IndexError(f"{path} has {len(rows)} row(s), rowIndex={rowIndex} out of range")
    row = rows[rowIndex]
    return WingReference(
        wingArea=float(row["wingArea"]),
        span=float(row["span"]),
        chordMgc=float(row["chordMgc"]),
    )


tailSizingCsvFieldnames = [
    "tailType",
    "armLength",
    "targetVHt",
    "targetVVt",
    "dihedralDeg",
    "achievedVHt",
    "achievedVVt",
    "sizingDrivenBy",
    "totalArea",
    "span",
    "chord",
    "aspectRatio",
    "htArea",
    "htSpan",
    "htChord",
    "htAspectRatio",
    "vtArea",
    "vtSpan",
    "vtChord",
    "vtAspectRatio",
]

tailAeroCsvFieldnames = [
    "surfaceLabel",
    "reynolds",
    "mach",
    "clAlphaPerRad",
    "clMaxZero",
    "alphaZeroLift",
    "cMac",
    "cdZero",
    "dihedralDeg",
    "clAlphaHtEquivalent",
]


def writeReportCsv(path, fields, fieldnames):
    fileExists = os.path.exists(path)
    with open(path, "a", newline="") as fileHandle:
        writer = csv.DictWriter(fileHandle, fieldnames=fieldnames, restval="")
        if not fileExists:
            writer.writeheader()
        writer.writerow(fields)


def tailArm(wing: WingReference, targetVHt: float, targetVVt: float,
            boomRadiusFront: float, boomRadiusRear: float) -> float:
    numerator = wing.wingArea * (targetVHt * wing.chordMgc + targetVVt * wing.span)
    denominator = math.pi * (boomRadiusFront + boomRadiusRear)
    return math.sqrt(numerator / denominator)


@dataclass
class ConventionalTailResult:
    armLength: float
    targetVHt: float
    targetVVt: float
    htArea: float
    htSpan: float
    htChord: float
    htAspectRatio: float
    vtArea: float
    vtSpan: float
    vtChord: float
    vtAspectRatio: float

    def csvFields(self):
        return {
            "tailType": "conventional",
            "armLength": self.armLength,
            "targetVHt": self.targetVHt,
            "targetVVt": self.targetVVt,
            "htArea": self.htArea,
            "htSpan": self.htSpan,
            "htChord": self.htChord,
            "htAspectRatio": self.htAspectRatio,
            "vtArea": self.vtArea,
            "vtSpan": self.vtSpan,
            "vtChord": self.vtChord,
            "vtAspectRatio": self.vtAspectRatio,
        }

    def writeCsv(self, path):
        writeReportCsv(path, self.csvFields(), tailSizingCsvFieldnames)


@dataclass
class VOrATailResult:
    tailType: str
    armLength: float
    dihedralDeg: float
    targetVHt: float
    targetVVt: float
    achievedVHt: float
    achievedVVt: float
    sizingDrivenBy: str
    totalArea: float
    span: float
    chord: float
    aspectRatio: float

    def csvFields(self):
        return {
            "tailType": self.tailType,
            "armLength": self.armLength,
            "dihedralDeg": self.dihedralDeg,
            "targetVHt": self.targetVHt,
            "targetVVt": self.targetVVt,
            "achievedVHt": self.achievedVHt,
            "achievedVVt": self.achievedVVt,
            "sizingDrivenBy": self.sizingDrivenBy,
            "totalArea": self.totalArea,
            "span": self.span,
            "chord": self.chord,
            "aspectRatio": self.aspectRatio,
        }

    def writeCsv(self, path):
        writeReportCsv(path, self.csvFields(), tailSizingCsvFieldnames)


def sizeConventionalTail(wing: WingReference, targetVHt: float, targetVVt: float,
                         boomRadiusFront: float, boomRadiusRear: float,
                         aspectRatioHt: float, aspectRatioVt: float) -> ConventionalTailResult:
    arm = tailArm(wing, targetVHt, targetVVt, boomRadiusFront, boomRadiusRear)
    htArea = targetVHt * wing.wingArea * wing.chordMgc / arm  # Eq 11-20
    vtArea = targetVVt * wing.wingArea * wing.span / arm  # Eq 11-23
    htSpan = math.sqrt(aspectRatioHt * htArea)  # Eq 11-21
    vtSpan = math.sqrt(aspectRatioVt * vtArea)  # Eq 11-24
    return ConventionalTailResult(
        armLength=arm, targetVHt=targetVHt, targetVVt=targetVVt,
        htArea=htArea, htSpan=htSpan, htChord=htArea / htSpan, htAspectRatio=aspectRatioHt,
        vtArea=vtArea, vtSpan=vtSpan, vtChord=vtArea / vtSpan, vtAspectRatio=aspectRatioVt,
    )


def sizeVOrATail(wing: WingReference, tailType: str, dihedralDeg: float,
                 targetVHt: float, targetVVt: float,
                 boomRadiusFront: float, boomRadiusRear: float,
                 aspectRatio: float) -> VOrATailResult:
    if tailType not in ("v", "a"):
        raise ValueError("tailType must be 'v' or 'a' for sizeVOrATail")

    signedDihedral = abs(dihedralDeg) if tailType == "v" else -abs(dihedralDeg)
    gammaRad = math.radians(abs(dihedralDeg))

    arm = tailArm(wing, targetVHt, targetVVt, boomRadiusFront, boomRadiusRear)

    areaForHt = targetVHt * wing.wingArea * wing.chordMgc / (arm * math.cos(gammaRad))
    areaForVt = targetVVt * wing.wingArea * wing.span / (arm * math.sin(gammaRad))
    if areaForHt >= areaForVt:
        totalArea = areaForHt
        drivenBy = "HT"
    else:
        totalArea = areaForVt
        drivenBy = "VT"

    achievedVHt = totalArea * math.cos(gammaRad) * arm / (wing.wingArea * wing.chordMgc)
    achievedVVt = totalArea * math.sin(gammaRad) * arm / (wing.wingArea * wing.span)

    span = math.sqrt(aspectRatio * totalArea)
    chord = totalArea / span

    return VOrATailResult(
        tailType="vTail" if tailType == "v" else "aTail",
        armLength=arm, dihedralDeg=signedDihedral,
        targetVHt=targetVHt, targetVVt=targetVVt,
        achievedVHt=achievedVHt, achievedVVt=achievedVVt,
        sizingDrivenBy=drivenBy,
        totalArea=totalArea, span=span, chord=chord, aspectRatio=aspectRatio,
    )


@dataclass
class TailSurfaceAero:
    surfaceLabel: str
    reynolds: float
    mach: float
    clAlphaPerRad: float
    clMaxZero: float
    alphaZeroLift: float
    cMac: float
    cdZero: float
    dihedralDeg: float
    clAlphaHtEquivalent: float

    def csvFields(self):
        return {
            "surfaceLabel": self.surfaceLabel,
            "reynolds": self.reynolds,
            "mach": self.mach,
            "clAlphaPerRad": self.clAlphaPerRad,
            "clMaxZero": self.clMaxZero,
            "alphaZeroLift": self.alphaZeroLift,
            "cMac": self.cMac,
            "cdZero": self.cdZero,
            "dihedralDeg": self.dihedralDeg,
            "clAlphaHtEquivalent": self.clAlphaHtEquivalent,
        }

    def writeCsv(self, path):
        writeReportCsv(path, self.csvFields(), tailAeroCsvFieldnames)


def tailSurfaceAero(surfaceLabel: str, span: float, chord: float, aspectRatio: float,
                    polarFamily: AirfoilPolarFamily, speedMph: float, altitudeFt: float = 0.0,
                    sweepC4Deg: float = 0.0, dihedralDeg: float = 0.0) -> TailSurfaceAero:
    speedFps = mphToFps(speedMph)
    _temperatureR, _density, speedOfSound = atmosphere(altitudeFt)
    mach = speedFps / speedOfSound

    chordMgc = chord  # untapered tail panel, MGC is just the constant chord
    reynolds = reynoldsNumber(speedFps, chordMgc, altitudeFt)
    airfoil = polarFamily.propertiesAt(reynolds)

    beta = math.sqrt(max(1e-6, 1 - mach ** 2))
    kappa = airfoil.clAlpha / (2 * math.pi)
    sweepC4Rad = math.radians(sweepC4Deg)
    inner = 4 + (aspectRatio * beta / kappa) ** 2 * (
            1 + (math.tan(sweepC4Rad) ** 2) / beta ** 2
    )
    clAlpha = 2 * math.pi * aspectRatio / (2 + math.sqrt(inner))  # Eq 9-72

    clMaxZero = 0.9 * airfoil.clMax  # Eq 9-78

    gammaRad = math.radians(abs(dihedralDeg))
    clAlphaHtEquivalent = clAlpha * math.cos(gammaRad) ** 2  # Eq 24-143

    return TailSurfaceAero(
        surfaceLabel=surfaceLabel, reynolds=reynolds, mach=mach,
        clAlphaPerRad=clAlpha, clMaxZero=clMaxZero,
        alphaZeroLift=airfoil.alphaZeroLift, cMac=airfoil.cMac, cdZero=airfoil.cdMin,
        dihedralDeg=dihedralDeg, clAlphaHtEquivalent=clAlphaHtEquivalent,
    )
