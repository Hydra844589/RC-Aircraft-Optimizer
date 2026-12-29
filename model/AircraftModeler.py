from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, field
from typing import Optional, Union

from WingModeler import AirfoilPolarFamily, WingModeler, WingReport
from TailModeler import (
    WingReference,
    ConventionalTailResult,
    VOrATailResult,
    TailSurfaceAero,
    sizeConventionalTail,
    sizeVOrATail,
    tailSurfaceAero,
    writeReportCsv,
)
from FuselageModeler import loadFuselagePolar


def boomCd0Contribution(armLengthFt: float, radiusFrontFt: float, radiusRearFt: float,
                         wingAreaFt2: float, speedMph: float, altitudeFt: float) -> float:
    from WingModeler import mphToFps, reynoldsNumber

    diameter = radiusFrontFt + radiusRearFt
    if diameter <= 0 or armLengthFt <= 0:
        return 0.0

    fineness = armLengthFt / diameter
    speedFps = mphToFps(speedMph)
    reynolds = reynoldsNumber(speedFps, armLengthFt, altitudeFt)
    cf = 0.455 / (math.log10(max(reynolds, 10.0)) ** 2.58)  # Eq 16-46
    formFactor = 1 + 1.5 * fineness ** -1.5 + 7 * fineness ** -3  # Eq 16-133
    wettedArea = math.pi * diameter * armLengthFt

    return cf * formFactor * wettedArea / wingAreaFt2


@dataclass
class AircraftConfig:
    wingAspectRatio: float
    wingTaperRatio: float
    wingSpan: float
    wingPolarDir: str
    wingAirfoilDatPath: Optional[str] = None
    wingSweepC4Deg: float = 0.0

    # tail
    tailType: str = "conventional"
    tailTargetVHt: float = 0.7
    tailTargetVVt: float = 0.05
    tailBoomRadiusFront: float = 0.05
    tailBoomRadiusRear: float = 0.02
    tailAspectRatioHt: float = 4.0 # conventional only
    tailAspectRatioVt: float = 1.5 # conventional only
    tailAspectRatio: float = 4.0 # v/a tail panel only
    tailDihedralDeg: float = 35.0 # v/a tail only
    tailPolarDir: str = "airfoilPolarsTail"

    speedMph: float = 45.0
    altitudeFt: float = 0.0

    crudFactor: float = 1.25
    wingInterferenceFactor: float = 1.0  # Table 16-12: 1.0 well filleted, 1.1-1.4 unfilleted low wing
    tailInterferenceFactor: Optional[float] = None  # None, 1.05 conventional / 1.03 v-or-a-tail (Table 16-12)
    miscellaneousCd0: float = 0.0  # Section 16.4
    fuselageCd0: float = 0.0  # used only if fuselageHistoryCsvPath is None
    fuselageHistoryCsvPath: Optional[str] = None  # raw VSPAERO history CSV
    fuselageAlphaDeg: float = 0.0  # alpha at which to sample the fuselage polar
    fuselageVspaeroSref: Optional[float] = None  # Sref used in VSPAERO run


@dataclass
class AircraftReport:
    config: AircraftConfig
    wing: WingReport
    tailSizing: Union[ConventionalTailResult, VOrATailResult]
    tailAero: list
    cd0WingArea: float  # wing's own cd0
    cd0TailAreaWeighted: float  # sum of tail surfaces, area weighted to wing area
    fuselageCd0: float  # after any Sref rescale
    boomCd0: float  # tail boom
    fuselageCd0Raw: float  # from VSPAERO
    cd0BeforeCrud: float
    cd0Aircraft: float  # after crudFactor
    crudFactor: float

    def csvFields(self):
        return {
            "tailType": self.config.tailType,
            "speedMph": self.config.speedMph,
            "altitudeFt": self.config.altitudeFt,
            "wingArea": self.wing.geometry.wingArea,
            "wingSpan": self.wing.geometry.span,
            "wingClAlphaPerRad": self.wing.clAlphaPerRad,
            "wingClMaxZero": self.wing.clMaxZero,
            "wingAlphaStallDeg": self.wing.alphaStallDeg,
            "cd0WingArea": self.cd0WingArea,
            "wingInterferenceFactor": self.config.wingInterferenceFactor,
            "cd0TailAreaWeighted": self.cd0TailAreaWeighted,
            "tailInterferenceFactorUsed": (
                self.config.tailInterferenceFactor if self.config.tailInterferenceFactor is not None
                else (1.05 if self.config.tailType == "conventional" else 1.03)
            ),
            "miscellaneousCd0": self.config.miscellaneousCd0,
            "fuselageCd0Raw": self.fuselageCd0Raw,
            "fuselageVspaeroSref": self.config.fuselageVspaeroSref,
            "fuselageCd0": self.fuselageCd0,
            "boomCd0": self.boomCd0,
            "cd0BeforeCrud": self.cd0BeforeCrud,
            "crudFactor": self.crudFactor,
            "cd0Aircraft": self.cd0Aircraft,
        }

    def writeCsv(self, path):
        writeReportCsv(path, self.csvFields(), aircraftCsvFieldnames)


aircraftCsvFieldnames = [
    "tailType",
    "speedMph",
    "altitudeFt",
    "wingArea",
    "wingSpan",
    "wingClAlphaPerRad",
    "wingClMaxZero",
    "wingAlphaStallDeg",
    "cd0WingArea",
    "wingInterferenceFactor",
    "cd0TailAreaWeighted",
    "tailInterferenceFactorUsed",
    "miscellaneousCd0",
    "fuselageCd0Raw",
    "fuselageVspaeroSref",
    "fuselageCd0",
    "boomCd0",
    "cd0BeforeCrud",
    "crudFactor",
    "cd0Aircraft",
]


def runAircraftModel(config: AircraftConfig) -> AircraftReport:
    wingPolars = AirfoilPolarFamily(config.wingPolarDir)
    wing = WingModeler(
        aspectRatio=config.wingAspectRatio, taperRatio=config.wingTaperRatio,
        span=config.wingSpan, polarFamily=wingPolars,
        sweepC4Deg=config.wingSweepC4Deg, airfoilDatPath=config.wingAirfoilDatPath,
    )
    wingReport = wing.evaluate(speedMph=config.speedMph, altitudeFt=config.altitudeFt)

    wingRef = WingReference(
        wingArea=wingReport.geometry.wingArea,
        span=wingReport.geometry.span,
        chordMgc=wingReport.geometry.chordMgc,
    )

    tailPolars = AirfoilPolarFamily(config.tailPolarDir, symmetric=True)
    tailIF = (
        config.tailInterferenceFactor if config.tailInterferenceFactor is not None
        else (1.05 if config.tailType == "conventional" else 1.03)  # Table 16-12
    )

    if config.tailType == "conventional":
        tailSizing = sizeConventionalTail(
            wingRef, targetVHt=config.tailTargetVHt, targetVVt=config.tailTargetVVt,
            boomRadiusFront=config.tailBoomRadiusFront, boomRadiusRear=config.tailBoomRadiusRear,
            aspectRatioHt=config.tailAspectRatioHt, aspectRatioVt=config.tailAspectRatioVt,
        )
        htAero = tailSurfaceAero(
            "ht", tailSizing.htSpan, tailSizing.htChord, tailSizing.htAspectRatio,
            tailPolars, speedMph=config.speedMph, altitudeFt=config.altitudeFt,
        )
        vtAero = tailSurfaceAero(
            "vt", tailSizing.vtSpan, tailSizing.vtChord, tailSizing.vtAspectRatio,
            tailPolars, speedMph=config.speedMph, altitudeFt=config.altitudeFt,
        )
        tailAero = [htAero, vtAero]
        cd0TailAreaWeighted = tailIF * (
            htAero.cdZero * (tailSizing.htArea / wingRef.wingArea)
            + vtAero.cdZero * (tailSizing.vtArea / wingRef.wingArea)
        )
    elif config.tailType in ("v", "a"):
        tailSizing = sizeVOrATail(
            wingRef, tailType=config.tailType, dihedralDeg=config.tailDihedralDeg,
            targetVHt=config.tailTargetVHt, targetVVt=config.tailTargetVVt,
            boomRadiusFront=config.tailBoomRadiusFront, boomRadiusRear=config.tailBoomRadiusRear,
            aspectRatio=config.tailAspectRatio,
        )
        panelAero = tailSurfaceAero(
            "panel", tailSizing.span, tailSizing.chord, tailSizing.aspectRatio,
            tailPolars, speedMph=config.speedMph, altitudeFt=config.altitudeFt,
            dihedralDeg=tailSizing.dihedralDeg,
        )
        tailAero = [panelAero]
        cd0TailAreaWeighted = tailIF * panelAero.cdZero * (tailSizing.totalArea / wingRef.wingArea)
    else:
        raise ValueError(f"Unknown tailType '{config.tailType}' -- use 'conventional', 'v', or 'a'")

    cd0WingArea = wingReport.cdZero * config.wingInterferenceFactor
    if config.fuselageHistoryCsvPath:
        fuselagePolar = loadFuselagePolar(config.fuselageHistoryCsvPath)
        fuselageCd0Raw = fuselagePolar.cd0At(config.fuselageAlphaDeg)
        if config.fuselageVspaeroSref is not None:
            fuselageCd0 = fuselageCd0Raw * (config.fuselageVspaeroSref / wingRef.wingArea)
        else:
            fuselageCd0 = fuselageCd0Raw
    else:
        fuselageCd0Raw = config.fuselageCd0
        fuselageCd0 = config.fuselageCd0
    boomCd0 = boomCd0Contribution(
        armLengthFt=tailSizing.armLength,
        radiusFrontFt=config.tailBoomRadiusFront, radiusRearFt=config.tailBoomRadiusRear,
        wingAreaFt2=wingRef.wingArea, speedMph=config.speedMph, altitudeFt=config.altitudeFt,
    )
    cd0BeforeCrud = (
        cd0WingArea + cd0TailAreaWeighted + fuselageCd0 + boomCd0 + config.miscellaneousCd0
    )
    cd0Aircraft = cd0BeforeCrud * config.crudFactor

    return AircraftReport(
        config=config, wing=wingReport, tailSizing=tailSizing, tailAero=tailAero,
        cd0WingArea=cd0WingArea, cd0TailAreaWeighted=cd0TailAreaWeighted,
        fuselageCd0=fuselageCd0, fuselageCd0Raw=fuselageCd0Raw, boomCd0=boomCd0,
        cd0BeforeCrud=cd0BeforeCrud, cd0Aircraft=cd0Aircraft, crudFactor=config.crudFactor,
    )
