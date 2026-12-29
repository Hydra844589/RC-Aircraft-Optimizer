from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Optional

from WingModeler import interpolate1d


def splitVspaeroBlocks(path: str):
    with open(path, "r", newline="", errors="ignore") as fileHandle:
        allRows = list(csv.reader(fileHandle))

    blocks = []
    current = []
    for row in allRows:
        if row and row[0] == "Results_Name":
            if current:
                blocks.append(current)
            current = []
            continue
        if row:
            current.append(row)
    if current:
        blocks.append(current)

    return [{r[0]: r[1:] for r in block} for block in blocks]


def findSummaryBlock(blocks, keyVariable: str = "CDtot"):
    """The summary/polar block is whichever block containing keyVariable
    has the most columns for it -- iteration-history blocks only have a
    few (iteration count), the real swept polar has one per sweep point."""
    candidates = [b for b in blocks if keyVariable in b]
    if not candidates:
        raise ValueError(f"No block in this file contains '{keyVariable}'")
    return max(candidates, key=lambda b: len(b[keyVariable]))


@dataclass
class FuselagePolar:
    alphaDeg: list
    cdTot: list
    cdo: list
    cdi: list
    clTot: list
    cmytot: list
    reynolds: list
    mach: list
    sourcePath: str

    def cd0At(self, alphaDegQuery: float) -> float:
        """Interpolated total fuselage CD at a given alpha."""
        return interpolate1d(alphaDegQuery, self.alphaDeg, self.cdTot)

    def cdoAt(self, alphaDegQuery: float) -> float:
        """Interpolated fuselage profile-only CDo (excludes CDi)."""
        return interpolate1d(alphaDegQuery, self.alphaDeg, self.cdo)

    def clAt(self, alphaDegQuery: float) -> float:
        return interpolate1d(alphaDegQuery, self.alphaDeg, self.clTot)

    def writeCsv(self, path: str):
        fieldnames = ["alphaDeg", "cdTot", "cdo", "cdi", "clTot", "cmytot", "reynolds", "mach"]
        with open(path, "w", newline="") as fileHandle:
            writer = csv.DictWriter(fileHandle, fieldnames=fieldnames)
            writer.writeheader()
            for i in range(len(self.alphaDeg)):
                writer.writerow({
                    "alphaDeg": self.alphaDeg[i], "cdTot": self.cdTot[i],
                    "cdo": self.cdo[i], "cdi": self.cdi[i], "clTot": self.clTot[i],
                    "cmytot": self.cmytot[i], "reynolds": self.reynolds[i], "mach": self.mach[i],
                })


def isAnsysDragCsv(path: str) -> bool:
    """ANSYS parameter-table export: '#' comment lines, then a 'Name,P1,P2' header."""
    with open(path, "r", errors="ignore") as fileHandle:
        for _, line in zip(range(40), fileHandle):
            if line.strip().replace(" ", "").lower().startswith("name,p1"):
                return True
    return False


def parseAnsysDragCsv(path: str) -> FuselagePolar:
    with open(path, "r", errors="ignore") as fileHandle:
        lines = [ln.rstrip("\n") for ln in fileHandle]

    meaning = {}
    headerIndex = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("#"):
            for part in stripped.lstrip("#").split(","):
                part = part.strip()
                if part[:1].upper() == "P" and " - " in part:
                    key, text = part.split(" - ", 1)
                    meaning[key.strip().upper()] = text.lower()
        elif stripped.replace(" ", "").lower().startswith("name,p"):
            headerIndex = i
            columns = [c.strip().upper() for c in stripped.split(",")]
            break
    if headerIndex is None:
        raise ValueError(f"{path}: no 'Name,P1,P2' header line found")

    dragCol = next((k for k, t in meaning.items() if "drag" in t or t.strip().startswith("cd")), None)
    alphaWords = ("aoa", "alpha", "angle", "degree", "rotat", "pitch", "attack")
    alphaCol = next((k for k, t in meaning.items()
                     if k != dragCol and any(w in t for w in alphaWords)), None)
    # Two-parameter file where only one column was recognised: the other one is the answer.
    if len(meaning) == 2:
        if dragCol is not None and alphaCol is None:
            alphaCol = next(k for k in meaning if k != dragCol)
        elif alphaCol is not None and dragCol is None:
            dragCol = next(k for k in meaning if k != alphaCol)
    if alphaCol is None or dragCol is None:
        raise ValueError(f"{path}: couldn't tell which column is AOA and which is drag from the "
                         f"'# ,P1 - ...' comment line (found: {meaning})")
    ia, idrag = columns.index(alphaCol), columns.index(dragCol)

    points = []
    for line in lines[headerIndex + 1:]:
        parts = [c.strip() for c in line.split(",")]
        if len(parts) <= max(ia, idrag):
            continue
        try:
            points.append((float(parts[ia]), float(parts[idrag])))
        except ValueError:
            continue
    if len(points) < 2:
        raise ValueError(f"{path}: fewer than 2 AOA/drag points parsed")
    points.sort()
    n = len(points)
    zeros = [0.0] * n
    return FuselagePolar(
        alphaDeg=[p[0] for p in points], cdTot=[p[1] for p in points],
        cdo=list(zeros), cdi=list(zeros), clTot=list(zeros), cmytot=list(zeros),
        reynolds=list(zeros), mach=list(zeros), sourcePath=path,
    )


def loadFuselagePolar(path: str) -> FuselagePolar:
    """Loads either a raw VSPAERO history export or an ANSYS AOA/drag-coefficient export
    (detected automatically from the file's header)."""
    if isAnsysDragCsv(path):
        return parseAnsysDragCsv(path)
    blocks = splitVspaeroBlocks(path)
    summary = findSummaryBlock(blocks, keyVariable="CDtot")

    def col(name, default="0"):
        values = summary.get(name)
        if values is None:
            n = len(summary["CDtot"])
            return [float(default)] * n
        return [float(v) for v in values]

    reynoldsRaw = summary.get("Re_1e6")
    reynolds = [float(v) * 1e6 for v in reynoldsRaw] if reynoldsRaw else col("Re_1e6")

    return FuselagePolar(
        alphaDeg=col("Alpha"), cdTot=col("CDtot"), cdo=col("CDo"), cdi=col("CDi"),
        clTot=col("CLtot"), cmytot=col("CMytot"), reynolds=reynolds, mach=col("Mach"),
        sourcePath=path,
    )
