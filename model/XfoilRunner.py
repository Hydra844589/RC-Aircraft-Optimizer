from __future__ import annotations

import glob
import hashlib
import io
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

downloadUrl = "https://web.mit.edu/drela/Public/web/xfoil/XFOIL6.99.zip"
downloadSha256 = "e13e8fe5cc38d8ac2626e9d3b17643bdcfaa63791619f042afdaa7cd103bcb08"

defaultReynolds = [50e3, 75e3, 100e3, 150e3, 200e3, 300e3, 400e3, 600e3, 800e3, 1000e3, 1500e3, 2000e3, 3000e3]
alphaMin, alphaMax = -6.0, 20.0
runVersion = "1"  # change this when the XFOIL setup below changes, so old polars are not reused


class XfoilError(RuntimeError):
    pass


# Finding XFOIL
def findXfoil(xfoilPath: str = "", projectFolder: str = "") -> str:
    if xfoilPath:
        if os.path.isfile(xfoilPath):
            return os.path.abspath(xfoilPath)
        raise XfoilError(f"xfoilPath: file not found: {xfoilPath}")
    toolFolder = os.path.join(projectFolder, "xfoil")
    localExe = os.path.join(toolFolder, "xfoil.exe" if os.name == "nt" else "xfoil")
    if os.path.isfile(localExe):
        return os.path.abspath(localExe)
    onPath = shutil.which("xfoil")
    if onPath:
        return onPath
    if os.name == "nt":
        return downloadXfoil(toolFolder)
    raise XfoilError("XFOIL is not installed. Install it, then set xfoilPath to the program.")


def downloadXfoil(toolFolder: str) -> str:
    print("XFOIL not found. Downloading version 6.99 from MIT (3.8 MB)...")
    manual = f"Download {downloadUrl} yourself and put xfoil.exe in {toolFolder}"
    try:
        with urllib.request.urlopen(downloadUrl, timeout=60) as response:
            data = response.read()
    except OSError as error:
        raise XfoilError(f"The download failed ({error}). {manual}") from error
    if hashlib.sha256(data).hexdigest() != downloadSha256:
        raise XfoilError(f"The download did not match the expected file, so it was not used. {manual}")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        member = next((n for n in archive.namelist() if os.path.basename(n).lower() == "xfoil.exe"), None)
        if member is None:
            raise XfoilError(f"xfoil.exe is missing from the download. {manual}")
        os.makedirs(toolFolder, exist_ok=True)
        exePath = os.path.join(toolFolder, "xfoil.exe")
        with open(exePath, "wb") as fileHandle:
            fileHandle.write(archive.read(member))
    return os.path.abspath(exePath)


# Airfoil coordinates, always returned trailing edge -> top -> nose -> bottom
def nacaCoordinates(digits: str, pointCount: int = 80):
    camber, camberPos, thickness = int(digits[0]) / 100.0, int(digits[1]) / 10.0, int(digits[2:]) / 100.0
    if thickness <= 0 or (camber > 0) != (camberPos > 0):
        raise XfoilError(f"NACA {digits} is not a valid airfoil")
    top, bottom = [], []
    for i in range(pointCount + 1):
        x = 0.5 * (1 - math.cos(math.pi * i / pointCount))
        half = 5 * thickness * (0.2969 * math.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
                                + 0.2843 * x ** 3 - 0.1015 * x ** 4)
        y = slope = 0.0
        if camber > 0:
            side = camberPos if x < camberPos else 1 - camberPos
            offset = 0.0 if x < camberPos else 1 - 2 * camberPos
            y = camber / side ** 2 * (offset + 2 * camberPos * x - x ** 2)
            slope = math.atan(2 * camber / side ** 2 * (camberPos - x))
        top.append((x - half * math.sin(slope), y + half * math.cos(slope)))
        bottom.append((x + half * math.sin(slope), y - half * math.cos(slope)))
    return top[::-1] + bottom[1:]


def readCoordinates(datPath: str):
    points = []
    with open(datPath, "r", errors="ignore") as fileHandle:
        for line in fileHandle:
            parts = line.replace(",", " ").split()
            try:
                if len(parts) == 2:
                    points.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    if points and points[0][0] > 1.5 and points[0][1] > 1.5:  # Lednicer format: point counts, then each surface
        topCount = int(points[0][0])
        top, bottom = points[1:topCount + 1], points[topCount + 1:]
        points = top[::-1] + (bottom[1:] if bottom and bottom[0] == top[0] else bottom)
    if len(points) < 20:
        raise XfoilError(f"Found only {len(points)} coordinates in {datPath}")
    nose = min(range(len(points)), key=lambda i: points[i][0])
    if not 0 < nose < len(points) - 1:
        raise XfoilError(f"{datPath} must run from the trailing edge, around the nose, and back")
    quarter = max(1, nose // 2)
    if points[nose - quarter][1] < points[nose][1] and points[min(nose + quarter, len(points) - 1)][1] > points[nose][1]:
        points.reverse()
    return points


def loadAirfoil(airfoil: str):
    match = re.fullmatch(r"\s*naca[\s-]*(\d{4})\s*", airfoil, re.IGNORECASE)
    if match:
        return f"NACA{match.group(1)}", nacaCoordinates(match.group(1))
    if not os.path.isfile(airfoil):
        raise XfoilError(f"Airfoil not found: {airfoil}. Use a .dat file or a 4-digit name such as NACA 2412.")
    return os.path.splitext(os.path.basename(airfoil))[0], readCoordinates(airfoil)


def isSymmetric(points) -> bool:
    nose = min(range(len(points)), key=lambda i: points[i][0])
    top, bottom = points[nose::-1], points[nose:]
    for x, y in top:
        for (x0, y0), (x1, y1) in zip(bottom, bottom[1:]):
            if x0 <= x <= x1 and x1 > x0:
                if abs(y + y0 + (y1 - y0) * (x - x0) / (x1 - x0)) > 0.0005:
                    return False
                break
    return True


# Running XFOIL
def readPolar(path: str):
    rows = {}
    try:
        with open(path, "r", errors="ignore") as fileHandle:
            lines = fileHandle.readlines()
    except OSError:  # not written yet, or locked while XFOIL writes to it
        return rows
    for line in lines:
        try:
            values = [float(p) for p in line.split()[:5]]
        except ValueError:
            continue
        if len(values) == 5 and values[2] > 0 and all(math.isfinite(v) for v in values):
            rows[round(values[0], 3)] = values
    return rows


def runSweep(xfoilExe, points, reynolds, ncrit, alphaEnd, alphaStep, patienceS=5):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        def path(name):
            return os.path.join(folder, name)

        with open(path("foil.dat"), "w") as fileHandle:
            fileHandle.write("foil\n" + "".join(f"{x:.6f} {y:.6f}\n" for x, y in points))
        commands = ["PLOP", "G F", "", "LOAD foil.dat", "PPAR", "N 200", "", "", "PANE", "OPER", "ITER 100",
                    f"VISC {reynolds:.0f}", "VPAR", f"N {ncrit:g}", "", "PACC", "polar.txt", "",
                    f"ASEQ 0 {alphaEnd:g} {math.copysign(alphaStep, alphaEnd):g}", "PACC", "", "QUIT", ""]
        with open(path("commands.txt"), "w") as fileHandle:
            fileHandle.write("\n".join(commands))
        with open(path("commands.txt")) as inputFile, open(path("log.txt"), "w") as logFile:
            try:
                process = subprocess.Popen([xfoilExe], stdin=inputFile, stdout=logFile, stderr=subprocess.STDOUT,
                                           cwd=folder, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except OSError as error:
                raise XfoilError(f"Could not start XFOIL at {xfoilExe}: {error}") from error
            lastCount, lastProgress = 0, time.monotonic()
            while process.poll() is None:
                # XFOIL can hang near and past the stall, so stop it once it has what we need or makes no progress
                rows = readPolar(path("polar.txt"))
                if len(rows) != lastCount:
                    lastCount, lastProgress = len(rows), time.monotonic()
                if time.monotonic() - lastProgress > patienceS or (alphaEnd > 0 and trimAtStall(rows)[1]):
                    process.kill()
                    process.wait()
                    break
                time.sleep(0.1)
        rows = readPolar(path("polar.txt"))
        if not rows:
            with open(path("log.txt"), "r", errors="ignore") as fileHandle:
                if "Floating-point exception" in fileHandle.read():
                    raise XfoilError("This build of XFOIL crashes on start (seen in the Ubuntu and Debian package). "
                                     "Build it from the MIT source and set xfoilPath.")
        return rows


def trimAtStall(rows):
    """Cuts a polar at its first stall. Past that, XFOIL lift can climb again and give a false CLmax."""
    kept, peak = {}, -math.inf
    for alpha in sorted(a for a in rows if a >= 0):
        if kept and alpha - max(kept) > 1.01:
            break
        kept[alpha] = rows[alpha]
        peak = max(peak, rows[alpha][1])
        if alpha > 4 and rows[alpha][1] < peak - 0.03:
            return kept, True
    return kept, False


def isLevelingOff(rows) -> bool:
    last = max(rows, default=0.0)
    if last < 6:
        return False
    before = max(a for a in rows if a <= last - 1.0)
    return (rows[last][1] - rows[before][1]) / (last - before) < 0.05  # about half the normal slope per degree


def runPolar(xfoilExe, points, reynolds, ncrit, symmetric):
    best = {}
    for alphaStep in (0.5, 0.25, 0.2):  # smaller steps help when XFOIL stops early
        rows, stalled = trimAtStall(runSweep(xfoilExe, points, reynolds, ncrit, alphaMax, alphaStep))
        if stalled or max(rows, default=0.0) > max(best, default=0.0):
            best = rows
        if stalled:
            break
    if not stalled and not isLevelingOff(best):
        return None
    if symmetric:
        best.update({-a: [-r[0], -r[1], r[2], r[3], -r[4]] for a, r in list(best.items()) if a > 0})
    else:
        below = runSweep(xfoilExe, points, reynolds, ncrit, alphaMin, 0.5)
        best.update({a: r for a, r in below.items() if a < 0})
    return [best[a] for a in sorted(best)]


def writePolar(path, name, reynolds, ncrit, rows):
    temporary = path + ".tmp"
    with open(temporary, "w") as fileHandle:
        fileHandle.write(f"\n       XFOIL         Version 6.99\n\n Calculated polar for: {name}\n\n"
                         f" Mach =   0.000     Re = {reynolds / 1e6:9.3f} e 6     Ncrit = {ncrit:7.3f}\n\n"
                         "   alpha    CL        CD       CDp       CM\n"
                         "  ------ -------- --------- --------- --------\n")
        for alpha, cl, cd, cdp, cm in rows:
            fileHandle.write(f"{alpha:8.3f} {cl:8.4f} {cd:9.5f} {cdp:9.5f} {cm:8.4f}\n")
    os.replace(temporary, path)


def preparePolars(airfoil: str, cacheFolder: str, projectFolder: str = "", xfoilPath: str = "", ncrit: float = 9.0,
                  mustBeSymmetric: bool = False, reynoldsList=None):
    """Returns (polar folder, coordinate file). XFOIL only runs for polars that are not saved yet."""
    name, points = loadAirfoil(airfoil)
    if mustBeSymmetric and not isSymmetric(points):
        raise XfoilError(f"{name} is not symmetric, and the tail model needs a symmetric airfoil.")
    reynoldsList = sorted(reynoldsList or defaultReynolds)
    key = runVersion + f"{ncrit:g}" + "".join(f"{x:.5f},{y:.5f};" for x, y in points)
    folder = os.path.join(cacheFolder, f"{name}_n{ncrit:g}_{hashlib.sha256(key.encode()).hexdigest()[:8]}")
    os.makedirs(folder, exist_ok=True)

    datPath = os.path.join(folder, f"{name}.dat")
    if not os.path.isfile(datPath):
        with open(datPath, "w") as fileHandle:
            fileHandle.write(name + "\n" + "".join(f"{x:.6f} {y:.6f}\n" for x, y in points))

    def polarPath(reynolds):
        return os.path.join(folder, f"re{reynolds:08.0f}.txt")

    missing = [r for r in reynoldsList if not os.path.isfile(polarPath(r))]
    if missing:
        xfoilExe = findXfoil(xfoilPath, projectFolder)
        print(f"Running XFOIL for {name} at {len(missing)} Reynolds numbers...")
        symmetric = isSymmetric(points)
        with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
            results = list(pool.map(lambda r: runPolar(xfoilExe, points, r, ncrit, symmetric), missing))
        for reynolds, rows in zip(missing, results):
            if rows:
                writePolar(polarPath(reynolds), name, reynolds, ncrit, rows)
            else:
                print(f"  XFOIL did not reach stall at Re {reynolds:,.0f}, so that polar was skipped.")
    if len(glob.glob(os.path.join(folder, "re*.txt"))) < 2:
        raise XfoilError(f"XFOIL could not solve {name}. Check that the coordinates are smooth and complete.")
    return folder, datPath
