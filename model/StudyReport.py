from __future__ import annotations

import csv
import os
import re
from collections import Counter
from dataclasses import asdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from DesignEvaluator import rangeNames, resultNames
from PerformanceModeler import analyzeAircraft
from PerformanceReport import blue, orange, styleAxis, writeReport, writeRows

designColumns = ["wingSpanFt", "wingAspectRatio", "wingTaper", "wingSweepDeg", "wingAirfoil", "fuselage", "payloadLb",
                 "motor", "motorKv", "motorCount", "prop", "batteryCells", "batteryCapacityMah",
                 "horizontalTailVolume", "verticalTailVolume", "tailArmChords"]


def designRow(result):
    row = {"score": result.get("score"), "works": result["violation"] <= 0, "problem": result["problem"]}
    row.update({name: result["design"].get(name) for name in designColumns})
    row.update({name: result["results"].get(name) for name in resultNames})
    return row


def rangeEdges(check, design):
    notes = []
    for name in rangeNames:
        options = check.options(name)
        if len(options) > 1 and design[name] in (options[0], options[-1]):
            notes.append(f"{name} = {design[name]:g} is the {'lowest' if design[name] == options[0] else 'highest'} "
                         f"value allowed")
    return notes


def writeRunAircraftSettings(s, check, design, aircraft, path):
    """Lines to paste over the matching ones in RCAircraftModeler/RunAircraft.py."""
    airfoil = next(a for a, name in zip(s["wingAirfoils"], check.shapes) if name == design["wingAirfoil"])
    values = asdict(aircraft)
    lines = {"aircraftName": s["studyName"], "motorCsv": "data/motors/MotorData.csv",
             "propFile": "data/props/" + os.path.basename(aircraft.propFile), "wingAirfoil": airfoil,
             "tailAirfoil": s["tailAirfoil"], "ncrit": s["ncrit"], "windingTempF": s["windingTempF"],
             "fuselageDragCsv": aircraft.fuselageDragCsv}
    for name in ("weightLb", "wingSpanFt", "wingRootChordIn", "wingTipChordIn", "wingSweepDeg", "flapDeltaClMax",
                 "horizontalTailSpanIn", "horizontalTailChordIn", "verticalTailSpanIn", "verticalTailChordIn",
                 "tailBoomLengthIn", "tailBoomDiameterIn", "fuselageAreaFt2", "fuselageCd", "clMaxFactor",
                 "dragCrudFactor", "turnOswaldE", "motorName", "motorKv", "motorCount", "batteryCells",
                 "batteryCapacityMah", "batteryUseFraction", "cellResistanceOhm", "wireResistanceOhm", "motorLeadOhm",
                 "motorPoles", "propTorqueFactor", "escDrive", "escTimingDeg", "escSwitchOhm", "escPwmKhz",
                 "altitudeFt", "groundFriction", "cruiseHeightFt", "minCruiseStallRatio", "turnStallMarginPct",
                 "maxLoadFactor"):
        lines[name] = values[name]
    with open(path, "w", encoding="utf-8") as fileHandle:
        for name, value in lines.items():
            text = repr(value) if isinstance(value, str) else f"{value:.6g}"
            fileHandle.write(f"{name} = {text}\n")


def plotStudy(s, run, check, good, best, path):
    names = [n for n in rangeNames if len(check.options(n)) > 1]
    names += [n for n in ("wingAirfoil", "fuselage") if n in run.space] + ["prop"]
    columns = 3
    rowCount = -(-(len(names) + 1) // columns)
    figure, axes = plt.subplots(rowCount, columns, figsize=(13, 3.4 * rowCount), squeeze=False)
    flat = [axis for row in axes for axis in row]
    scores, high = [], None
    for trial in run.finished():
        if trial.user_attrs["violation"] <= 0:
            high = trial.value if high is None else max(high, trial.value)
        scores.append(high)
    flat[0].plot(range(1, len(scores) + 1), [float("nan") if v is None else v for v in scores], color=blue, linewidth=2)
    styleAxis(flat[0], "Best score so far", "Designs tested", "Score")
    values = [r["score"] for r in good]
    cutoff = sorted(values)[len(values) // 4]
    for axis, name in zip(flat[1:], names):
        data = [r["design"][name] for r in good]
        if isinstance(data[0], str):
            labels = sorted(set(data), key=lambda t: ([float(x) for x in re.findall(r"[\d.]+", t)], t))
            axis.set_xticks(range(len(labels)), labels, rotation=45 if len(labels) > 4 else 0)
            data, bestX = [labels.index(v) for v in data], labels.index(best["design"][name])
        else:
            bestX = best["design"][name]
        axis.scatter(data, values, s=12, color=blue, alpha=0.25, linewidths=0)
        axis.plot([bestX], [best["score"]], "o", color=orange, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
        styleAxis(axis, name, "", "Score")
        axis.set_ylim(bottom=cutoff - 0.02 * (max(values) - cutoff) if max(values) > cutoff else None)
    for axis in flat[len(names) + 1:]:
        axis.set_visible(False)
    figure.suptitle("Each dot is a working design (top 75%). Orange is the best one.", x=0.02, ha="left", fontsize=11)
    figure.tight_layout(pad=1.5, rect=(0, 0, 1, 0.98))
    figure.savefig(path, dpi=130, facecolor="white")
    plt.close(figure)


def writeStudyReport(s, check, run, folder, interrupted=False):
    results = list(run.seen.values())
    good = sorted((r for r in results if r["violation"] <= 0), key=lambda r: r["score"], reverse=True)
    failed = sorted((r for r in results if r["violation"] > 0), key=lambda r: r["violation"])
    writeRows(os.path.join(folder, "allDesigns.csv"), [designRow(r) for r in good + failed])
    if failed:
        print("\nWhy designs failed")
        for problem, count in Counter(r["problem"] for r in failed).most_common(6):
            print(f"  {count:6,} {problem}")
    if not good:
        print("\nNo design met every limit. Loosen the limit at the top of that list, or widen the ranges.")
        return
    writeRows(os.path.join(folder, "topDesigns.csv"), [designRow(r) for r in good[:20]])

    best = good[0]
    print(f"\nBest design, {s['score']} = {best['score']:.4g}")
    d = best["design"]
    for name in designColumns:
        print(f"  {name:<24}{d[name] if isinstance(d[name], str) else format(d[name], 'g')}")
    aircraft, weights = check.buildAircraft(d)
    writeRows(os.path.join(folder, "bestWeights.csv"),
              [{"item": k, "value": v} for k, v in weights.items() if k.endswith("Lb")])
    writeRunAircraftSettings(s, check, d, aircraft, os.path.join(folder, "bestSettings.txt"))
    plotStudy(s, run, check, good, best, os.path.join(folder, "study.png"))
    print("\nFull report for the best design")
    writeReport(analyzeAircraft(aircraft), os.path.join(folder, "bestDesign"))
    for note in rangeEdges(check, d):
        print(f"\nNOTE: {note}. A better design may be outside that range.")
    if interrupted:
        print("\nThe study was stopped early. Run it again to continue.")
    print(f"\nStart with {os.path.join(folder, 'topDesigns.csv')}")
