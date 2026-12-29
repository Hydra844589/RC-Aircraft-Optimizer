from __future__ import annotations

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

blue, orange, ink, softInk, gridGray = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def writeRows(path: str, rows: list):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fileHandle:
        writer = csv.DictWriter(fileHandle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if v is None else (round(v, 4) if isinstance(v, float) else v)
                             for k, v in row.items()})


def summaryRows(r) -> list:
    s, a, c = r.settings, r.aircraft, r.cruise
    static = r.curve.points[0]
    rate = max(r.limitRows, key=lambda row: row["sustainedTurnRateDegS"])
    corner = max(r.limitRows, key=lambda row: row["maxTurnRateDegS"])
    radiusRows = [row for row in r.limitRows if row["sustainedRadiusFt"]]
    rows = [
        ("Aircraft", "Wing area", a.wingAreaFt2, "ft2"),
        ("Aircraft", "Aspect ratio", a.aspectRatio, ""),
        ("Aircraft", "Wing loading", 16.0 * s.weightLb / a.wingAreaFt2, "oz/ft2"),
        ("Aircraft", "Static thrust to weight", static.thrustLbf / s.weightLb, ""),
        ("Speed", "Stall speed, clean", r.stallClean, "mph"),
        ("Speed", "Stall speed, flaps", r.stallFlaps, "mph"),
        ("Speed", "Top speed, full battery", r.topSpeed, "mph"),
        ("Speed", "Top speed, half battery", r.topSpeedHalf or None, "mph"),
        ("Takeoff and climb", "Ground roll", r.takeoff.groundRunFt if r.takeoff.succeeded else None, "ft"),
        ("Takeoff and climb", f"Distance to clear {s.obstacleHeightFt:.0f} ft",
         r.takeoff.totalDistanceFt if r.takeoff.succeeded else None, "ft"),
        ("Takeoff and climb", "Best climb rate", r.climbRate, "ft/min"),
        ("Takeoff and climb", "Best climb speed", r.climbSpeed, "mph"),
        ("Takeoff and climb", "Battery used", r.takeoffMah + r.climbMah, "mAh"),
        ("Range and endurance", "Longest range", r.bestRange.rangeMiles, "miles"),
        ("Range and endurance", "Speed for longest range", r.bestRange.speedMph, "mph"),
        ("Range and endurance", "Longest endurance", r.bestEndurance.minutes, "min"),
        ("Range and endurance", "Speed for longest endurance", r.bestEndurance.speedMph, "mph"),
        ("Cruise", "Speed", c.speedMph, "mph"),
        ("Cruise", "Range", c.rangeMiles, "miles"),
        ("Cruise", "Endurance", c.minutes, "min"),
        ("Cruise", "Throttle at start", 100.0 * c.first.throttle, "%"),
        ("Cruise", "Average current draw", c.averageCurrentA, "A"),
        ("Cruise", "Battery power at start", c.first.batteryW, "W"),
        ("Cruise", "Battery used in cruise", c.usedMah, "mAh"),
        ("Cruise", "Battery used per mile", c.usedMah / c.rangeMiles if c.rangeMiles else None, "mAh/mile"),
        ("Full throttle", "Static current", static.currentA, "A"),
        ("Full throttle", "Peak current", r.peak.currentA, "A"),
        ("Full throttle", "Current at top speed", r.curve.currentAAt(r.topSpeed), "A"),
        ("Full throttle", "Peak battery discharge", r.peak.currentA / (s.batteryCapacityMah / 1000.0), "C"),
        ("Turns", "Best sustained turn rate", rate["sustainedTurnRateDegS"], "deg/s"),
        ("Turns", "Speed for that turn", rate["speedMph"], "mph"),
        ("Turns", "Bank for that turn", rate["sustainedBankDeg"], "deg"),
        ("Turns", "Load factor in that turn", rate["sustainedLoadFactorG"], "g"),
    ]
    if radiusRows:
        tight = min(radiusRows, key=lambda row: row["sustainedRadiusFt"])
        rows += [("Turns", "Tightest sustained radius", tight["sustainedRadiusFt"], "ft"),
                 ("Turns", "Speed for that radius", tight["speedMph"], "mph")]
    rows += [("Turns", "Best momentary turn rate", corner["maxTurnRateDegS"], "deg/s"),
             ("Turns", "Speed for momentary turn", corner["speedMph"], "mph")]
    return rows


def printSummary(rows: list, warnings: list):
    group = None
    for section, item, value, unit in rows:
        if section != group:
            print(f"\n{section}")
            group = section
        text = "n/a" if value is None else (f"{value:,.0f}" if abs(value) >= 100 else f"{value:.1f}")
        print(f"  {item:<32}{text:>9} {unit}")
    for note in warnings:
        print(f"\nWARNING: {note}")


def styleAxis(axis, title: str, xLabel: str, yLabel: str):
    axis.set_title(title, loc="left", fontsize=11, color=ink, fontweight="bold")
    axis.set_xlabel(xLabel, color=softInk, fontsize=9)
    axis.set_ylabel(yLabel, color=softInk, fontsize=9)
    axis.tick_params(colors=softInk, labelsize=9, length=0)
    axis.grid(color=gridGray, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in axis.spines.values():
        side.set_visible(False)


def markBest(axis, x, y, text):
    axis.plot([x], [y], "o", color=blue, markersize=8, markeredgecolor="white", markeredgewidth=2)
    axis.annotate(text, (x, y), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9, color=ink)


def plotLevelFlight(r, path: str):
    rows = r.levelRows
    speeds = [row["speedMph"] for row in rows]
    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    pairs = (
        (axes[0][0], "Thrust and drag", "Pounds", "dragLbf", "Drag", "fullThrottleThrustLbf", "Full-throttle thrust"),
        (axes[0][1], "Battery current, full battery", "Amps", "startCurrentA", "Level flight",
         "fullThrottleCurrentA", "Full throttle"))
    for axis, title, unit, first, firstName, second, secondName in pairs:
        axis.plot(speeds, [row[first] for row in rows], color=blue, linewidth=2, label=firstName)
        axis.plot(speeds, [row[second] for row in rows], color=orange, linewidth=2, label=secondName)
        styleAxis(axis, title, "Speed (mph)", unit)
        axis.set_ylim(bottom=0, top=1.2 * max(max(row[first], row[second]) for row in rows))
        axis.legend(frameon=False, fontsize=9, labelcolor=ink, loc="upper left", ncol=2)
    for axis, title, unit, key, best, value, label in (
            (axes[1][0], "Range", "Miles", "rangeMiles", r.bestRange, r.bestRange.rangeMiles, "mi"),
            (axes[1][1], "Endurance", "Minutes", "enduranceMin", r.bestEndurance, r.bestEndurance.minutes, "min")):
        axis.plot(speeds, [row[key] for row in rows], color=blue, linewidth=2)
        styleAxis(axis, title, "Speed (mph)", unit)
        axis.set_ylim(0, 1.2 * value)
        markBest(axis, best.speedMph, value, f"{value:.1f} {label} at {best.speedMph:.0f} mph")
        axis.margins(x=0.12)
    figure.tight_layout(pad=2)
    figure.savefig(path, dpi=140, facecolor="white")
    plt.close(figure)


def plotTurns(r, path: str):
    rows = r.limitRows
    speeds = [row["speedMph"] for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    topRate = 1.18 * max(row["maxTurnRateDegS"] for row in rows)
    sustained = [row for row in rows if row["sustainedRadiusFt"]]
    radiusTop = 6.0 * min([row["minRadiusFt"] for row in rows if row["minRadiusFt"]])
    for axis, limitKey, heldKey, data in ((axes[0], "maxTurnRateDegS", "sustainedTurnRateDegS", rows),
                                          (axes[1], "minRadiusFt", "sustainedRadiusFt", sustained)):
        limit = [row for row in rows if row[limitKey]]
        axis.plot([row["speedMph"] for row in limit], [row[limitKey] for row in limit], color=orange,
                  linewidth=2, label="Momentary limit (stall or g)")
        axis.plot([row["speedMph"] for row in data], [row[heldKey] for row in data], color=blue, linewidth=2,
                  linestyle=(0, (5, 2)), label="Sustained limit (full throttle)")
    limits = {row["speedMph"]: row["maxBankDeg"] for row in rows}
    for bank in r.settings.turnBankAnglesDeg:
        cells = [row for row in r.bankLines if row["bankDeg"] == bank and limits.get(row["speedMph"], 0) >= bank]
        if not cells:
            continue
        for axis, key, top in ((axes[0], "turnRateDegS", topRate), (axes[1], "radiusFt", radiusTop)):
            shown = [row for row in cells if row[key] <= top]
            if not shown:
                continue
            axis.plot([row["speedMph"] for row in shown], [row[key] for row in shown], color="#b5b5b5",
                      linewidth=1, zorder=1)
            axis.annotate(f"{bank:.0f}° bank", (shown[-1]["speedMph"], shown[-1][key]),
                          textcoords="offset points", xytext=(4, 0), va="center", fontsize=8, color=softInk)
    styleAxis(axes[0], "Turn rate", "Speed (mph)", "Degrees per second")
    styleAxis(axes[1], "Turn radius", "Speed (mph)", "Feet")
    axes[0].set_ylim(0, topRate)
    axes[1].set_ylim(0, radiusTop)
    for axis in axes:
        axis.set_xlim(min(speeds) - 1, max(speeds) + 0.14 * (max(speeds) - min(speeds)))
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, fontsize=9, labelcolor=ink, loc="upper center", ncol=2)
    figure.tight_layout(pad=2, rect=(0, 0, 1, 0.96))
    figure.savefig(path, dpi=140, facecolor="white")
    plt.close(figure)


def writeReport(r, folder: str):
    os.makedirs(folder, exist_ok=True)
    rows = summaryRows(r)
    printSummary(rows, r.warnings)
    writeRows(os.path.join(folder, "summary.csv"),
              [{"section": g, "item": i, "value": v, "unit": u} for g, i, v, u in rows]
              + [{"section": "Warning", "item": note, "value": None, "unit": ""} for note in r.warnings])
    writeRows(os.path.join(folder, "levelFlight.csv"), r.levelRows)
    writeRows(os.path.join(folder, "turnTable.csv"), r.turnRows)
    writeRows(os.path.join(folder, "turnLimits.csv"), r.limitRows)
    plotLevelFlight(r, os.path.join(folder, "levelFlight.png"))
    plotTurns(r, os.path.join(folder, "turns.png"))
    print(f"\nSaved to {folder}")
