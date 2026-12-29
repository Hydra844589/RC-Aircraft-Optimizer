import csv
import math
import os
from dataclasses import dataclass

nmToInLbf = 8.850746
celsiusRef = 25.0
copperTempCoeff = 0.00393
magnetTempCoeff = -0.0011 # flux change per C, typical neodymium
maxWindingTempC = 150.0 # typical enamel and magnet limit, for the warning flag
seaLevelDensity = 0.0023769 # slug/ft^3

# Phase peak volts available per volt of bus
driveVoltage = {"sixStep": math.pi / (3 * math.sqrt(3)), "sine": 1 / math.sqrt(3)}
# Extra copper loss from current harmonics
driveCopperFactor = {"sixStep": (math.pi / 3) ** 2, "sine": 1.0}

socTable = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
cellVoltTable = [3.27, 3.61, 3.69, 3.73, 3.77, 3.79, 3.82, 3.87, 3.92, 4.02, 4.11, 4.20]

# inputs
@dataclass
class Effects:
    temperature: bool = True
    wiring: bool = True
    batterySag: bool = True
    speedDependentDrag: bool = True
    inductance: bool = True
    saturation: bool = True
    escLoss: bool = True

@dataclass
class Motor:
    name: str
    kv: float # RPM/V
    noLoadCurrentA: float
    resistanceOhm: float # terminal to terminal at 25 C
    noLoadVoltage: float = 10.0
    maxCurrentA: float = 0.0
    maxPowerW: float = 0.0
    maxCells: float = 0.0
    weightG: float = 0.0
    poles: int = 14 # magnets not pole pairs
    inductanceH: float = None # per phase, wye equivalent (half of terminal to terminal)
    constantDragShare: float = 0.5 # part of no-load drag that ignores RPM
    saturationDrop: float = 0.03 # torque constant lost at max current
    kvDrive: str = "sixStep" # ESC type used when Kv was measured
    thermalResistance: float = 0.5 # C per W with prop airflow
    thermalTimeS: float = 60.0 # warm up time constant

    @property
    def polePairs(self):
        return self.poles / 2

    @property
    def kePhase(self):
        return 60 / (2 * math.pi * self.kv) * driveVoltage[self.kvDrive]

    @property
    def phaseInductance(self):
        if self.inductanceH is not None:
            return self.inductanceH
        if self.maxCurrentA <= 0:
            return 0.0
        return self.kePhase / self.polePairs / (2.7 * self.maxCurrentA)

@dataclass
class PowerSystem:
    cells: int = 8
    socFraction: float = 1.0
    packVoltage: float = None # fixed open circuit volts, overrides cells and soc
    cellResistanceOhm: float = 0.005
    dcWireOhm: float = 0.010 # battery to ESC, both wires
    motorLeadOhm: float = 0.0063 # ESC to motor, measured across two leads
    numMotors: int = 1 # motors sharing this pack
    driveType: str = "sixStep" # "sixStep" or "sine"
    currentLeadDeg: float = 0.0 # current angle ahead of back-EMF, + is advanced
    fetOhm: float = 0.0015 # one ESC switch leg
    pwmHz: float = 24000.0
    switchTimeS: float = 100e-9 # on plus off
    escIdleW: float = 2.0
    windingTempC: float = 80.0 # None solves for it
    runTimeS: float = None # used with windingTempC None, None is steady state
    ambientTempC: float = 25.0

    @property
    def openCircuitVoltage(self):
        if self.packVoltage is not None:
            return self.packVoltage
        return self.cells * interpolate(self.socFraction, socTable, cellVoltTable)

def interpolate(x, xs, ys):
    if x <= xs[0]:
        return ys[0]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])
    return ys[-1]

def loadMotors(filePath):
    motors = []
    with open(filePath, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            def value(key, default=0.0):
                try:
                    return float(row[key])
                except (KeyError, TypeError, ValueError):
                    return default
            motor = Motor(
                name=row["Name"].strip(), kv=value("kV"), noLoadCurrentA=value("Io (A)"),
                resistanceOhm=value("Rw (ohms)"), noLoadVoltage=value("Io Voltage", 10.0),
                maxCurrentA=value("Max Current (A)"), maxPowerW=value("Max Power (W)"),
                maxCells=value("Max Lipo Cells"), weightG=value("Weight (g)"),
            )
            if motor.kv > 0 and motor.resistanceOhm > 0:
                motors.append(motor)
    return motors

def findMotor(motors, name, kv=None):
    matches = [m for m in motors if name.lower() in m.name.lower() and (kv is None or abs(m.kv - kv) < 1)]
    for motor in matches:
        if motor.name.lower() == name.lower():
            return motor
    if matches:
        return matches[0]
    raise ValueError(f"No motor matching {name} {kv or ''}")

# propeller
class Propeller:
    def __init__(self, filePath, airDensity=seaLevelDensity):
        self.densityRatio = airDensity / seaLevelDensity
        self.blocks = []
        rpm, rows = None, []
        with open(filePath, encoding="utf-8", errors="ignore") as f:
            for line in list(f) + ["PROP RPM = 0"]:
                if "PROP RPM" in line:
                    if rows:
                        self.blocks.append((rpm, [list(c) for c in zip(*rows)]))
                    rpm, rows = float(line.split("=")[1]), []
                    continue
                cols = line.split()
                try:
                    speed, torque, thrust = float(cols[0]), float(cols[6]), float(cols[7])
                except (ValueError, IndexError):
                    continue
                if rpm and not any(math.isnan(v) for v in (speed, torque, thrust)):
                    rows.append((speed / rpm, torque / nmToInLbf / rpm ** 2, thrust / rpm ** 2))
        if not self.blocks:
            raise ValueError(f"No PROP RPM blocks found in {filePath}")
        self.blocks.sort(key=lambda b: b[0])
        self.rpmList = [b[0] for b in self.blocks]

    def at(self, rpm, speedMph=0.0):
        ratio = speedMph / max(rpm, 1.0)
        hi = next((i for i, r in enumerate(self.rpmList) if r >= rpm), len(self.rpmList) - 1)
        lo = max(hi - 1, 0)
        used = [self.rpmList[lo], self.rpmList[hi]]
        result = []
        for column in (1, 2):
            pair = [interpolate(ratio, self.blocks[i][1][0], self.blocks[i][1][column])
                    for i in (lo, hi)]
            coeff = pair[1] if lo == hi else interpolate(rpm, used, pair)
            result.append(coeff * rpm ** 2 * self.densityRatio)
        return result[0], result[1]

    def inRange(self, rpm, speedMph=0.0):
        nearest = min(self.blocks, key=lambda b: abs(b[0] - rpm))
        return (self.rpmList[0] <= rpm <= self.rpmList[-1]
                and speedMph / max(rpm, 1.0) <= nearest[1][0][-1])


# motor physics
def stateAtCurrent(motor, system, phaseCurrent, throttle, windingTempC, effects):
    volts = driveVoltage[system.driveType]
    harmonics = driveCopperFactor[system.driveType]
    tempC = windingTempC if effects.temperature else celsiusRef

    rWinding = 0.5 * motor.resistanceOhm * (1 + copperTempCoeff * (tempC - celsiusRef)) * harmonics
    rLead = 0.5 * system.motorLeadOhm * harmonics if effects.wiring else 0.0
    rFet = system.fetOhm * harmonics if effects.escLoss else 0.0
    rPhase = rWinding + rLead + rFet

    # Magnets are assumed to run at half the winding temperature rise
    ke = motor.kePhase * (1 + magnetTempCoeff * 0.5 * (tempC - celsiusRef))
    if effects.saturation and motor.maxCurrentA > 0:
        ratedPeak = motor.maxCurrentA / (1.5 * volts)
        ke *= max(1 - motor.saturationDrop * (phaseCurrent / ratedPeak) ** 2, 0.6)

    inductance = motor.phaseInductance if effects.inductance else 0.0
    lead = math.radians(system.currentLeadDeg)
    iq, idAxis = phaseCurrent * math.cos(lead), -phaseCurrent * math.sin(lead)
    pl = motor.polePairs * inductance

    # Speed where back-EMF + resistance + inductance use up the available volts
    a = (pl * iq) ** 2 + (ke + pl * idAxis) ** 2
    b = 2 * rPhase * iq * ke
    c = (rPhase * phaseCurrent) ** 2

    def speedAt(vEsc):
        root = b * b - 4 * a * (c - (throttle * vEsc * volts) ** 2)
        return (-b + math.sqrt(root)) / (2 * a) if root > 0 else -1.0

    rSource = 0.0
    if effects.batterySag and system.packVoltage is None:
        rSource += system.cells * system.cellResistanceOhm
    elif effects.batterySag:
        rSource += round(system.packVoltage / 3.8) * system.cellResistanceOhm
    if effects.wiring:
        rSource += system.dcWireOhm

    copperW = 1.5 * rWinding * phaseCurrent ** 2
    leadW = 1.5 * rLead * phaseCurrent ** 2
    voc = system.openCircuitVoltage

    def busBalance(vEsc):
        omega = speedAt(vEsc)
        if omega <= 0:
            return None
        gapW = 1.5 * ke * iq * omega
        escW = 0.0
        if effects.escLoss:
            escW = 1.5 * rFet * phaseCurrent ** 2 + system.escIdleW
            if throttle < 0.999 or system.driveType == "sine":
                legs = 1.0 if system.driveType == "sixStep" else 6 / math.pi
                escW += 0.5 * legs * vEsc * phaseCurrent * system.switchTimeS * system.pwmHz
        busCurrent = (gapW + copperW + leadW + escW) / vEsc
        return omega, gapW, escW, busCurrent

    # ESC voltage that matches what the pack delivers at that current
    vEsc, dropOhm = voc, system.numMotors * rSource
    for _ in range(40):
        found = busBalance(vEsc)
        if found is None:
            return None
        new = voc - found[3] * dropOhm
        if new < 0.4 * voc:
            return None
        settled = abs(new - vEsc) < 1e-8 * voc
        vEsc = new
        if settled:
            break
    else:
        return None
    omega, gapW, escW, busCurrent = found

    omegaRef = motor.kv * motor.noLoadVoltage * 2 * math.pi / 60
    dragTorque = motor.noLoadCurrentA * 60 / (2 * math.pi * motor.kv)
    if effects.speedDependentDrag:
        dragTorque *= motor.constantDragShare + (1 - motor.constantDragShare) * omega / omegaRef
    torque = 1.5 * ke * iq - dragTorque
    shaftW = torque * omega
    motorInW = gapW + copperW

    return {
        "rpm": omega * 60 / (2 * math.pi), "torqueNm": torque, "torqueInLbf": torque * nmToInLbf,
        "currentA": busCurrent, "phasePeakA": phaseCurrent, "escVoltage": vEsc,
        "inputPowerW": vEsc * busCurrent, "motorInputW": motorInW, "shaftPowerW": shaftW,
        "copperLossW": copperW, "dragLossW": dragTorque * omega,
        "leadLossW": leadW, "escLossW": escW,
        "motorEfficiency": shaftW / motorInW,
        "systemEfficiency": shaftW / (vEsc * busCurrent),
        "windingTempC": tempC, "overheats": tempC > maxWindingTempC,
    }

def solveAtTemp(motor, system, load, throttle, tempC, effects):
    def mismatch(current):
        state = stateAtCurrent(motor, system, current, throttle, tempC, effects)
        return state, (None if state is None else state["torqueNm"] - load(state["rpm"]))

    # Bracket the current where motor torque meets the load, then close in on it
    low = high = 0.05 * max(motor.noLoadCurrentA, 0.1)
    state, highGap = mismatch(high)
    if state is None:
        return None
    lowGap, best = highGap, state
    while highGap is not None and highGap < 0:
        low, lowGap = high, highGap
        high *= 1.6
        best, highGap = mismatch(high)
    if low == high:
        return best
    for step in range(80):
        useSecant = highGap is not None and step % 3 != 2
        mid = low + (high - low) * (-lowGap / (highGap - lowGap) if useSecant else 0.5)
        state, gap = mismatch(mid)
        if gap is not None and abs(gap) < 1e-7:
            return state
        if gap is None or gap >= 0:
            high, highGap, best = mid, gap, state
        else:
            low, lowGap = mid, gap
        if high - low < 1e-9 * high:
            break
    return best

def solveOperatingPoint(motor, system, load, throttle=1.0, effects=None):
    effects = effects or Effects()
    if not 0 < throttle <= 1:
        raise ValueError("throttle must be above 0 and at most 1")
    if system.windingTempC is not None or not effects.temperature:
        return solveAtTemp(motor, system, load, throttle, system.windingTempC or celsiusRef, effects)

    warmUp = 1.0 if system.runTimeS is None else 1 - math.exp(-system.runTimeS / motor.thermalTimeS)
    low, high = system.ambientTempC, 400.0
    for _ in range(25):
        tempC = 0.5 * (low + high)
        state = solveAtTemp(motor, system, load, throttle, tempC, effects)
        if state is None:
            return None
        lossW = state["copperLossW"] + state["dragLossW"]
        if system.ambientTempC + warmUp * motor.thermalResistance * lossW > tempC:
            low = tempC
        else:
            high = tempC
    state["windingTempC"] = tempC
    state["overheats"] = tempC > maxWindingTempC
    return state

def solveWithPropeller(motor, system, propeller, speedMph=0.0, throttle=1.0, effects=None):
    state = solveOperatingPoint(
        motor, system, lambda rpm: propeller.at(rpm, speedMph)[0], throttle, effects)
    if state is None:
        return None
    state["speedMph"] = speedMph
    state["throttle"] = throttle
    state["thrustLbf"] = propeller.at(state["rpm"], speedMph)[1]
    state["propDataInRange"] = propeller.inRange(state["rpm"], speedMph)
    state["overCurrent"] = motor.maxCurrentA > 0 and state["currentA"] > motor.maxCurrentA
    state["overPower"] = motor.maxPowerW > 0 and state["motorInputW"] > motor.maxPowerW
    return state

# output
def printHeader(label):
    print(f"\n{label:26s}{'RPM':>8s}{'Amps':>8s}{'Volts':>8s}{'Thrust':>9s}{'Torque':>10s}"
          f"{'Motor':>8s}{'System':>8s}")
    print(f"{'':26s}{'':8s}{'':8s}{'':8s}{'lbf':>9s}{'in-lbf':>10s}{'eff':>8s}{'eff':>8s}")

def printState(label, s):
    if s is None:
        print(f"{label:26s}  no operating point")
        return
    flags = (" OVER CURRENT" * s["overCurrent"] + " OVERHEATS" * s["overheats"]
             + " OUTSIDE PROP DATA" * (not s["propDataInRange"]))
    print(f"{label:26s}{s['rpm']:8.0f}{s['currentA']:8.1f}{s['escVoltage']:8.2f}{s['thrustLbf']:9.2f}"
          f"{s['torqueInLbf']:10.2f}{s['motorEfficiency']:8.1%}{s['systemEfficiency']:8.1%}{flags}")

def compareEffects(motor, system, propeller, speedMph=0.0, throttle=1.0):
    """Adds one effect at a time, starting from the simple model."""
    flags = {name: False for name in vars(Effects())}
    printHeader("Effect added")
    printState("simple model", solveWithPropeller(
        motor, system, propeller, speedMph, throttle, Effects(**flags)))
    for name in flags:
        flags[name] = True
        printState("+ " + name, solveWithPropeller(
            motor, system, propeller, speedMph, throttle, Effects(**flags)))

# efficiency map
def throttleForRpm(motor, system, current, rpm, tempC, effects):
    low, high = 0.0, 1.0
    for _ in range(30):
        mid = 0.5 * (low + high)
        state = stateAtCurrent(motor, system, current, mid, tempC, effects) if mid else None
        if state is None or state["rpm"] < rpm:
            low = mid
        else:
            high = mid
    return high

def buildEfficiencyMap(motor, system, maxPhaseCurrent, quantity="motorEfficiency",
                       effects=None, minRpm=300.0, gridSize=60):
    effects = effects or Effects()
    tempC = system.windingTempC if system.windingTempC is not None else 80.0
    rpmGrid, torqueGrid, efficiencyGrid = [], [], []
    current = 0.0
    step = maxPhaseCurrent / gridSize
    while current < maxPhaseCurrent:
        current += step
        full = stateAtCurrent(motor, system, current, 1.0, tempC, effects)
        if full is None or full["rpm"] <= minRpm:
            break
        start = throttleForRpm(motor, system, current, minRpm, tempC, effects)
        row = [stateAtCurrent(motor, system, current, start + (1 - start) * i / (gridSize - 1),
                              tempC, effects) for i in range(gridSize)]
        if any(state is None for state in row):
            continue
        rpmGrid.append([state["rpm"] for state in row])
        torqueGrid.append([state["torqueInLbf"] for state in row])
        efficiencyGrid.append([100 * max(state[quantity], 0.0) for state in row])
    if len(rpmGrid) < 2:
        raise ValueError("The motor can't reach enough points to draw a map")
    return rpmGrid, torqueGrid, efficiencyGrid

def plotEfficiencyMap(motor, system, propeller, propName, speedsMph=(0, 60),
                      quantity="motorEfficiency", contourStep=5,
                      outputFile="efficiencyMap.png", show=True):
    import matplotlib.pyplot as plt
    from matplotlib.patheffects import withStroke

    ink, mutedInk, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    ratedPeak = motor.maxCurrentA / (1.5 * driveVoltage[system.driveType])

    # Each prop line runs from full throttle down
    propLines = []
    for speed in speedsMph:
        line = [solveWithPropeller(motor, system, propeller, speed, t / 100)
                for t in range(100, 15, -5)]
        line = [state for state in line if state and state["propDataInRange"]]
        if line:
            propLines.append((speed, line))
    peaks = [line[0]["phasePeakA"] for _, line in propLines]
    maxPhaseCurrent = 1.25 * max(peaks + [ratedPeak])

    rpm, torque, efficiency = buildEfficiencyMap(motor, system, maxPhaseCurrent, quantity)
    fig, ax = plt.subplots(figsize=(10, 6.5), facecolor=surface)
    ax.set_facecolor(surface)
    top = max(max(row) for row in efficiency)
    levels = [contourStep * i for i in range(math.ceil(top / contourStep) + 1)]
    filled = ax.contourf(rpm, torque, efficiency, levels=levels, cmap="jet",
                         norm=plt.Normalize(0, top))
    lines = ax.contour(rpm, torque, efficiency, levels=levels[1:], colors="black", linewidths=0.8)
    # Label each contour once, on its high-torque side and clear of the prop lines
    spots = []
    for level in (v for v in levels if 0 < v < top):
        for column in (18, 26, 34, 42, 50):
            rows = [i for i in range(len(efficiency)) if efficiency[i][column] >= level]
            if rows and rows[-1] < len(efficiency) - 1:
                spots.append((rpm[rows[-1]][column], torque[rows[-1]][column]))
                break
    ax.clabel(lines, fmt="%d%%", fontsize=9, colors=ink, manual=spots)

    if ratedPeak > 0:
        rated = [stateAtCurrent(motor, system, ratedPeak, t / 100, system.windingTempC or 80.0,
                                Effects()) for t in range(1, 101)]
        rated = [s for s in rated if s and s["rpm"] >= 300]
        if rated:
            ax.plot([s["rpm"] for s in rated], [s["torqueInLbf"] for s in rated],
                    color="white", linewidth=2.5, linestyle="--",
                    path_effects=[withStroke(linewidth=4, foreground=ink)],
                    label=f"{motor.maxCurrentA:.0f} A motor rating")

    for (speed, line), style in zip(propLines, ("-", "-.", ":")):
        xs, ys = [s["rpm"] for s in line], [s["torqueInLbf"] for s in line]
        ax.plot(xs, ys, color=surface, linewidth=4.5, linestyle="-")
        ax.plot(xs, ys, color=ink, linewidth=2, linestyle=style,
                label=f"{propName}, {speed:.0f} mph")
        ax.plot(xs[0], ys[0], "o", color=ink, markersize=9,
                markeredgecolor=surface, markeredgewidth=2, clip_on=False)

    title = "Motor efficiency" if quantity == "motorEfficiency" else "Motor + ESC efficiency"
    ax.set_title(f"{title}: {motor.name} {motor.kv:.0f} Kv", loc="left", color=ink,
                 fontsize=13, pad=26)
    tempText = f"{system.windingTempC or 80.0:.0f} C winding"
    ax.text(0, 1.02, f"{system.openCircuitVoltage:.1f} V open circuit, {tempText}. "
            "Right edge is full throttle; dots are the full-throttle prop points.",
            transform=ax.transAxes, color=mutedInk, fontsize=9)
    ax.set_xlabel("RPM", color=mutedInk)
    ax.set_ylabel("Shaft torque (in-lbf)", color=mutedInk)
    ax.xaxis.set_major_formatter("{x:,.0f}")
    ax.tick_params(colors=mutedInk)
    ax.set_ylim(bottom=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    bar = fig.colorbar(filled, ax=ax, pad=0.02)
    bar.set_label(f"{title} (%)", color=mutedInk)
    ax.legend(loc="upper right", frameon=True, facecolor=surface, edgecolor="none", fontsize=9)
    fig.tight_layout()
    fig.savefig(outputFile, dpi=160)
    print(f"Saved {outputFile}")
    if show:
        plt.show()
    plt.close(fig)
