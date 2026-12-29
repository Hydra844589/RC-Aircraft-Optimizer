import os
import sys

projectFolder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(projectFolder, "model"))

from StudyRunner import runStudy

# study
studyName = "exampleoptimization" # results go to results/<studyName>
trialCount = 1000 # working designs to test
stopAfterNoImprovement = 2000 # stop after this many designs without a better one, 0 = never
workerCount = 0 # CPU cores to use, 0 = all but one
randomSeed = 1

# goal, always maximized. Use any names from the README, for example:
# "enduranceMin", "payloadLb * rangeMiles", "enduranceMin / 30 + topSpeedMph / 60", "-weightLb"
score = "payloadLb * rangeMiles"

# limits every design must meet, 0 = no limit
maxStallSpeedMph = 25.0 # flaps down
minTopSpeedMph = 55.0
minThrustToWeight = 0.5 # standing still
minClimbRateFpm = 0.0
maxTakeoffFt = 0.0 # ground roll
minRangeMiles = 0.0
minEnduranceMin = 0.0
minTurnRateDegS = 0.0 # best turn the motor can hold
maxWeightLb = 10.0
maxWingspanFt = 0.0
maxBatteryC = 30.0 # discharge rate at full throttle
motorLimitFactor = 1.0 # fraction of the motor's current and power rating to allow
checkPropRpm = True # stay under APC's RPM limit for each prop type

# search ranges: (lowest, highest, step), or one number to keep it fixed
wingAspectRatio = (5.0, 10.0, 0.5)
wingSpanFt = (4.0, 7.0, 0.25)
wingTaper = (0.6, 1.0, 0.1) # tip chord / root chord
wingSweepDeg = 0.0
payloadLb = (0.5, 5.0, 0.5)
batteryCells = (4, 8, 1)
batteryCapacityMah = (2000, 8000, 500)
motorCount = 1
horizontalTailVolume = 0.50
verticalTailVolume = 0.04
tailArmChords = 3.0 # wing to tail distance, in average wing chords

# choices, the optimizer picks one from each list
wingAirfoils = ["data/airfoils/SD7032.dat", "NACA 2412", "NACA 4412"] # .dat files or 4-digit names
motorNames = [] # for example ["Tornado T7", "EMAX"], empty = every motor in motorCsv
motorCsv = "data/motors/MotorData.csv"
propFolder = "data/props" # APC PER3_*.dat files
fuselageCsv = "data/fuselages/fuselages.csv" # one row per fuselage

# tail
tailAirfoil = "NACA 0009" # must be symmetric
horizontalTailAspectRatio = 4.0
verticalTailAspectRatio = 1.5
tailBoomDiameterIn = 0.0 # 0 = no separate boom
tailBoomOzPerFt = 0.0

# weight
skinOzPerFt2 = 0.21 # wing and tail skin
internalLbPerFt3 = 2.0 # wing and tail internal structure
batteryWhPerLb = 79.0 # an 8S 3300 mAh pack at 1.23 lb
fixedWeightLb = 2.0 # ESC, servos, radio, props, gear and everything else

# lift and drag corrections
ncrit = 9.0 # air smoothness: 9 = clean wing in calm air, 5 = rough or turbulent
clMaxFactor = 0.95 # XFOIL predicts too much lift, the SD7032 measured 0.93 to 0.96
flapDeltaClMax = 0.0 # CLmax added by flaps, 0 = no flaps
dragCrudFactor = 1.5 # estimate, multiplies zero-lift drag for gear, gaps and rough finish
turnOswaldE = 0.70 # wing efficiency in turns

# battery, motor and speed controller
batteryUseFraction = 0.80 # the rest is the landing reserve
cellMilliohmAh = 20.0 # estimate, 6 milliohm per cell at 3.3 Ah
wireResistanceOhm = 0.010 # estimate, battery to ESC
motorLeadOhm = 0.0063 # estimate, ESC to motor, measured across two leads
motorPoles = 14 # number of magnets
windingTempF = 176.0 # estimate
propTorqueFactor = 1.0 # 1.0 = APC data as published
escDrive = "sixStep" # "sixStep" for most RC ESCs, "sine" for FOC
escTimingDeg = 0.0 # how far the current leads
escSwitchOhm = 0.0015 # estimate
escPwmKhz = 24.0

# flight
altitudeFt = 0.0 # above sea level
groundFriction = 0.04 # about 0.04 pavement, 0.08 short grass
cruiseHeightFt = 200.0 # climb above the ground before cruise
minCruiseStallRatio = 1.2 # range and endurance speeds stay above this x stall speed
turnStallMarginPct = 10.0 # stay this far below CLmax
maxLoadFactor = 6.0 # estimate, g limit of the airframe, 0 = no limit
xfoilPath = "" # empty = find XFOIL, or download it on Windows

# nothing below here needs editing
settings = {name: value for name, value in list(globals().items())
            if not name.startswith("_") and isinstance(value, (int, float, str, bool, tuple, list))}

if __name__ == "__main__":
    runStudy(settings)
