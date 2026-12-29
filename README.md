# RC Aircraft Optimizer

Finds the best electric RC configuration for a selected parameter. You set the ranges and [Optuna](https://optuna.org) searches for the best wing, airfoil, fuselage, payload, battery, motor and propeller.

It uses the same flight model as RC Aircraft Modeler.

## Setup

1. Install Python 3.12 or newer.
2. Download this repository and open a terminal in its folder.
3. Install the requirements: `python -m pip install -r requirements.txt`
4. Run it: `python RunOptimizer.py`

It runs as downloaded with made up fuselages and weights. The example takes about 3 minutes on 2 cores and less with more. For a quick first test, set `trialCount = 100`.

## Setting up your own study

`RunOptimizer.py` is the only script you need to edit.

**1. Choose a goal.** `score` is a formula, and the highest score wins:

| Goal | `score` |
|---|---|
| Longest flight | `"enduranceMin"` |
| Carry weight far | `"payloadLb * rangeMiles"` |
| Fast, with decent endurance | `"topSpeedMph / 60 + enduranceMin / 30"` |
| Lightest plane that meets the limits | `"-weightLb"` |

When you add two things together, divide each by a good value for it to normalize it. Otherwise the one with bigger numbers takes over. You can make any combination for any variable.

**2. Set the limits**, such as the highest stall speed you can land at. 0 turns a limit off.

**3. Set the ranges.** Use `(lowest, highest, step)` to search, or one number to keep something fixed:

```python
wingSpanFt = (4.0, 7.0, 0.25) # tries 4.0, 4.25, 4.5 ... 7.0
wingTaper = 0.8 # always 0.8
```

**4. Check the weights.** `fixedWeightLb`, `skinOzPerFt2`, `internalLbPerFt3` and the fuselage weights decide how heavy each design is, so use your own numbers.

### Names you can use in `score`

| Type | Names |
|---|---|
| Performance | `rangeMiles` `enduranceMin` `topSpeedMph` `stallSpeedMph` `climbRateFpm` `takeoffFt` `turnRateDegS` `thrustToWeight` `staticThrustLb` `peakCurrentA` `rangeSpeedMph` `enduranceSpeedMph` |
| Size and weight | `payloadLb` `weightLb` `emptyWeightLb` `wingAreaFt2` `wingLoadingOzFt2` `batteryWh` |
| Search ranges | `wingSpanFt` `wingAspectRatio` `wingTaper` `wingSweepDeg` `batteryCells` `batteryCapacityMah` `motorCount` `horizontalTailVolume` `verticalTailVolume` `tailArmChords` |

You can also use `+ - * / **`, `min`, `max`, `abs` and `sqrt`.

### Your own parts

| Part | How to add it |
|---|---|
| Motors | Add rows to `data/motors/MotorData.csv`. Use `motorNames` to search only some of them |
| Props | Add APC `PER3_*.dat` files to `data/props` |
| Airfoils | Add a `.dat` file or a 4-digit name such as `"NACA 4412"` to `wingAirfoils` |
| Fuselages | Add rows to `data/fuselages/fuselages.csv` |

For a fuselage, fill in either `cd` or `dragCsv`. `dragCsv` is an ANSYS or OpenVSP drag file in the same folder.

New airfoils are solved with [XFOIL](https://web.mit.edu/drela/Public/web/xfoil/). On Windows it downloads from MIT the first time it is needed. On Mac or Linux, install it yourself and set `xfoilPath`.

## Results

Saved in `results/<studyName>`:

| File | Contents |
|---|---|
| `topDesigns.csv` | **Start here:** the 20 best designs |
| `study.png` | How the score changes with each choice |
| `bestDesign/` | Full performance report for the best design |
| `bestWeights.csv` | Weight of each part of the best design |
| `bestSettings.txt` | The best design as settings for `RunAircraft.py` in RC Aircraft Modeler |
| `allDesigns.csv` | Every design tested, and why it failed if it did |

- **Stop early:** press Ctrl+C once. The results so far are written.
- **Continue:** run it again. To search longer, raise `trialCount`.
- **After changing a setting:** give `studyName` a new name. Old designs would no longer be comparable, so the script stops and tells you.
- **"Highest value allowed" notes:** the best design sits at the end of a range, so a wider range may score higher.

## How it searches

1. **Match motors and props:** pairs that go over the motor's current or power rating, or APC's RPM limit for the prop, are dropped.
2. **Search:** five separate Optuna searches share the work, so one bad start cannot spoil the study. Designs that miss a limit steer the search but do not count toward `trialCount`.
3. **Fine-tune:** the best designs are improved by trying nearby sizes, swapping parts, and changing two things at once, until nothing helps.

## Limits

- The best design is only as good as the model. Compare the top few designs instead of trusting small score differences.
- Structure is not checked. The weight formula does not add a stronger spar for a longer or thinner wing.
- The motor model has not been checked against a thrust stand yet.
- Tail size comes from the tail volumes you set. Balance and stability are not checked.

## Sources

- Aerodynamic and performance methods: Gudmundsson, *General Aviation Aircraft Design*
- Airfoil data: XFOIL 6.99 by Mark Drela and Harold Youngren (GPL), run as a separate program
- Prop data and RPM limits: APC Propellers
- A bunch of others I can't remember

 If you have any questions, comments, or suggestions, feel free to reach out to me at hydra@draconis-systems.com
 Thanks for stopping by :D
