from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import pickle
import signal
import sys
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import optuna
from optuna.trial import TrialState, create_trial

from DesignEvaluator import DesignEvaluator, compileScore, propInfo, rangeNames, wholeNumbers
from FuselageModeler import loadFuselagePolar
from StudyReport import writeStudyReport
from XfoilRunner import XfoilError, preparePolars

# Changing these does not change how a design scores, so a study can still be continued
resumeSafe = {"projectFolder", "trialCount", "stopAfterNoImprovement", "workerCount", "randomSeed", "xfoilPath",
              "airfoilFiles", "tailFiles", "matches"}
pickNames = ("propPitchPick", "motorPick")
searchCount = 5  # separate searches from different starting points, so one bad start cannot spoil a study
evaluator = None


def startWorker(settings):
    global evaluator
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is handled by the main process
    evaluator = DesignEvaluator(settings)


def testDesign(params):
    try:
        return evaluator.evaluate(params)
    except (ValueError, ZeroDivisionError, OverflowError) as error:
        return {"design": {}, "results": {}, "violation": 10.0, "problem": f"could not solve: {error}"}


def matchProp(job):
    return job, evaluator.matchProp(*job)


# Checking the settings
def checkSettings(s):
    problems = []
    try:
        compileScore(s["score"])
    except (ValueError, SyntaxError) as error:
        problems.append(f"score: {error}")
    for name in rangeNames:
        value = s[name]
        values = value if isinstance(value, (tuple, list)) else (value,)
        if not all(isinstance(v, (int, float)) for v in values) or len(values) not in (1, 3):
            problems.append(f"{name}: use one number or (lowest, highest, step)")
        elif len(values) == 3 and (values[0] > values[1] or values[2] <= 0):
            problems.append(f"{name}: lowest must come before highest, and step must be above 0")
        elif min(values[:2]) < 0 or (values[0] == 0 and name not in ("wingSweepDeg", "payloadLb")):
            problems.append(f"{name}: must be above 0")
        elif name in wholeNumbers and any(v != int(v) for v in values):
            problems.append(f"{name}: must be whole numbers")
    for name in ("motorCsv", "fuselageCsv"):
        s[name] = os.path.join(s["projectFolder"], s[name])
        if not os.path.isfile(s[name]):
            problems.append(f"{name}: file not found: {s[name]}")
    s["propFolder"] = os.path.join(s["projectFolder"], s["propFolder"])
    if not any(propInfo(p) for p in glob.glob(os.path.join(s["propFolder"], "*.dat"))):
        problems.append(f"propFolder: no PER3_*.dat files in {s['propFolder']}")
    if not s["wingAirfoils"]:
        problems.append("wingAirfoils: list at least one airfoil")
    if not 0 < s["batteryUseFraction"] < 1:
        problems.append("batteryUseFraction must be between 0 and 1")
    if s["escDrive"] not in ("sixStep", "sine"):
        problems.append('escDrive must be "sixStep" or "sine"')
    if not problems:
        s["matches"], s["airfoilFiles"] = {}, {}
        try:
            check = DesignEvaluator({**s, "tailFiles": ("", os.path.join(
                s["projectFolder"], "data/airfoils/SD7032.dat"))})
            if not check.motors:
                problems.append("motorNames: no motor in motorCsv matches")
            if not check.fuselages:
                problems.append("fuselageCsv: the file has no fuselages in it")
            for name, row in check.fuselages.items():
                float(row["weightLb"]), float(row["refAreaFt2"])
                dragCsv = (row.get("dragCsv") or "").strip()
                if dragCsv:
                    loadFuselagePolar(os.path.join(os.path.dirname(s["fuselageCsv"]), dragCsv))
                elif not float(row.get("cd") or 0) > 0:
                    problems.append(f"fuselageCsv: {name} needs a cd or a dragCsv")
        except (KeyError, ValueError, TypeError, OSError) as error:
            problems.append(f"input files: {type(error).__name__}: {error}")
    if problems:
        sys.exit("Fix these in RunOptimizer.py:\n  " + "\n  ".join(problems))


def prepareAirfoils(s):
    def polars(airfoil, mustBeSymmetric=False):
        source = airfoil
        if airfoil.lower().endswith((".dat", ".txt")):
            source = os.path.join(s["projectFolder"], airfoil)
        xfoilPath = os.path.join(s["projectFolder"], s["xfoilPath"]) if s["xfoilPath"] else ""
        return preparePolars(source, os.path.join(s["projectFolder"], "data/airfoils/polars"), s["projectFolder"],
                             xfoilPath, s["ncrit"], mustBeSymmetric)

    try:
        for airfoil in s["wingAirfoils"]:
            files = polars(airfoil)
            s["airfoilFiles"][os.path.splitext(os.path.basename(files[1]))[0]] = files
        s["tailFiles"] = polars(s["tailAirfoil"], True)
    except XfoilError as error:
        sys.exit(str(error))


def fingerprint(s) -> str:
    digest = hashlib.sha256(json.dumps({k: v for k, v in s.items() if k not in resumeSafe}, sort_keys=True,
                                       default=str).encode())
    dataFolder = os.path.dirname(s["fuselageCsv"])
    paths = [s["motorCsv"], s["fuselageCsv"], *sorted(glob.glob(os.path.join(s["propFolder"], "*.dat"))),
             *sorted(glob.glob(os.path.join(dataFolder, "*.csv")))]
    paths += [os.path.join(s["projectFolder"], a) for a in s["wingAirfoils"] if a.lower().endswith((".dat", ".txt"))]
    for path in paths:
        with open(path, "rb") as fileHandle:
            digest.update(fileHandle.read())
    return digest.hexdigest()


# Search space
def searchSpace(s, check, matches):
    space = {}
    for name in rangeNames:
        options = check.options(name)
        if len(options) > 1:
            kind = optuna.distributions.IntDistribution if name in wholeNumbers else (
                optuna.distributions.FloatDistribution)
            space[name] = kind(options[0], options[-1], step=s[name][2])
    if len(check.shapes) > 1:
        space["wingAirfoil"] = optuna.distributions.CategoricalDistribution(list(check.shapes))
    if len(check.fuselages) > 1:
        space["fuselage"] = optuna.distributions.CategoricalDistribution(list(check.fuselages))
    diameters = [check.props[i]["diameterIn"] for props in matches.values() for i in props if props[i]]
    low, high = min(diameters), max(diameters)
    space["propDiameterIn"] = optuna.distributions.FloatDistribution(low, high)
    for name in pickNames:
        space[name] = optuna.distributions.FloatDistribution(0.0, 1.0)
    return space


def designKey(design):
    return tuple(design.get(k) for k in (*rangeNames, "wingAirfoil", "fuselage", "propIndex", "motorIndex"))


def isGood(trial):
    return trial.state == TrialState.COMPLETE and trial.user_attrs["violation"] <= 0


class StudyRun:

    def __init__(self, s, pool, space, check, savePath, code):
        self.s, self.pool, self.space, self.check = s, pool, space, check
        self.savePath, self.code = savePath, code
        warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        self.seen, self.best, self.good, self.sinceBest = {}, None, 0, 0
        self.studies = []
        for index, saved in enumerate(self.load()):
            sampler = optuna.samplers.TPESampler(
                seed=1000 * s["randomSeed"] + 100000 * index + len(saved), multivariate=True, constant_liar=True,
                n_startup_trials=5 * len(space), n_ei_candidates=48)
            study = optuna.create_study(direction="maximize", sampler=sampler)
            study.add_trials(saved)
            self.studies.append(study)
        for trial in self.finished():
            self.note(trial)

    def load(self):
        if not os.path.isfile(self.savePath):
            return [[] for _ in range(searchCount)]
        with open(self.savePath, "rb") as fileHandle:
            data = pickle.load(fileHandle)
        if data["code"] != self.code:
            sys.exit(f"The settings or input files changed since study '{self.s['studyName']}' was started, so its old "
                     f"designs no longer match.\nGive studyName a new name in RunOptimizer.py, or delete "
                     f"{os.path.dirname(self.savePath)}")
        return data["trials"]

    def save(self):
        temporary = self.savePath + ".tmp"
        with open(temporary, "wb") as fileHandle:
            pickle.dump({"code": self.code, "trials": [self.finishedIn(study) for study in self.studies]}, fileHandle)
        os.replace(temporary, self.savePath)

    @staticmethod
    def finishedIn(study):
        return study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))

    def finished(self):
        """Every finished design from all searches, in the order they were tested."""
        return sorted((t for study in self.studies for t in self.finishedIn(study)), key=lambda t: t.datetime_complete)

    def note(self, trial):
        """Counts a finished design. Repeats of the same design do not count again."""
        a = trial.user_attrs
        result = {k: a[k] for k in ("design", "results", "violation", "problem")}
        key = designKey(result["design"])
        isNew = key not in self.seen
        if isGood(trial):
            result["score"] = trial.value
            self.good += isNew
        self.seen[key] = result
        if isGood(trial) and (self.best is None or trial.value > self.best.value + 1e-9 * abs(self.best.value)):
            self.best, self.sinceBest = trial, 0
        else:
            self.sinceBest += 1

    def finish(self, study, trial, result):
        for name in ("design", "results", "violation", "problem"):
            trial.set_user_attr(name, result[name])
        trial.set_constraint("limits", result["violation"])
        self.note(study.tell(trial, result.get("score", 0.0)))

    def progress(self, start):
        best = f"{self.best.value:.4g}" if self.best else "none yet"
        print(f"\r  {self.good} working designs out of {len(self.seen)} tested, best score {best}, "
              f"{(time.time() - start) / 60:.1f} min   ", end="", flush=True)

    def search(self, workers):
        s, start = self.s, time.time()
        lastPrint = lastSave = start
        waiting, stop, repeats, asked, told = {}, "", 0, 0, len(self.finished())
        hardLimit = 20 * s["trialCount"]
        while not stop:
            while len(waiting) < workers + 2:
                study = self.studies[asked % len(self.studies)]
                asked += 1
                trial = study.ask(self.space)
                known = self.seen.get(designKey(self.check.resolve(trial.params) or {}))
                if known:
                    self.finish(study, trial, known)
                    told += 1
                    repeats += 1
                    if repeats >= 300:
                        stop = "every design it suggests has already been tested"
                        break
                else:
                    repeats = 0
                    waiting[self.pool.submit(testDesign, trial.params)] = (study, trial)
            if stop:
                break
            done, _ = wait(waiting, return_when=FIRST_COMPLETED)
            for future in done:
                self.finish(*waiting.pop(future), future.result())
                told += 1
            now = time.time()
            if now - lastPrint > 1.0:
                self.progress(start)
                lastPrint = now
            if now - lastSave > 30.0:
                self.save()
                lastSave = now
            if self.good >= s["trialCount"]:
                stop = "reached trialCount"
            elif 0 < s["stopAfterNoImprovement"] <= self.sinceBest:
                stop = f"no better design in the last {self.sinceBest} tries"
            elif told >= hardLimit:
                stop = f"{hardLimit} designs tested"
        for future, (study, trial) in waiting.items():
            self.finish(study, trial, future.result())
        self.progress(start)
        print(f"\n  Search stopped: {stop}")

    def nearby(self, params, name):
        """One step up and down for a range, or every other choice in a list."""
        if name in ("wingAirfoil", "fuselage"):
            return [v for v in self.space[name].choices if v != params[name]]
        options = self.check.options(name)
        at = min(range(len(options)), key=lambda i: abs(options[i] - params[name]))
        values = [options[i] for i in (at - 1, at + 1) if 0 <= i < len(options)]
        return [int(v) for v in values] if name in wholeNumbers else values

    def singleChanges(self, params):
        base = self.check.resolve(params)
        propIndex, motorIndex = base["propIndex"], base["motorIndex"]
        for name in self.space:
            if name != "propDiameterIn" and name not in pickNames:
                for value in self.nearby(params, name):
                    yield self.withPair({**params, name: value}, propIndex, motorIndex)
        for other in self.check.matches[(base["batteryCells"], base["motorCount"])]:
            yield self.withPair(params, other, motorIndex)
        yield from self.everyMotor(params, propIndex)

    def pairedChanges(self, params):
        """Two changes at once, each also with the other motors that do best here."""
        base = self.check.resolve(params)
        propIndex = base["propIndex"]
        scores = {}
        for changed in self.everyMotor(params, propIndex):
            design = self.check.resolve(changed)
            scores[design["motorIndex"]] = self.seen.get(designKey(design), {}).get("score", -math.inf)
        motors = sorted(scores, key=scores.get, reverse=True)[:5]
        names = [n for n in self.space if n != "propDiameterIn" and n not in pickNames]
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                for a in self.nearby(params, first):
                    for b in self.nearby(params, second):
                        for motorIndex in motors:
                            yield self.withPair({**params, first: a, second: b}, propIndex, motorIndex)
        # Any battery voltage or motor count, with every motor that fits this prop
        for cells, count in self.check.matches:
            changed = dict(params)
            for name, value in (("batteryCells", cells), ("motorCount", count)):
                if name in self.space:
                    changed[name] = value
            yield from self.everyMotor(changed, propIndex)

    def everyPowertrain(self, params):
        """Every battery voltage, prop and motor on this airframe, with the battery energy kept about the same."""
        base = self.check.resolve(params)
        energy = base["batteryCells"] * base["batteryCapacityMah"]
        for cells, count in self.check.matches:
            changed = dict(params)
            for name, value in (("batteryCells", cells), ("motorCount", count)):
                if name in self.space:
                    changed[name] = value
            if "batteryCapacityMah" in self.space:
                changed["batteryCapacityMah"] = min(self.check.options("batteryCapacityMah"),
                                                    key=lambda c: abs(c - energy / cells))
            for propIndex in self.check.matches[(cells, count)]:
                yield from self.everyMotor(changed, propIndex)

    def everyMotor(self, params, propIndex):
        design = {name: int(params.get(name, self.check.options(name)[0])) for name in ("batteryCells", "motorCount")}
        for motorIndex in self.check.matches[(design["batteryCells"], design["motorCount"])].get(propIndex, []):
            yield self.withPair(params, propIndex, motorIndex)

    def withPair(self, params, propIndex, motorIndex):
        """Search numbers for this exact prop and motor, or the closest motor by thrust if it does not fit."""
        design = {name: params.get(name, self.check.options(name)[0]) for name in ("batteryCells", "motorCount")}
        matches = self.check.matches.get((int(design["batteryCells"]), int(design["motorCount"])), {})
        motors = matches.get(propIndex)
        if not motors:
            return None
        prop = self.check.props[propIndex]
        sameSize = sorted((i for i in matches if matches[i] and self.check.props[i]["diameterIn"] == prop["diameterIn"]),
                          key=lambda i: (self.check.props[i]["pitchIn"], self.check.props[i]["name"]))
        at = motors.index(motorIndex) + 0.5 if motorIndex in motors else params["motorPick"] * len(motors)
        return {**params, "propDiameterIn": prop["diameterIn"],
                "propPitchPick": (sameSize.index(propIndex) + 0.5) / len(sameSize),
                "motorPick": min(at / len(motors), 1.0)}

    def improve(self, study, current, changes):
        """Tests a set of changes and returns the best design found."""
        jobs = {}
        for params in changes:
            if params:
                jobs.setdefault(designKey(self.check.resolve(params)), params)
        keys = [k for k in jobs if k not in self.seen]
        fresh = dict(zip(keys, self.pool.map(testDesign, [jobs[k] for k in keys], chunksize=4)))
        for key, params in jobs.items():
            result = fresh.get(key) or self.seen[key]
            if key not in fresh and result.get("score", -math.inf) <= current.value:
                continue
            study.add_trial(create_trial(
                params=params, distributions=self.space, value=result.get("score", 0.0),
                user_attrs={k: result[k] for k in ("design", "results", "violation", "problem")},
                constraints={"limits": result["violation"]}))
            trial = self.finishedIn(study)[-1]
            self.note(trial)
            if isGood(trial) and trial.value > current.value:
                current = trial
        return current

    def polish(self):
        """Improves the best design of each search until no small change or powertrain swap helps."""
        def climb(study, current):
            while True:
                better = self.improve(study, current, self.singleChanges(current.params))
                if better is current:
                    better = self.improve(study, current, self.pairedChanges(current.params))
                if better is current:
                    return current
                current = better

        print("  Trying small changes to the best design of each search...")
        for study in self.studies:
            good = [t for t in self.finishedIn(study) if isGood(t)]
            if not good:
                continue
            found = max(good, key=lambda t: t.value)
            current, found = climb(study, found), found.value
            print(f"    {found:.4g} improved to {current.value:.4g}" if current.value > found
                  else f"    {found:.4g} could not be improved")
        print("  Trying every battery voltage, prop and motor on the best airframe...")
        study = self.studies[0]
        self.improve(study, self.best, self.everyPowertrain(self.best.params))
        ranked = sorted(filter(isGood, self.finished()), key=lambda t: t.value, reverse=True)
        for battery in self.check.matches:
            start = next((t for t in ranked if (t.user_attrs["design"]["batteryCells"],
                                                t.user_attrs["design"]["motorCount"]) == battery), None)
            if start:
                end = climb(study, start)
                count = f", {battery[1]} motors" if battery[1] > 1 else ""
                print(f"    best from {battery[0]}S{count}: {end.value:.4g} with {end.user_attrs['design']['batteryCells']}S")
        print(f"  Best score {self.best.value:.4g}")


def runStudy(settings: dict):
    s = dict(settings)
    checkSettings(s)
    prepareAirfoils(s)
    folder = os.path.join(s["projectFolder"], "results", s["studyName"])
    os.makedirs(folder, exist_ok=True)
    workers = s["workerCount"] or max(1, (os.cpu_count() or 2) - 1)
    check = DesignEvaluator(s)

    print("Matching motors and props...")
    with ProcessPoolExecutor(workers, initializer=startWorker, initargs=(s,)) as pool:
        jobs = [(int(cells), int(count), i) for cells in check.options("batteryCells")
                for count in check.options("motorCount") for i in range(len(check.props))]
        matches = {}
        for (cells, count, propIndex), motors in pool.map(matchProp, jobs):
            matches.setdefault((cells, count), {})[propIndex] = motors
    pairs = sum(len(m) for props in matches.values() for m in props.values())
    if not pairs:
        sys.exit("No motor stays within its limits on any prop in propFolder. Try other motors, props or batteryCells.")
    s["matches"] = check.matches = matches
    print(f"  {pairs:,} usable combinations of battery, prop and motor")

    space = searchSpace(s, check, matches)
    sizes = [len(check.options(n)) for n in rangeNames if n not in wholeNumbers]
    print(f"  {math.prod(sizes) * len(check.shapes) * len(check.fuselages) * pairs:,.0f} possible designs")
    interrupted = False
    with ProcessPoolExecutor(workers, initializer=startWorker, initargs=(s,)) as pool:
        run = StudyRun(s, pool, space, check, os.path.join(folder, "study.pkl"), fingerprint(s))
        print(f"Study '{s['studyName']}': {run.good} working designs saved so far, target {s['trialCount']}, "
              f"{workers} cores. Press Ctrl+C to stop early.")
        try:
            if run.good < s["trialCount"]:
                run.search(workers)
            if run.best:
                run.polish()
        except KeyboardInterrupt:
            interrupted = True
            print("\n  Stopping. Writing the results so far...")
            pool.shutdown(wait=False, cancel_futures=True)
        run.save()
    writeStudyReport(s, check, run, folder, interrupted)
