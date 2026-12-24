"""Entry point: preflight, then the stages; --full, --fresh, --download and --reapply-ai (README.md)."""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime

import pandas as pd

from checks import preflight
from config import COMPARE_DIR, MARKETS, RAW_DIR, RESULTS_DIR, ROOT, SCALES, processed_dir, results_dir
from src import download
from src.data import file_sha256
from stages import bubbles, compute, out_of_sample, risk_score, states, subsystem, trajectories

# set for the steps of a --full run, so their times name it and only --full writes the manifest
FULL_RUN_START = "RUN_PY_FULL_START"
STAGES = {
    "compute": compute,
    "states": states,
    "trajectories": trajectories,
    "risk_score": risk_score,
    "out_of_sample": out_of_sample,
    "bubbles": bubbles,
    "subsystem": subsystem,
}


def save_times(times, run_start):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "run_times.csv")
    df = pd.DataFrame(times)
    df["run start"] = run_start
    if os.path.exists(path):
        old = pd.read_csv(path)
        keys = set(zip(df["stage"], df["market"], df["scale"]))
        old = old[[k not in keys for k in zip(old["stage"], old["market"], old["scale"])]]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def last_complete_run():
    path = os.path.join(RESULTS_DIR, "run_manifest.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        manifest = json.load(f)
    if manifest.get("status") == "complete":
        return {key: manifest.get(key) for key in ["git commit", "start", "end"]}
    return manifest.get("last complete run")


def write_manifest(args, started, steps, status):
    versions = {name: preflight.installed_version(name) for name, _ in preflight.pins()}
    manifest = {}
    manifest["status"] = status
    manifest["last complete run"] = None if status == "complete" else last_complete_run()
    manifest["git commit"] = started["commit"]
    manifest["working tree clean at start"] = started["clean"]
    manifest["start"] = started["time"]
    manifest["end"] = datetime.now().isoformat(timespec="seconds")
    manifest["python"] = platform.python_version()
    manifest["packages"] = versions
    # params.json records only each cell's own inputs
    manifest["inputs sha256"] = {
        name: file_sha256(os.path.join(RAW_DIR, name)) for name in sorted(os.listdir(RAW_DIR)) if name.endswith(".csv")
    }
    manifest["arguments"] = vars(args)
    manifest["steps"] = steps
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)


def run_stages(stages, markets, scales, steps, run_start):
    times = []
    for stage in stages:
        start = time.time()
        for scale in scales:
            for market in markets:
                print(f"=== {stage} {market} {scale}", flush=True)
                cell_start = time.time()
                STAGES[stage].run(market, scale)
                seconds = round(time.time() - cell_start, 1)
                print(f"=== {stage} {market} {scale}: {seconds} s", flush=True)
                times.append({"stage": stage, "market": market, "scale": scale, "seconds": seconds})
                save_times(times, run_start)
        steps.append({"step": stage, "seconds": round(time.time() - start, 1), "status": "ok"})


def fresh_paths(markets, scales):
    paths = []
    for market in markets:
        for scale in scales:
            paths.append(processed_dir(market, scale))
            paths.append(results_dir(market, scale))
    if set(markets) == set(MARKETS) and set(scales) == set(SCALES):
        paths.append(COMPARE_DIR)
    return paths


def delete_fresh(markets, scales):
    paths = fresh_paths(markets, scales)
    # ignored files there are someone's local work, so they stop the deletion as uncommitted changes do
    dirty = git(
        "status", "--porcelain", "--ignored", "--", *[os.path.relpath(p, ROOT).replace(os.sep, "/") for p in paths]
    )
    if dirty is None:
        print(
            "--fresh stopped: without git it cannot tell whether those paths hold uncommitted work; "
            "delete them by hand and run --full",
            flush=True,
        )
        return False
    if dirty:
        print("--fresh stopped: uncommitted changes or ignored files in the paths it would delete:", flush=True)
        print(dirty, flush=True)
        return False
    for path in paths:
        if os.path.isdir(path):
            shutil.rmtree(path)
            print("deleted", path, flush=True)
    return True


def run_step(name, command, cwd, log, run_start):
    print(f"===== step {name}: {' '.join(command)}", flush=True)
    log.write(f"===== step {name}: {' '.join(command)}\n")
    start = time.time()
    process = subprocess.Popen(
        command,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=dict(os.environ, **{FULL_RUN_START: run_start}),
    )
    for line in process.stdout:
        # the Windows console is cp1252
        text = line.encode("ascii", "replace").decode("ascii")
        sys.stdout.write(text)
        sys.stdout.flush()
        log.write(text)
        log.flush()
    code = process.wait()
    seconds = round(time.time() - start, 1)
    message = f"===== step {name}: exit {code}, {seconds} s"
    print(message, flush=True)
    log.write(message + "\n")
    log.flush()
    return code, seconds


def run_full(args, started):
    os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
    log_path = os.path.join(ROOT, "outputs", f"full_run_{datetime.now().strftime('%Y%m%d_%H%M')}.log")
    print("log:", log_path, flush=True)
    # an interrupted run leaves "running"
    write_manifest(args, started, [], "running")
    python = [sys.executable, "-u"]
    steps = [
        ("compute", python + ["run.py", "--stage", "compute"], ROOT),
        ("states", python + ["run.py", "--stage", "states"], ROOT),
        ("trajectories", python + ["run.py", "--stage", "trajectories"], ROOT),
        ("risk_score", python + ["run.py", "--stage", "risk_score"], ROOT),
        ("out_of_sample", python + ["run.py", "--stage", "out_of_sample"], ROOT),
        ("bubbles", python + ["run.py", "--stage", "bubbles"], ROOT),
        ("subsystem", python + ["run.py", "--stage", "subsystem"], ROOT),
        ("report", python + ["report.py"], ROOT),
        ("figures", python + ["figures.py"], ROOT),
        ("regression", python + ["checks/regression.py"], ROOT),
    ]
    done = []
    code = 0
    with open(log_path, "w", encoding="utf-8") as log:
        for name, command, cwd in steps:
            code, seconds = run_step(name, command, cwd, log, started["time"])
            done.append({"step": name, "seconds": seconds, "status": "ok" if code == 0 else f"failed (exit {code})"})
            if name not in STAGES:
                save_times([{"stage": name, "market": "all", "scale": "all", "seconds": seconds}], started["time"])
            if code != 0:
                message = f"FULL RUN FAILED at step {name} (exit {code}); log: {log_path}"
                print(message, flush=True)
                log.write(message + "\n")
                break
        else:
            message = f"full run finished; log: {log_path}"
            print(message, flush=True)
            log.write(message + "\n")
    write_manifest(args, started, done, f"failed at step {done[-1]['step']}" if code != 0 else "complete")
    # report.py ran while the run was "running", so its run times section is rewritten from the final manifest
    import report

    report.update_run_times()
    return 1 if code != 0 else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", choices=list(MARKETS))
    parser.add_argument("--scale", choices=list(SCALES))
    parser.add_argument("--stage", choices=list(STAGES))
    parser.add_argument("--download", action="store_true", help="download the missing files of data/raw/")
    parser.add_argument(
        "--reapply-ai",
        action="store_true",
        help="apply the AI rule again to the frame and labels of AI_universe.csv (rewrites the basket)",
    )
    parser.add_argument("--full", action="store_true", help="every stage, report, figures and the regression check")
    parser.add_argument(
        "--fresh", action="store_true", help="with --full: delete the selected caches and results first"
    )
    args = parser.parse_args()
    if args.download:
        download.main()
        return 0
    if args.reapply_ai:
        download.ai_reapply()
        return 0
    if args.full and args.stage:
        parser.error("--full runs every stage; drop --stage")
    if args.fresh and not args.full:
        parser.error("--fresh needs --full")
    if args.full and (args.market or args.scale):
        parser.error(
            "--full runs every market and scale (report, figures, the regression check, section 7 and the "
            "tech comparison read across them); drop --market and --scale, or use them without --full"
        )
    status = git("status", "--porcelain")
    started = {
        "commit": git("rev-parse", "HEAD"),
        "clean": None if status is None else status == "",
        "time": datetime.now().isoformat(timespec="seconds"),
    }
    preflight.main()

    markets = [args.market] if args.market else list(MARKETS)
    scales = [args.scale] if args.scale else list(SCALES)
    if args.full:
        if args.fresh and not delete_fresh(markets, scales):
            return 1
        return run_full(args, started)

    stages = [args.stage] if args.stage else list(STAGES)
    steps = []
    if os.environ.get(FULL_RUN_START):
        run_stages(stages, markets, scales, steps, os.environ[FULL_RUN_START])
        return 0
    status = f"partial: {', '.join(stages)} for {', '.join(markets)} at {', '.join(scales)}"
    try:
        run_stages(stages, markets, scales, steps, started["time"])
    except BaseException:
        write_manifest(args, started, steps, f"{status} (failed)")
        raise
    write_manifest(args, started, steps, status)
    return 0


if __name__ == "__main__":
    sys.exit(main())
