"""GPU job runner: an agent queues training scripts, this process runs and logs them.

Python standard library only. Jobs are JSON files that move between folders:
queue -> running -> done or failed.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATES = ("queue", "running", "done", "failed")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def setup(root):
    for name in (*(f"jobs/{s}" for s in STATES), "logs", "scripts"):
        (root / name).mkdir(parents=True, exist_ok=True)


def validate(root, job):
    """Raise ValueError unless the job is a .py file inside scripts/ with plain arguments."""
    if not isinstance(job, dict) or not isinstance(job.get("script"), str):
        raise ValueError("a job needs a script")
    folder = (root / "scripts").resolve()
    script = (folder / job["script"]).resolve()
    if folder not in script.parents or script.suffix != ".py" or not script.is_file():
        raise ValueError(f"script must be an existing .py file inside scripts/: {job['script']}")
    args = job.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise ValueError("args must be a list of strings")
    minutes = job.get("timeout_minutes", 60)
    if isinstance(minutes, bool) or not isinstance(minutes, (int, float)) or not 0 < minutes <= 1440:
        raise ValueError("timeout_minutes must be between 0 and 1440")
    return script, args, minutes * 60


def submit(root, script, args=(), timeout_minutes=60):
    setup(root)
    job = {"script": script, "args": list(args), "timeout_minutes": timeout_minutes, "submitted": now()}
    validate(root, job)
    stem = re.sub(r"[^A-Za-z0-9]+", "-", Path(script).stem)
    job_id = f"{time.time_ns()}-{stem}"
    temp = root / "jobs/queue" / f"{job_id}.tmp"
    temp.write_text(json.dumps(job, indent=2), encoding="utf-8")
    temp.rename(temp.with_suffix(".json"))  # the runner never sees a half-written job
    return job_id


def gpu_info():
    query = ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"]
    try:
        return subprocess.run(query, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "nvidia-smi not available"


def stop(process):
    """Stop a job and anything it started, such as data loader workers."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()


def finish(root, path, job, state, **result):
    job = {**(job if isinstance(job, dict) else {}), "id": path.stem, "state": state, "finished": now(), **result}
    path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    path.replace(root / "jobs" / state / path.name)
    with open(root / "logs/history.jsonl", "a", encoding="utf-8") as history:
        history.write(json.dumps(job) + "\n")
    return job


def run_next(root):
    """Run the oldest queued job. Return its record, or None if the queue is empty."""
    for queued in sorted((root / "jobs/queue").glob("*.json")):
        path = root / "jobs/running" / queued.name
        try:
            queued.rename(path)  # claims the job
        except (FileNotFoundError, FileExistsError):
            continue
        job = None
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
            script, args, seconds = validate(root, job)
        except ValueError as error:
            return finish(root, path, job, "failed", error=str(error))
        started = time.monotonic()
        log_path = root / "logs" / f"{path.stem}.log"
        with open(log_path, "w", encoding="utf-8") as log:
            log.write(f"started: {now()}\nscript: {job['script']} {args}\ngpu: {gpu_info()}\n\n")
            log.flush()
            process = subprocess.Popen(
                [sys.executable, "-u", str(script), *args], cwd=root / "scripts",
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=os.name != "nt")
            error = None
            try:
                process.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                stop(process)
                error = "timed out"
            except KeyboardInterrupt:
                stop(process)
                finish(root, path, job, "failed", error="runner stopped", log=log_path.name)
                raise
        code = process.returncode
        if code and not error:
            error = f"exit code {code}"
        return finish(root, path, job, "failed" if error else "done", error=error, exit_code=code,
                      seconds=round(time.monotonic() - started, 1), log=log_path.name)
    return None


def recover(root):
    """Mark jobs left behind by a crash or power cut as failed. They are not retried."""
    for path in (root / "jobs/running").glob("*.json"):
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            job = None
        finish(root, path, job, "failed", error="interrupted")


def start(root, once=False, poll=2):
    setup(root)
    recover(root)
    print(f"Runner ready. {gpu_info()}\nWatching jobs/queue. Press Ctrl+C to stop.", flush=True)
    while True:
        job = run_next(root)
        if job:
            print(f"{job['state']}: {job['id']} {job.get('error') or ''}", flush=True)
        elif once:
            return
        else:
            time.sleep(poll)


def status(root):
    setup(root)
    lines = []
    for state in STATES:
        names = sorted(p.stem for p in (root / "jobs" / state).glob("*.json"))
        lines.append(f"{state}: {len(names)}")
        lines += [f"  {n}" for n in names[-5:]]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Queue, run and log training jobs on this machine.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("start", help="run queued jobs, one at a time")
    run.add_argument("--once", action="store_true", help="stop when the queue is empty")
    add = commands.add_parser("submit", help="queue a script from scripts/")
    add.add_argument("--timeout", type=float, default=60, metavar="MINUTES")
    add.add_argument("script")
    add.add_argument("args", nargs=argparse.REMAINDER, help="passed to the script")
    commands.add_parser("status", help="show the queue")
    options = parser.parse_args()
    try:
        if options.command == "start":
            start(ROOT, options.once)
        elif options.command == "submit":
            print("Queued", submit(ROOT, options.script, options.args, options.timeout))
        else:
            print(status(ROOT))
    except ValueError as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
