"""Flat-terrain WTW fine-tuning with periodic deterministic validation."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--chunk", type=int, default=200)
    parser.add_argument("--resume-from", type=Path, help="Previous experiment with an accepted latest.pt and status.json.")
    parser.add_argument("--actor-learning-rate", type=float, default=None)
    args = parser.parse_args()
    if min(args.num_envs, args.iterations, args.chunk) < 1:
        parser.error("Counts must be positive")
    if args.actor_learning_rate is not None and args.actor_learning_rate <= 0:
        parser.error("Actor learning rate must be positive")
    previous_status = None
    previous = None
    if args.resume_from:
        previous = args.resume_from.resolve()
        if not (previous / "status.json").is_file() or not (previous / "latest.pt").is_file():
            parser.error("Resume requires status.json and an accepted latest.pt")
        previous_status = json.loads((previous / "status.json").read_text())
        if not 0 < previous_status.get("completed_iterations", 0) < args.iterations:
            parser.error("Target iterations must exceed the previous accepted progress")
        previous_pid = previous_status.get("supervisor_pid")
        if previous_pid and Path(f"/proc/{previous_pid}/cmdline").exists():
            command = Path(f"/proc/{previous_pid}/cmdline").read_bytes()
            if b"isaaclab_port/train_stage1.py" in command:
                parser.error("Previous supervisor is still running")
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "status.json").exists():
        parser.error("Use a new output directory to preserve previous training results")
    shutil.copytree(root / "isaaclab_port", output / "source", ignore=shutil.ignore_patterns("__pycache__"))
    status = {"phase": "starting", "completed_iterations": 0, "target_iterations": args.iterations,
              "supervisor_pid": os.getpid(), "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "terrain": "flat", "initialization": "released WTW adaptation and body weights",
              "validation_interval": args.chunk, "num_envs": args.num_envs}
    if previous:
        status.update(resumed_from=str(previous), actor_learning_rate=args.actor_learning_rate)

    def update(**values):
        status.update(values)
        status["updated_at"] = datetime.datetime.now().astimezone().isoformat()
        temporary = output / "status.tmp"
        temporary.write_text(json.dumps(status, indent=2) + "\n")
        temporary.replace(output / "status.json")
        print(json.dumps(status), flush=True)

    def execute(command, log):
        with log.open("w") as handle:
            child = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL, stdout=handle,
                                     stderr=subprocess.STDOUT)
            update(child_pid=child.pid, active_log=str(log), command=command)
            return child.wait()

    common = [sys.executable, "-u", "isaaclab_port/run.py", "--device", "cuda:0", "--viz", "none",
              "--collision-only", "--terrain", "flat", "--training-stage", "flat-stage1"]
    checkpoint = None
    best_score = float("inf")
    completed = 0
    if previous:
        completed = previous_status["completed_iterations"]
        best_score = previous_status.get("best_velocity_rmse", float("inf"))
        for name in ("latest.pt", "best.pt", "initial.pt"):
            if (previous / name).exists():
                shutil.copy2(previous / name, output / name)
        checkpoint = output / "latest.pt"
        status.update(completed_iterations=completed, latest_checkpoint=str(checkpoint), best_velocity_rmse=best_score)
    update()
    while completed < args.iterations:
        count = min(args.chunk, args.iterations - completed)
        segment = output / f"block_{completed:04d}_{completed+count:04d}"
        segment.mkdir()
        train_output = segment / "train"
        command = common + ["--mode", "train", "--lowlevel-init", "pretrained", "--train-gaits", "six",
                            "--num-envs", str(args.num_envs), "--iterations", str(count),
                            "--output", str(train_output)]
        if checkpoint is not None:
            command += ["--checkpoint", str(checkpoint)]
        if args.actor_learning_rate is not None:
            command += ["--actor-learning-rate", str(args.actor_learning_rate)]
        update(phase="training")
        if execute(command, segment / "train.log"):
            update(phase="failed", reason="Training process exited with an error")
            raise SystemExit(1)
        if not (output / "initial.pt").exists():
            shutil.copy2(train_output / "initial.pt", output / "initial.pt")
        candidate = train_output / "latest.pt"
        evaluation = segment / "evaluation"
        update(phase="validating", candidate_checkpoint=str(candidate))
        command = common + ["--mode", "play", "--gait-suite", "--checkpoint", str(candidate),
                            "--num-envs", "4", "--steps", "300", "--vx", "1.0", "--output", str(evaluation)]
        if execute(command, segment / "evaluation.log"):
            update(phase="failed", reason="Validation process exited with an error")
            raise SystemExit(1)
        rows = json.loads((evaluation / "summary.json").read_text())
        failures = [r["gait"] for r in rows if r["total_falls"] != 0 or r["upright_within_45deg"] < .98
                    or r["steady_vx_rmse"] is None or r["steady_vx_rmse"] > .35]
        if len(rows) != 6 or failures:
            update(phase="rejected", reason="Fixed-gait locomotion validation failed", failed_gaits=failures,
                   evaluation=str(evaluation / "summary.json"))
            return
        score = sum(r["steady_vx_rmse"] for r in rows) / len(rows)
        completed += count
        checkpoint = candidate
        shutil.copy2(candidate, output / "latest.pt")
        if score < best_score:
            best_score = score
            shutil.copy2(candidate, output / "best.pt")
        update(phase="accepted", completed_iterations=completed, mean_velocity_rmse=score,
               best_velocity_rmse=best_score, latest_checkpoint=str(output / "latest.pt"),
               evaluation=str(evaluation / "summary.json"))
    update(phase="complete", child_pid=None)


if __name__ == "__main__":
    main()
