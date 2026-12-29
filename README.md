# Agent-Operated GPU Job Runner

[![Tests](https://github.com/DevBhodia7/gpu-job-runner/actions/workflows/tests.yml/badge.svg)](https://github.com/DevBhodia7/gpu-job-runner/actions/workflows/tests.yml)

A small Python job queue that lets an AI agent start and log model-training runs on my own GPU without me at the keyboard.

I start the runner once. The agent then queues training scripts, the runner works through them one at a time, and the agent reads the logs to decide what to do next.

```mermaid
flowchart LR
  Agent -- submit --> Q[jobs/queue] --> R[Runner] --> GPU
  R --> L[logs]
  L -- read --> Agent
```

## Start it

You need Python 3.12 or later. The runner uses only the standard library. The smoke test and your training scripts need [PyTorch](https://pytorch.org/get-started/locally/) with CUDA.

    git clone https://github.com/DevBhodia7/gpu-job-runner
    cd gpu-job-runner
    python runner.py start

On Windows you can double-click `start_runner.bat` instead. In a second terminal, or from the agent:

    python runner.py submit smoke_test.py
    python runner.py submit --timeout 120 train.py --epochs 20
    python runner.py status

`train.py` stands for your own script. Put it in `scripts/` first. For an agent such as Claude Code, open it in this folder and it reads its rules from `CLAUDE.md`.

## What it does

- **One job at a time**, oldest first, so runs do not compete for GPU memory.
- **A log for every run**, with the GPU state at the start, all output and any error. `logs/history.jsonl` keeps one line per job.
- **Time limits.** A job that runs too long is stopped, along with any processes it started.
- **One folder.** Only `.py` files inside `scripts/` are accepted, and they are started without a shell.
- **Crash recovery.** A job cut off by a crash is marked as failed, not silently repeated.
- **Smoke test first.** `smoke_test.py` trains a tiny model and fails clearly if PyTorch cannot see the GPU.

Run the tests with `python -m unittest discover tests`. They do not need a GPU.

## Limits

This is not a sandbox. A queued script runs with your user account's permissions, so review what the agent writes, and use a separate account or a container if you need real isolation.

## Background

I set up the original runner on my laptop (NVIDIA RTX 5070 Ti) and used it to train the models for [SparseVision](https://github.com/DevBhodia7/offroad-frame-loss), my study of terrain perception under camera frame loss. This repository is a clean, shareable version of that idea, written with help from Claude.

By [Dev Bhodia](https://devbhodia.com)
