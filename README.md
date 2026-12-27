# Agent-Operated GPU Job Runner

A Python job queue that lets an AI agent start and log model-training runs on my laptop GPU without me at the keyboard.

## How it works

- **Job queue:** the agent queues training jobs, and the runner starts and logs them on an NVIDIA RTX 5070 Ti Laptop GPU.
- **One dedicated folder:** the agent works inside a single folder rather than across the whole machine.
- **Checked first:** the setup passed a GPU smoke test before any real training.

## Where I used it

I used it to train the models for [SparseVision](https://github.com/DevBhodia7/offroad-frame-loss), my study of terrain perception under camera frame loss. I am now benchmarking those models on an NVIDIA Jetson Orin Nano for on-device use.

## Status

In use as a personal project. The code is not published here yet; this page describes the project.

By [Dev Bhodia](https://devbhodia.com)
