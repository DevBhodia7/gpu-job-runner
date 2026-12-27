# Instructions for the agent

You can train models on this machine by queueing jobs. The user starts the runner; you do not.

1. Work only inside this folder. Put training scripts in `scripts/`.
2. Before the first real job, queue the smoke test and read its log:
   `python runner.py submit smoke_test.py`
3. Queue a job with a sensible time limit in minutes:
   `python runner.py submit --timeout 120 train.py --epochs 20`
4. Check `python runner.py status`, then read `logs/<job id>.log`.
5. If a job fails, read the log and explain the cause before you change anything. Do not queue the same job again unchanged.
6. Report only numbers that appear in a log.
7. Do not edit `runner.py`, and do not install packages or download files without asking.
