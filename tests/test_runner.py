import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runner


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        runner.setup(self.root)

    def script(self, name, code):
        (self.root / "scripts" / name).write_text(code)

    def log(self, job):
        return (self.root / "logs" / job["log"]).read_text()

    def test_runs_in_order_and_logs(self):
        self.script("hello.py", "import sys; print('hi', sys.argv[1:])")
        first = runner.submit(self.root, "hello.py", ["--epochs", "2"])
        second = runner.submit(self.root, "hello.py")
        job = runner.run_next(self.root)
        self.assertEqual((job["id"], job["state"]), (first, "done"))
        self.assertIn("hi ['--epochs', '2']", self.log(job))
        self.assertEqual(runner.run_next(self.root)["id"], second)
        self.assertIsNone(runner.run_next(self.root))
        self.assertEqual(len((self.root / "logs/history.jsonl").read_text().splitlines()), 2)

    def test_failure_is_recorded_with_the_error_output(self):
        self.script("bad.py", "raise RuntimeError('out of memory')")
        runner.submit(self.root, "bad.py")
        job = runner.run_next(self.root)
        self.assertEqual((job["state"], job["exit_code"]), ("failed", 1))
        self.assertIn("out of memory", self.log(job))

    def test_timeout_stops_the_job(self):
        self.script("slow.py", "import time; time.sleep(60)")
        runner.submit(self.root, "slow.py", timeout_minutes=0.01)
        job = runner.run_next(self.root)
        self.assertEqual(job["error"], "timed out")
        self.assertLess(job["seconds"], 20)

    def test_rejects_scripts_outside_the_folder(self):
        (self.root / "outside.py").write_text("")
        for name in ("../outside.py", str(self.root / "outside.py"), "missing.py"):
            with self.assertRaises(ValueError):
                runner.submit(self.root, name)

    def test_hand_written_bad_jobs_fail_without_stopping_the_runner(self):
        bad = ["not json", "[]", '{"script": "../outside.py"}', '{"script": 5}']
        for n, text in enumerate(bad):
            (self.root / "jobs/queue" / f"{n}.json").write_text(text)
        for _ in bad:
            self.assertEqual(runner.run_next(self.root)["state"], "failed")

    def test_interrupted_job_is_marked_failed(self):
        (self.root / "jobs/running/1-old.json").write_text(json.dumps({"script": "x.py"}))
        runner.recover(self.root)
        saved = json.loads((self.root / "jobs/failed/1-old.json").read_text())
        self.assertEqual(saved["error"], "interrupted")


if __name__ == "__main__":
    unittest.main()
