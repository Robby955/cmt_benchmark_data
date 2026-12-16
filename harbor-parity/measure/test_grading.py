"""Unit tests and optional isolated Docker integration, always on fresh temp fixtures."""

import json
import os
import subprocess
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import grading


class GradeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name).resolve() / "sanity"
        self.source = self.base.parent / "probe"
        self.source.mkdir()
        self.rows = grading.prepare(self.source)
        self.answer = self.rows[1]["solution"].encode()

    def fixture(self, side, answer=None, index=1):
        path = self.base / side / f"cmt-{index:03d}.json"
        path.parent.mkdir(exist_ok=True, parents=True)
        if answer is None:
            answer = self.answer
        path.with_suffix(".txt").write_bytes(answer)
        path.write_text(
            json.dumps(
                {
                    "index": index,
                    "side": side,
                    "phase": "sanity",
                    "answer_sha256": sha256(answer).hexdigest(),
                }
            )
        )
        return path

    def run_grader(self, expected=1, watch=False):
        grading.run(self.base, self.source, self.rows, expected, 2, watch, 0.02)

    def test_fails_closed(self):
        path = self.fixture("native")
        for failure in [
            subprocess.CalledProcessError(124, "docker"),
            subprocess.TimeoutExpired("docker", 60),
        ]:
            with (
                patch("grading.subprocess.run", side_effect=failure),
                self.assertRaises(type(failure)),
            ):
                self.run_grader()
            self.assertFalse(path.with_suffix(".grade.json").exists())
        with (
            patch(
                "grading.subprocess.run",
                return_value=subprocess.CompletedProcess(
                    [], 0, b"correct\nincorrect\n"
                ),
            ),
            self.assertRaises(ValueError),
        ):
            self.run_grader()
        self.assertFalse(path.with_suffix(".grade.json").exists())
        path.with_suffix(".txt").unlink()
        with self.assertRaises(ValueError):
            self.run_grader()
        self.assertFalse(path.with_suffix(".grade.json").exists())

    def test_stale_input(self):
        path = self.fixture("native", b"")
        self.run_grader()
        out = path.with_suffix(".grade.json")
        self.assertEqual(json.loads(out.read_bytes())["status"], "invalid")
        path.with_suffix(".txt").write_bytes(self.answer)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.run_grader()
        self.fixture("native")
        with self.assertRaisesRegex(ValueError, "Stale grade"):
            self.run_grader()

    def test_cross_wait_and_mismatch(self):
        path = self.fixture("harbor")
        self.fixture("native")
        with patch.object(grading, "grade", return_value="correct") as fn:
            with self.assertRaises(TimeoutError):
                self.run_grader(watch=True)
            self.assertTrue(path.with_suffix(".cross.json").is_file())
            self.assertFalse(path.with_suffix(".grade.json").exists())
            for status, reward in [("incorrect", 0), ("correct", 1)]:
                path.with_suffix(".grade.json").write_text(
                    json.dumps({"index": 1, "status": status, "reward": reward})
                )
                if not reward:
                    with self.assertRaisesRegex(ValueError, "Harbor / native mismatch"):
                        self.run_grader()
                else:
                    self.run_grader(watch=True)
            self.assertEqual(fn.call_count, 2)

    @unittest.skipUnless(
        os.getenv("TEST_CMT_DOCKER"),
        "Set TEST_CMT_DOCKER=1 to run offline original scorer",
    )
    def test_real_docker(self):
        controls = {
            1: (self.answer, "correct"),
            4: (rb"$\boxed{987654321}$", "incorrect"),
            16: (b"9", "ungraded"),
        }
        for index, (answer, status) in controls.items():
            self.fixture("native", answer, index)
            path = self.fixture("harbor", answer, index)
            path.with_suffix(".grade.json").write_text(
                json.dumps(
                    {
                        "index": index,
                        "status": status,
                        "reward": int(status == "correct"),
                    }
                )
            )
        self.run_grader(expected=3, watch=True)
        for index, (_, status) in controls.items():
            self.assertEqual(
                json.loads(
                    (self.base / "native" / f"cmt-{index:03d}.grade.json").read_bytes()
                )["status"],
                status,
            )


if __name__ == "__main__":
    unittest.main()
