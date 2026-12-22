"""Regression tests for run-directory bookkeeping (standard library only).

Run: python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scd_bench import runstate as rs  # noqa: E402

IDENTITY = {
    "settings": {"model": "m", "model_revision": "abc123", "max_new_tokens": 256, "modes": ["none", "scd"]},
    "code": {"sha256": "c0de", "files": {"scd_infer.py": "c0de"}},
    "dependencies": {"python": "3.10.12", "versions": {"torch": "2.14.1", "xgrammar": "0.2.9"}},
    "performance": {"device_type": "cuda", "gpu_name": "GPU-X", "compute_capability": "8.6",
                    "torch_threads": 8, "torch_interop_threads": 8, "cpu_model": "CPU-Y",
                    "allow_tf32_matmul": False, "attn_implementation": "sdpa"},
}
ENVIRONMENT = {"hostname": "host-a", "cuda_visible_devices": "0", "gpu_index": 0,
               "gpu_memory_free_gb": 20.5, "performance": IDENTITY["performance"]}


def record(i: int, mode: str = "none") -> dict:
    return {"id": f"task_{i:04d}_world_000", "mode": mode, "score": {"G": True, "C": True, "F": False, "CF": False},
            "stop_reason": "eos", "generated_tokens": 5, "generation_seconds": 1.0, "compile_seconds": None}


class RunStateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name) / "run"

    def tearDown(self):
        self._tmp.cleanup()

    def results(self) -> Path:
        return self.dir / rs.RESULTS

    def start(self, identity=IDENTITY, argv=("run",), environment=ENVIRONMENT):
        return rs.open_run(self.dir, copy.deepcopy(identity), copy.deepcopy(environment), list(argv))

    def write_records(self, *records, tail: bytes = b""):
        with self.results().open("ab") as fp:
            for r in records:
                fp.write((json.dumps(r) + "\n").encode())
            fp.write(tail)

    def sessions(self) -> list[dict]:
        return [json.loads(l) for l in (self.dir / rs.SESSIONS).read_text().splitlines()]

    # --- metadata preservation ---

    def test_resume_preserves_original_config(self):
        rows, session = self.start(argv=("run", "first"))
        self.assertEqual((rows, session["resumed"]), ([], False))
        original = (self.dir / rs.CONFIG).read_bytes()
        self.write_records(record(0))
        rows, session = self.start(argv=("run", "second"))
        self.assertEqual((len(rows), session["resumed"], session["records_before"]), (1, True, 1))
        self.assertEqual((self.dir / rs.CONFIG).read_bytes(), original)
        config = json.loads(original)
        self.assertEqual(config["argv"], ["run", "first"])
        self.assertEqual(config["identity"], IDENTITY)
        self.assertEqual([s["argv"] for s in self.sessions()], [["run", "first"], ["run", "second"]])

    # --- identity mismatches ---

    def assert_rejected(self, mutate, expected_path):
        self.start()
        self.write_records(record(0))
        config_before = (self.dir / rs.CONFIG).read_bytes()
        results_before = self.results().read_bytes()
        sessions_before = (self.dir / rs.SESSIONS).read_bytes()
        changed = copy.deepcopy(IDENTITY)
        mutate(changed)
        with self.assertRaises(rs.ResumeMismatch) as ctx:
            self.start(changed)
        self.assertIn(expected_path, ctx.exception.differences)
        # Nothing was modified by the rejected attempt.
        self.assertEqual((self.dir / rs.CONFIG).read_bytes(), config_before)
        self.assertEqual(self.results().read_bytes(), results_before)
        self.assertEqual((self.dir / rs.SESSIONS).read_bytes(), sessions_before)

    def test_reject_settings_change(self):
        self.assert_rejected(lambda i: i["settings"].update(max_new_tokens=128), "settings.max_new_tokens")

    def test_reject_model_revision_change(self):
        self.assert_rejected(lambda i: i["settings"].update(model_revision="def456"), "settings.model_revision")

    def test_reject_code_change(self):
        self.assert_rejected(lambda i: i["code"]["files"].update({"scd_infer.py": "beef"}),
                             "code.files.scd_infer.py")

    def test_reject_dependency_change(self):
        self.assert_rejected(lambda i: i["dependencies"]["versions"].update(torch="2.15.0"),
                             "dependencies.versions.torch")

    def test_reject_added_setting(self):
        self.assert_rejected(lambda i: i["settings"].update(dtype="bfloat16"), "settings.dtype")

    def test_reject_thread_count_change(self):
        self.assert_rejected(lambda i: i["performance"].update(torch_threads=4), "performance.torch_threads")

    def test_reject_gpu_model_change(self):
        self.assert_rejected(lambda i: i["performance"].update(gpu_name="GPU-Z"), "performance.gpu_name")

    def test_reject_cpu_model_and_precision_change(self):
        def mutate(i):
            i["performance"].update(cpu_model="CPU-W", allow_tf32_matmul=True)
        self.start()
        with self.assertRaises(rs.ResumeMismatch) as ctx:
            changed = copy.deepcopy(IDENTITY)
            mutate(changed)
            self.start(changed)
        self.assertEqual(sorted(ctx.exception.differences),
                         ["performance.allow_tf32_matmul", "performance.cpu_model"])

    def test_missing_performance_section_is_an_error(self):
        incomplete = {k: v for k, v in IDENTITY.items() if k != "performance"}
        with self.assertRaises(ValueError):
            self.start(incomplete)
        self.assertFalse(self.dir.exists() and (self.dir / rs.CONFIG).exists())

    # --- session environment ---

    def test_every_session_records_environment(self):
        self.start(environment=ENVIRONMENT)
        other_host = dict(ENVIRONMENT, hostname="host-b", cuda_visible_devices="3", gpu_index=0,
                          gpu_memory_free_gb=11.0)
        self.write_records(record(0))
        rows, session = self.start(environment=other_host)   # host details differ: allowed
        self.assertEqual(len(rows), 1)
        envs = [s["environment"] for s in self.sessions()]
        self.assertEqual(envs, [ENVIRONMENT, other_host])
        config = json.loads((self.dir / rs.CONFIG).read_text())
        self.assertEqual(config["environment"], ENVIRONMENT)  # original kept

    def test_rejected_resume_records_no_session(self):
        self.start()
        changed = copy.deepcopy(IDENTITY)
        changed["performance"]["torch_interop_threads"] = 1
        with self.assertRaises(rs.ResumeMismatch):
            self.start(changed)
        self.assertEqual(len(self.sessions()), 1)

    # --- incomplete trailing record ---

    def test_recover_incomplete_trailing_record(self):
        self.start()
        fragment = b'{"id": "task_0002_world_000", "mode": "no'
        self.write_records(record(0), record(1), tail=fragment)
        rows, session = self.start()
        self.assertEqual([r["id"] for r in rows], ["task_0000_world_000", "task_0001_world_000"])
        info = session["recovered_incomplete_record"]
        self.assertEqual((info["incomplete_bytes"], info["kept_records"]), (len(fragment), 2))
        self.assertEqual((self.dir / info["saved_to"]).read_bytes(), fragment)
        self.assertTrue(self.results().read_bytes().endswith(b"\n"))
        # Appending after recovery yields a valid file (no line glued to the fragment).
        with self.results().open("a", encoding="utf-8") as fp:
            rs.append_result(fp, record(2))
        rows, _ = rs.load_results(self.results(), repair=False)
        self.assertEqual(len(rows), 3)

    def test_unterminated_but_parseable_last_line_is_discarded(self):
        self.start()
        self.write_records(record(0), tail=json.dumps(record(1)).encode())
        rows, session = self.start()
        self.assertEqual(len(rows), 1)  # regenerated later rather than trusted
        self.assertIsNotNone(session["recovered_incomplete_record"])

    def test_read_only_load_does_not_modify(self):
        self.start()
        self.write_records(record(0), tail=b'{"partial')
        before = self.results().read_bytes()
        rows, info = rs.load_results(self.results(), repair=False)
        self.assertEqual((len(rows), info["saved_to"]), (1, None))
        self.assertEqual(self.results().read_bytes(), before)

    # --- unrecoverable states ---

    def test_corrupt_complete_line_is_rejected_untouched(self):
        self.start()
        self.write_records(record(0))
        with self.results().open("ab") as fp:
            fp.write(b"{not json}\n")
        self.write_records(record(1), tail=b'{"partial')
        before = self.results().read_bytes()
        with self.assertRaises(rs.RunStateError):
            self.start()
        self.assertEqual(self.results().read_bytes(), before)

    def test_duplicate_record_is_rejected(self):
        self.start()
        self.write_records(record(0), record(0))
        with self.assertRaises(rs.RunStateError):
            self.start()

    def test_results_without_config_is_rejected(self):
        self.dir.mkdir(parents=True)
        self.write_records(record(0))
        with self.assertRaises(rs.RunStateError):
            self.start()
        self.assertFalse((self.dir / rs.CONFIG).exists())

    # --- helpers ---

    def test_code_fingerprint_detects_edits(self):
        root = Path(self._tmp.name)
        src = root / "a.py"
        src.write_text("x = 1\n")
        before = rs.code_fingerprint([src], root)
        src.write_text("x = 2\n")
        after = rs.code_fingerprint([src], root)
        self.assertEqual(rs.diff_paths(before, after), ["files.a.py", "sha256"])

    def test_summary_counts_and_denominators(self):
        rows = [record(0, "scd"), dict(record(1, "scd"), stop_reason="max_new_tokens",
                                       score={"G": False, "C": None, "F": None, "CF": False}),
                dict(record(2, "scd"), score={"G": True, "C": True, "F": True, "CF": True})]
        (s,) = rs.summarize(rows)
        self.assertEqual((s["n"], s["G_count"], s["C_given_G_count"], s["F_given_G_count"], s["CF_count"]),
                         (3, 2, 2, 1, 1))
        self.assertEqual((s["F_given_G"], s["truncated_count"], s["truncation_rate"]), (0.5, 1, 0.3333))


if __name__ == "__main__":
    unittest.main()
