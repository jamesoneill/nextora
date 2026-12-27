#!/usr/bin/env python3
"""Offline checks for the native mixed-workload streaming benchmark."""
import copy
import io
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import Mock, patch

bench = runpy.run_path(str(Path(__file__).with_name("benchmark-mixed.py")))


class Events(io.BytesIO):
    status = 200

    def getheader(self, *args):
        return "text/event-stream"


def frames():
    def frame(delta, finish=None):
        return {"model": "fixture", "id": "id", "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    usage = frame({})
    usage.update(choices=[], usage={"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10,
                                    "prompt_tokens_details": {"cached_tokens": 0}},
                 timings={"prefill_seconds": .1, "decode_seconds": .05, "cached_prompt_tokens": 0,
                          "continuous_batching": {"enabled": True, "prefill_turns": 1,
                                                  "decode_steps": 2, "batched_steps": 1,
                                                  "largest_decode_batch": 2, "single_retries": 0},
                          "first_token_seconds": .11, "mean_inter_token_seconds": .02})
    return [frame({"role": "assistant", "content": ""}), frame({"content": "ab"}),
            frame({"content": "c"}), frame({}, "length"), usage]


def parse(packets, ending=b"data: [DONE]\n\n"):
    stream = b"".join(b"data: " + json.dumps(p).encode() + b"\n\n" for p in packets) + ending
    with patch("time.monotonic", side_effect=[i / 10 for i in range(1, 64)]):
        return bench["read_stream"](Events(stream), "fixture", 3, 0)


class Mixed(unittest.TestCase):
    def test_token_and_text_metrics_are_distinct(self):
        answer, row, _, end = parse(frames())
        self.assertEqual(answer, {"role": "assistant", "content": "abc"})
        self.assertEqual(row["first_text_seconds"], .3)
        self.assertEqual(row["first_token_seconds"], .11)
        self.assertEqual(row["mean_inter_token_seconds"], .02)
        self.assertAlmostEqual(row["p95_text_gap_seconds"], .2)
        self.assertEqual(row["text_events"], 2)
        self.assertEqual(row["completion_tokens"], 3)
        self.assertTrue(row["continuous_batching"])
        self.assertEqual(row["latency_seconds"], end)

    def test_scheduler_counters(self):
        row = parse(frames())[1]
        self.assertEqual((row["batched_steps"], row["largest_decode_batch"]), (1, 2))
        for key, invalid in (("prefill_turns", 0), ("decode_steps", 3), ("batched_steps", 0),
                             ("single_retries", 2), ("largest_decode_batch", 5),
                             ("prefill_turns", True), ("single_retries", -1), ("enabled", False)):
            packets = frames()
            packets[-1]["timings"]["continuous_batching"][key] = invalid
            with self.assertRaises(ValueError):
                parse(packets)
        packets = frames()
        counts = packets[-1]["timings"]["continuous_batching"]
        counts.update(dict.fromkeys(counts, 0), enabled=False)
        self.assertEqual(parse(packets)[1]["batched_steps"], 0)

    def test_no_invented_intervals(self):
        packets = frames()
        packets[1]["choices"][0]["delta"]["content"] = ""
        for key in ("first_token_seconds", "mean_inter_token_seconds", "continuous_batching"):
            del packets[-1]["timings"][key]
        row = parse(packets)[1]
        self.assertIsNone(row["first_token_seconds"])
        self.assertIsNone(row["mean_inter_token_seconds"])
        self.assertIsNone(row["p95_text_gap_seconds"])
        self.assertIsNone(row["continuous_batching"])
        self.assertIsNone(row["batched_steps"])

    def test_reject_unreliable_streams(self):
        for field, value in [("id", "other"), ("model", "changed"), ("object", "error")]:
            packets = frames()
            packets[2][field] = value
            with self.assertRaises(ValueError):
                parse(packets)
        for field, value in [("first_token_seconds", float("nan")), ("mean_inter_token_seconds", -1),
                             ("cached_prompt_tokens", 1), ("continuous_batching", {"enabled": 1})]:
            packets = frames()
            packets[-1]["timings"][field] = value
            with self.assertRaises(ValueError):
                parse(packets)
        for packets in [frames()[:-1], frames() + frames(), frames()[:2]]:
            with self.assertRaises(ValueError):
                parse(packets)
        with self.assertRaises(ValueError):
            parse(frames(), b"")

    def test_cancellation_requires_interruption_and_idle(self):
        client = Mock()
        client.args.timeout = 10
        connection = Mock()
        events = Mock(side_effect=[(12, 11, 1, 0, 0), (13, 11, 1, 1, 0), (13, 11, 2, 0, 0)])
        with patch.dict(bench["cancel"].__globals__, counters=events,
                        submit=lambda *args: (connection, 0)):
            self.assertGreaterEqual(bench["cancel"](client, []), 0)
        connection.close.assert_called_once()
        events = Mock(side_effect=[(12, 11, 1, 0, 0), (13, 11, 1, 1, 0), (13, 12, 1, 0, 0)])
        with patch.dict(bench["cancel"].__globals__, counters=events,
                        submit=lambda *args: (connection, 0)), patch("time.sleep"), \
                patch("time.monotonic", side_effect=[0, 0, 1, 1, 1, 50]):
            with self.assertRaisesRegex(ValueError, "counters"):
                bench["cancel"](client, [])

    def test_fingerprints_require_same_files(self):
        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "model"
            model.write_bytes(b"abc")
            hashes, _ = bench["fingerprint"]([model], [str(model)])
            self.assertEqual(hashes[0], "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
            with self.assertRaisesRegex(ValueError, "GGUF path"):
                bench["fingerprint"]([model], [str(model) + "x"])

    def test_reference_requires_matched_work(self):
        capture = {"schema": "nextora.mixed.v1", "clients": 2, "lines": 64, "rounds": 1, "max_tokens": 3,
                   "shards_sha256": ["abc"], "output_sha256": "def", "cold_replays_passed": 2,
                   "runtime": {"model_id_sha256": "mod", "geometry_sha256": "geo", "backend": "cpu",
                               "capacity": 2, "prefill_chunk_tokens": 32},
                   "samples": [{"lane": i, "round": 1, "prompt_tokens": 512 - i * 480,
                                "completion_tokens": 3, "finish": "length"} for i in range(2)],
                   "batches": [{"in_flight_overlap_seconds": .1}]}
        bench["check_reference"](capture, copy.deepcopy(capture))
        for path, value in [(("samples", 0, "completion_tokens"), 2), (("runtime", "backend"), "vulkan"),
                            (("batches", 0, "in_flight_overlap_seconds"), 0), (("shards_sha256", 0), "xyz"),
                            (("output_sha256",), "wrong"), (("max_tokens",), 7)]:
            other = copy.deepcopy(capture)
            target = other
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.assertRaises(ValueError):
                bench["check_reference"](capture, other)


if __name__ == "__main__":
    unittest.main()
