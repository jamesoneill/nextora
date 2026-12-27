#!/usr/bin/env python3
"""Measure interactive streaming under a concurrent long prefill on a dedicated local server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import importlib.util
import json
import math
import os
from pathlib import Path
import secrets
import sys
import tempfile
import threading
import time


def helper(filename):
    spec = importlib.util.spec_from_file_location(filename[:-3], Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


chats = helper("benchmark-conversations.py")
require, count, seconds = chats.require, chats.count, chats.seconds


def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1] if values else None


def read_stream(response, model, limit, start):
    """Read native one-line SSE frames. A text event can contain several tokens."""
    require(response.status == 200, f"chat returned HTTP {response.status}")
    require(response.getheader("Content-Type", "").split(";")[0] == "text/event-stream",
            "expected an event stream")
    remaining = 8 * 1024 * 1024
    identity = finish = final = None
    message = {"role": "assistant", "content": ""}
    arrivals = []
    while True:
        line = response.readline(remaining + 1)
        now = time.monotonic()
        remaining -= len(line)
        require(remaining >= 0 and line.endswith(b"\n"), "oversized or truncated stream")
        if not line.strip():
            continue
        require(line.startswith(b"data: "), "invalid SSE framing")
        if line.strip() == b"data: [DONE]":
            require(final is not None and arrivals, "missing final usage or text")
            break
        frame = json.loads(line[6:])
        require(isinstance(frame, dict) and final is None and frame.get("model") == model
                and frame.get("object") == "chat.completion.chunk", "invalid native chunk")
        if identity is None:
            identity = frame["id"]
            require(isinstance(identity, str) and identity, "missing stream id")
        require(frame["id"] == identity, "stream id changed")
        if finish is not None:
            require(frame["choices"] == [] and "usage" in frame, "expected terminal usage")
            final = frame
            continue
        require(len(frame["choices"]) == 1 and "usage" not in frame, "unexpected choices")
        choice = frame["choices"][0]
        delta, finish = choice["delta"], choice["finish_reason"]
        require(count(choice["index"]) == 0 and finish in (None, "length", "stop")
                and delta.get("role", "assistant") == "assistant"
                and set(delta) <= {"content", "reasoning_content", "role"}, "expected text chat")
        for key in ("content", "reasoning_content"):
            if key in delta:
                require(isinstance(delta[key], str), "non-text delta")
                message[key] = message.get(key, "") + delta[key]
        if delta.get("content"):
            arrivals.append(now)
    usage, timing = final["usage"], final["timings"]
    prompt, generated = count(usage["prompt_tokens"]), count(usage["completion_tokens"])
    require(prompt > 0 and 0 < generated <= limit and (finish != "length" or generated == limit)
            and count(usage["total_tokens"]) == prompt + generated
            and count(usage["prompt_tokens_details"]["cached_tokens"]) == 0
            and count(timing["cached_prompt_tokens"]) == 0, "unexpected token usage or cache hit")
    first = mean = None
    if "first_token_seconds" in timing or "mean_inter_token_seconds" in timing:
        first = seconds(timing["first_token_seconds"])
        mean = timing["mean_inter_token_seconds"]
        if generated > 1:
            mean = seconds(mean)
        else:
            require(mean is None, "one token cannot have an inter-token interval")
    batching = None
    stats = dict.fromkeys(("prefill_turns", "decode_steps", "batched_steps",
                           "largest_decode_batch", "single_retries"))
    if "continuous_batching" in timing:
        report = timing["continuous_batching"]
        batching = report["enabled"]
        require(type(batching) is bool, "invalid continuous batching state")
        stats = {k: count(report.get(k)) for k in stats}
        turns, steps, grouped, width, retries = stats.values()
        if batching:
            require(1 <= turns <= prompt and generated - 1 <= steps <= generated
                    and (finish != "length" or steps == generated - 1)
                    and grouped + retries <= steps and width <= 4
                    and (width > 0) == (steps > 0) and (width > 1) == (grouped > 0),
                    "inconsistent scheduler counters")
        else:
            require(not any(stats.values()), "scheduler counters present while disabled")
    metrics = {
        "continuous_batching": batching, **stats,
        "prompt_tokens": prompt, "completion_tokens": generated, "finish": finish,
        "prefill_seconds": seconds(timing["prefill_seconds"]),
        "decode_seconds": seconds(timing["decode_seconds"]),
        "first_token_seconds": first, "mean_inter_token_seconds": mean,
        "first_text_seconds": arrivals[0] - start, "latency_seconds": now - start,
        "text_events": len(arrivals),
        "p95_text_gap_seconds": p95([b - a for a, b in zip(arrivals, arrivals[1:])]),
    }
    return message, metrics, start, now


def submit(client, messages, gate=None):
    args = client.args
    payload = json.dumps({"model": args.model, "messages": messages, "temperature": 0,
                          "cache_salt": secrets.token_hex(16), "max_tokens": args.max_tokens,
                          "chat_template_kwargs": {"enable_thinking": False},
                          "stream": True, "stream_options": {"include_usage": True}}).encode()
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=args.timeout)
    try:
        conn.connect()
        if gate:
            gate.wait(timeout=30)
        start = time.monotonic()
        conn.request("POST", "/v1/chat/completions", payload, client.headers)
        return conn, start
    except BaseException:
        conn.close()
        raise


def stream(client, messages, gate):
    conn, start = submit(client, messages, gate)
    try:
        with conn.getresponse() as response:
            return read_stream(response, client.args.model, client.args.max_tokens, start)
    finally:
        conn.close()


def counters(client):
    data = client.request("/api/insight/live")
    metrics = data["measurements"]
    return tuple(count(n) for n in (metrics["started_requests"], metrics["completed_requests"],
                                    metrics["interrupted_or_failed_requests"],
                                    data["admission"]["active"], data["admission"]["queued"]))


def wait_for(client, expected):
    deadline = time.monotonic() + min(client.args.timeout, 30)
    while time.monotonic() < deadline:
        if counters(client) == expected:
            return
        time.sleep(.01)
    raise ValueError("expected admission and generation counters not observed; use a dedicated server")


def cancel(client, messages):
    # Disconnect only after the runtime reports one live generation. A normal
    # completion racing the disconnect must never qualify as a cancellation.
    started, done, failed, active, queued = counters(client)
    require(active == queued == 0, "server must be idle")
    conn, _ = submit(client, messages)
    try:
        wait_for(client, (started + 1, done, failed, 1, 0))
    finally:
        disconnect = time.monotonic()
        conn.close()
    wait_for(client, (started + 1, done, failed + 1, 0, 0))
    return time.monotonic() - disconnect


def describe(client):
    runtime = client.status()
    raw = client.request("/v1/status")
    config = raw["runtime"]["config"]
    runtime["geometry_sha256"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    runtime["prefill_chunk_tokens"] = count(raw["prefill_chunk_tokens"])
    runtime["host_kv"] = raw["runtime"]["host_memory_plan"].get("host_kv_format")
    return runtime, raw["runtime"]["shards"]


def fingerprint(paths, reported):
    # Only open files explicitly supplied on the command line.
    if not paths:
        return None, []
    def comparable(path):
        # Rust canonical paths on Windows can include the extended drive prefix.
        return os.path.normcase(str(path).removeprefix("\\\\?\\")) if sys.platform == "win32" else str(path)
    require([comparable(p) for p in paths] == [comparable(s) for s in reported], "supply every GGUF path exactly as loaded, in shard order")
    initial = [p.stat() for p in paths]
    digests = []
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        digests.append(digest.hexdigest())
    return digests, initial


def run(args, fixture_key=None):
    client = chats.Client(args)
    if fixture_key:
        client.headers["Authorization"] = "Bearer " + fixture_key
    runtime, reported = describe(client)
    hashes, initial = fingerprint(args.shards, reported)
    clients = args.clients[0]
    long_prompt = [chats.coding_prompt(args.lines, 0, False)]
    # Warm up and prove recovery before measuring. Every measured request uses
    # a new namespace, including interactive clients with growing transcripts.
    started, done, failed, active, queued = counters(client)
    require(active == queued == 0, "server must be idle")
    client.chat(long_prompt, secrets.token_hex(16), 1, cold=True)
    wait_for(client, (started + 1, done + 1, failed, 0, 0))
    recovery = cancel(client, long_prompt)
    histories = [[{"role": "user", "content": f"Give a Python assert for {i} + 1."}]
                 for i in range(1, clients)]
    samples, batches, checks = [], [], []
    with ThreadPoolExecutor(max_workers=clients) as pool:
        for turn in range(args.rounds):
            messages = [long_prompt] + histories
            gate = threading.Barrier(clients)
            futures = [pool.submit(stream, client, m, gate) for m in messages]
            rows = [f.result() for f in futures]
            start, end = min(r[2] for r in rows), max(r[3] for r in rows)
            overlap = min(r[3] for r in rows) - max(r[2] for r in rows)
            require(fixture_key or overlap > 0, "no simultaneous requests; increase --lines or --max-tokens")
            require(rows[0][1]["prompt_tokens"] > max(r[1]["prompt_tokens"] for r in rows[1:]),
                    "interactive transcript reached long prompt length; increase --lines")
            batches.append({"wall_seconds": end - start, "in_flight_overlap_seconds": max(0, overlap)})
            for lane, result in enumerate(rows):
                checks.append((messages[lane].copy(), result))
                samples.append({"round": turn + 1, "lane": lane, **result[1]})
                if lane:
                    histories[lane - 1].extend([result[0], {"role": "user", "content":
                                               f"Now add {turn + 2} and test that result."}])
    # Serial cold replays are outside the measurement window and check the
    # actual assistant text, reasoning, token accounting and stop condition.
    for messages, original in checks:
        chats.parity(original, client.chat(messages, secrets.token_hex(16), args.max_tokens, cold=True))
    wait_for(client, (started + 2 + 2 * len(checks), done + 1 + 2 * len(checks), failed + 1, 0, 0))
    require(describe(client) == (runtime, reported), "runtime changed")
    require(len({s["continuous_batching"] for s in samples}) == 1, "batching mode changed")
    for before, path in zip(initial, args.shards):
        after = path.stat()
        require((before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size)
                == (after.st_dev, after.st_ino, after.st_mtime_ns, after.st_size), "shard changed")
    interactive = [s for s in samples if s["lane"]]
    return {"schema": "nextora.mixed.v1", "shards_sha256": hashes, "runtime": runtime, "lines": args.lines,
            "clients": clients, "rounds": args.rounds, "max_tokens": args.max_tokens,
            "disconnect_to_idle_seconds": recovery, "cold_replays_passed": len(checks),
            "completion_tokens_per_wall_second": sum(s["completion_tokens"] for s in samples)
            / sum(b["wall_seconds"] for b in batches),
            "p95_interactive_first_text_seconds": p95([s["first_text_seconds"] for s in interactive]),
            "batches": batches, "samples": samples,
            "output_sha256": hashlib.sha256(json.dumps([r[0] for _, r in checks], sort_keys=True).encode()).hexdigest()}


def probe_prefix(client):
    """Fork an edited prompt in a matching namespace, then compare cold answers."""
    salt = secrets.token_hex(16)
    def ask(edited, namespace):
        messages = [chats.coding_prompt(24, 0, edited)]
        data = {"model": client.args.model, "messages": messages, "temperature": 0,
                "max_tokens": 4, "chat_template_kwargs": {"enable_thinking": False}}
        if namespace is not None:
            data["cache_salt"] = namespace
        started, done, failed, active, queued = counters(client)
        require(active == queued == 0, "expected an idle server for prefix probe")
        reply = client.request("/v1/chat/completions", data)
        wait_for(client, (started + 1, done + 1, failed, 0, 0))
        usage, timings = reply["usage"], reply["timings"]
        cached = count(usage["prompt_tokens_details"]["cached_tokens"])
        shared = count(timings["shared_page_tokens"])
        require(cached == count(timings["cached_prompt_tokens"]) == shared
                and shared < count(usage["prompt_tokens"]), "inconsistent page counters")
        return shared, (reply["choices"], usage["completion_tokens"])

    require(ask(False, salt)[0] == 0, "unexpected initial reuse")
    shared, output = ask(True, salt)
    require(shared >= 64 and shared % 64 == 0, "missing full-page reuse after edit")
    for namespace in (secrets.token_hex(16), None, None):
        reuse, cold = ask(True, namespace)
        require(reuse == 0 and cold == output, "page isolation or cold replay failed")
    return shared


def smoke(args):
    validation = helper("validate-native-api.py")
    with tempfile.TemporaryDirectory() as td:
        model = Path(td).resolve() / "mixed.gguf"
        validation.fixtures.fixture_copy(validation.ROOT / "tests/fixtures/tiny-qwen3moe.gguf", model, False)
        validation.add_template(model)
        flags = ["--cpu"]
        if not args.baseline:
            flags.extend(["--continuous-batching", "--host-kv", "paged-f32"])
        with validation.server(args.binary.resolve(), model, parallel=args.clients[0], context=4096, backend=flags) as (port, _):
            args.port, args.model, args.auth = port, model.name, False
            args.shards = [model]
            report = run(args, validation.KEY)
            if not args.baseline:
                require(report["runtime"]["host_kv"] == "paged-f32", "paged CPU cache missing")
                require(all(s["first_token_seconds"] is not None and s["mean_inter_token_seconds"] is not None
                            and s["continuous_batching"] is True and s["single_retries"] == 0
                            for s in report["samples"]),
                        "missing native timings, disabled scheduler or failed batch")
                client = chats.Client(args)
                client.headers["Authorization"] = "Bearer " + validation.KEY
                report["verified_shared_page_tokens"] = probe_prefix(client)
            report["synthetic_fixture"] = True
            return report


def check_reference(report, baseline):
    require(report["shards_sha256"], "comparison requires --shards")
    for key in ("schema", "clients", "lines", "rounds", "max_tokens", "shards_sha256",
                "output_sha256", "cold_replays_passed"):
        require(report[key] == baseline[key], f"reference differs in {key}")
    for key in ("model_id_sha256", "geometry_sha256", "backend", "capacity", "prefill_chunk_tokens"):
        require(report["runtime"][key] == baseline["runtime"][key], f"reference differs in {key}")
    for left, right in zip(report["samples"], baseline["samples"], strict=True):
        for key in ("lane", "round", "prompt_tokens", "completion_tokens", "finish"):
            require(left[key] == right[key], f"reference sample differs in {key}")
    require(len(baseline["batches"]) == len(report["batches"]) and
            all(seconds(b["in_flight_overlap_seconds"]) > 0 for b in baseline["batches"]),
            "reference lacks client overlap")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    fixture = sub.add_parser("smoke")
    fixture.add_argument("--binary", type=Path, required=True)
    fixture.add_argument("--baseline", action="store_true", help="use the original CPU path for comparison")
    fixture.add_argument("--clients", type=int, choices=[2, 4], default=2)
    fixture.set_defaults(lines=64, rounds=2, timeout=30, max_tokens=32)
    live = sub.add_parser("run")
    live.add_argument("--port", type=int, default=9070)
    live.add_argument("--auth", action="store_true")
    live.add_argument("--model", required=True)
    live.add_argument("--against", type=Path, help="require a matched reference capture with shard hashes")
    live.add_argument("--shards", nargs="+", default=[], type=Path,
                      help="hash these local GGUF files in the exact order and path form used by the server")
    live.add_argument("--clients", type=int, choices=[2, 4], default=2)
    live.add_argument("--lines", type=int, default=128)
    live.add_argument("--rounds", type=int, default=4)
    live.add_argument("--max-tokens", type=int, default=64)
    live.add_argument("--timeout", type=int, default=600)
    for cmd in (fixture, live):
        cmd.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        if not (args.model.strip() and 1 <= args.port <= 65535 and 1 <= args.timeout <= 86400
                and 1 <= args.rounds <= 32 and 8 <= args.lines <= 8192 and 2 <= args.max_tokens <= 2048):
            parser.error("invalid model, port, timeout or workload")
    args.clients = [args.clients]
    if args.output.exists():
        parser.error("output already exists")
    try:
        report = smoke(args) if args.mode == "smoke" else run(args)
        if args.mode == "run" and args.against:
            previous = args.against.read_bytes()
            check_reference(report, json.loads(previous))
            report["matched_reference_sha256"] = hashlib.sha256(previous).hexdigest()
        raw = json.dumps(report, allow_nan=False, indent=2)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            f.write(raw + "\n")
    except (OSError, http.client.HTTPException, threading.BrokenBarrierError, KeyError, AttributeError,
            IndexError, TypeError, OverflowError, RecursionError, UnicodeError, json.JSONDecodeError) as exc:
        raise SystemExit("server, protocol or file failure: " + type(exc).__name__) from None
    except ValueError as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
