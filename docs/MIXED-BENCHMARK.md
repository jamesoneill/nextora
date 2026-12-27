# Interactive latency during long prompts

Run the offline parser tests and a synthetic CPU check from the repository root.
Use a new output filename for each run.

```sh
python scripts/test-benchmark-mixed.py
python scripts/benchmark-mixed.py smoke --binary target/release/nextora --output artifacts/mixed-smoke.json
```

On Windows, use `target/release/nextora.exe`. The smoke check starts a temporary
authenticated CPU server with two slots, a tiny untrained Qwen3 MoE, continuous
batching and `paged-f32`. It checks the reported cache mode, batching flag and
token timings, and rejects a failed group that needed single-row retries.
After timing, the fixture checks a mid-prompt edit with a matching salt.
It compares the result to fresh and unsalted requests and records
`verified_shared_page_tokens`. Only the edit should share full pages.
Pass `--clients 4` for four simultaneous requests and eight cold replays.
Add `--baseline` to use the original CPU path, including on
older builds without token timing. These checks establish protocol behaviour.
Use a trained checkpoint for performance comparisons.

## Compare two configurations

Use a dedicated single-model server with no other clients. Start it with an
absolute GGUF path, enough context for the transcripts and at least as many
slots as clients. Replace the path and model ID below with your own. For
authenticated services, set `NEXTORA_API_KEY` locally and pass `--auth`.
Traffic stays on IPv4 loopback. The default port is 9070.

```sh
nextora serve --backend cpu --model /models/qwen.gguf --parallel 4 --ctx 8192
```

In a second terminal, capture the reference.

```sh
python scripts/benchmark-mixed.py run --model qwen.gguf --shards /models/qwen.gguf --clients 4 --output reference.json
```

Restart with one change, such as adding `--continuous-batching`. Repeat with
the same worker count, machine, driver, checkpoint and memory limits.

```sh
python scripts/benchmark-mixed.py run --model qwen.gguf --shards /models/qwen.gguf --clients 4 --against reference.json --output candidate.json
```

List every shard in order after `--shards`, using the same paths the server
reports. Hashing reads the full checkpoint before warmup and can affect the OS
page cache. Omitting this option disables matching against a reference.
The comparison checks the shard digests, model ID, geometry, backend, capacity,
prefill chunk size, workload, prompt and completion counts, finish reasons,
response digest and client overlap. Host and driver identity remain manual checks.
Repeat trials in alternating order and compare raw samples before drawing
conclusions. No model IDs, paths, messages, cache salts or keys go into reports.

## Read the measurements

The driver warms the model, disconnects a separate live request, then waits
for one interrupted generation and zero active or queued requests. A normal
completion racing the disconnect fails the check. Use a longer prompt if
the request completes before the driver observes it.

Each round starts a long code review on lane 0 and one or three short
conversations on the other lanes. The short histories grow on every turn.
Fresh cache namespaces force all prompts to be evaluated. Increase `--lines`
if a conversation catches up with the long prompt, and keep the actual token
counts within the server context. Every answer is checked against a serial
greedy replay outside the measured rounds.

- `first_token_seconds` and `mean_inter_token_seconds` are native timings from
  generation entry to first token and from first to last token divided by
  the number of intervals. The latter is null for a single token. Legacy
  servers may omit both, recorded as null.
- `first_text_seconds` measures client time from request submission on an open
  connection to the first nonempty content event. `p95_text_gap_seconds`
  measures gaps between those events. Nextora can buffer several tokens in
  one event, so the two sets of measurements can differ.
- `prefill_turns` and `decode_steps` count visits to the scheduler per request.
  `batched_steps` counts the steps that actually shared a projection with
  another request. `largest_decode_batch` measures the widest successful group.
  `single_retries` counts fallbacks. A step shared by two requests appears
  once in each of their samples. Older builds report null counters.
- `in_flight_overlap_seconds` is the common interval of all client requests.
  The server can still execute them serially. A live run requires overlap.
  Smoke tests have no timing or minimum batch-size threshold.
- `completion_tokens_per_wall_second` divides all measured output tokens by
  the sum of round durations. Compare it alongside interactive first-text
  latency and per-lane token timings. With few samples p95 can be the maximum.
