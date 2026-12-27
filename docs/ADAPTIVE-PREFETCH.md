# Adaptive host prefetch for Qwen3.8 Vulkan

Set `NEXTORA_MOE_ADAPTIVE_PREFETCH=1` before loading the model. This opt-in
mode takes precedence over `NEXTORA_MOE_NVME_STREAM` and `NEXTORA_MOE_PREFETCH`.
Unset all three for the default with background reads disabled. Restart the
service between comparisons.

The existing worker predicts an expert and stages its missing gate, up and down
weights in RAM only when they fit without eviction. The single active read,
one queued hint, routing threshold and mandatory evaluation of all selected
experts are unchanged. The adaptive mode rotates between qualifying candidates
and starts at one probe per 32 decode steps across the model's requests.
Prompt tokens do not advance the schedule.

After each hint, the worker compares newly used and newly evicted unused bytes
since its previous sample. More use halves the interval, more waste doubles it,
and a tie holds it steady. A budget refusal or I/O error always doubles it.
The interval stays between 4 and 128 steps. A full queue skips that probe.
No disk type, GPU residency or transfer overlap is inferred.

Read `GET /v1/status` during a run. The model's
`runtime.execution.memory.predictive_host_prefetch` includes `adaptive` and
`adaptive_interval_decode_steps` (null in fixed modes). Under
`runtime.expert_cache`, `prefetch_used_bytes` credits a newly predicted matrix
once on its first prompt or decode lease. `prefetch_unused_evicted_bytes`
counts predicted matrices evicted before use, including memory pressure trims.
Warmup and resident hits add no speculative payload. Unused resident bytes are
unresolved. Leases measure use, not time saved.

Run `cargo test --locked -p nextora-engine --lib prefetch` and
`cargo test --locked -p nextora-engine --lib expert_cache`. For performance,
compare disabled, fixed and adaptive policies with the same checkpoint,
driver, prompt, occupied context, RAM and GPU budgets at 1, 2 and 4 slots.
Check greedy outputs before comparing first-token latency, decode rate,
p95 completion time and disk reads. A full cache can leave no free space
for these hints. Physical GPU and storage performance remain unmeasured.
