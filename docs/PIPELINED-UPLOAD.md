# Pipelined host staging for packed expert batches

Set `NEXTORA_MOE_PIPELINED_UPLOAD=1` before loading a model to try this
experimental upload policy. Unset it to use the original single staging
buffer. Restart between trials. The option is independent of predictive
GGUF reads into the host cache.

For a batch of cache misses larger than the normal staging window, the
Vulkan projection cache can split its staging allowance into two separate
mapped buffers. While a copy is submitted, the CPU fills the other buffer.
The last copy still runs the existing CPU fallback callback once. Each fence
joins before reusing a slot or publishing a cache entry. A failed callback
abandons the batch. This path serves Qwen3.8 expert misses, hybrid MoE and
oversized batches from the recorded upload path. Ordinary single-window
uploads and the small recorded copy path are unchanged.

The two buffers share the previous per-batch limit of 16 MiB. A smaller
window may apply under memory pressure. The allocator checks the device's
reported memory requirements, remaining allocation slots, and live host and
GPU budgets. If a pair is ineligible or hits the budget, the original
single-buffer policy applies. Errors from the driver are propagated.

Read `pipelined_host_staging_requested`, `pipelined_host_staging_batches`
and `pipelined_host_staging_windows` in the projection cache statistics.
The counters cover completed multi-window batches through the new path.
They measure submissions, not elapsed overlap. There is one queue.
`transfer_compute_overlap` remains false.

Run `cargo test --locked -p nextora-engine --lib pipeline_requires_opt_in`.
With a Vulkan ICD available set `NEXTORA_VULKAN_TEST=1`, then run
`cargo test --locked -p nextora-engine --lib software_vulkan_pipelined_expert_batch -- --ignored --test-threads=1`.
The synthetic test compares padded readback, failure cleanup, cache publication
and submission counts. The extra staging window can increase submissions.
Compare disabled and enabled runs with identical device, driver, checkpoint,
occupied context, budgets and slot counts before drawing timing conclusions.
