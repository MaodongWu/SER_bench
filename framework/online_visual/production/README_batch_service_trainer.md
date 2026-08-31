# Standalone batch service trainer

This path is additive. It does **not** replace
`scripts/training/train_online_visual_subtb_v1.py`.

Runtime contract:

```text
vLLM/OpenAI-compatible backend.generate_batch
  -> VLLMBatchWorker
  -> BatchOnlineVisualRollout
  -> BatchServiceTrainer
  -> HF actor recompute (differentiable)
  -> OnlineSubTBTrainer.train_group_batch
```

The vLLM actor is generation-only. The differentiable actor must remain a
resident HF model (normally initialized from the same SFT actor checkpoint),
because an OpenAI-compatible response does not contain gradients or reliable
training log-probabilities.

Required invariants before a GPU smoke:

1. `rollouts_per_group=K` and explicit `group_id` values.
2. `BatchRolloutItem.to_rollout_result()` succeeds for every item.
3. `tensorize_rollouts_batch()` returns one row per rollout.
4. Group weights are `1/K`; no within-group ranking/centering is applied.
5. vLLM and HF actor use the same model revision and pixel limits.
6. Old trainer output directories are never reused by the new runner.

The current `HFQwenVLBackend.recompute_batch()` is a correctness-preserving
single-flight fallback behind a batch API. Packed multimodal recomputation is
an independent optimization and must be benchmarked only after this contract
passes on real hardware.

