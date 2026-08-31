# Production Online Visual SubTB

> **Integration status (2026-08-24): not connected to the formal training
> entry point.** `train_online_visual_subtb_v1.py` currently uses HuggingFace
> generation/recomputation, synchronous external judging, question-sized
> updates, and explicit multi-rank gradient synchronization. The modules in
> this directory are production-oriented building blocks, not evidence that a
> vLLM/SGLang/async rollout engine was used by an experiment.

## Multi-rollout rule

For one condition `x`, sample `K` trajectories:

```text
tau_1, ..., tau_K ~ P_theta(. | x)
R_1, ..., R_K > 0
```

Every path keeps its absolute terminal reward. There is no within-group
ranking, centering, or GRPO-style advantage. The paths cooperate because they
share the actor `P_theta`, share the initial state flow `F_phi(s0)`, and are
averaged as one condition-sized SubTB contribution:

```text
w_k = 1 / K
```

In the formal default, each path's internal lambda-weighted subtrajectory mass
is normalized to one before applying `w_k`. Direct and crop rollouts therefore
receive equal total trajectory mass despite having different numbers of
semantic boundaries. The unnormalized variant is named the
`subtrajectory-mass` ablation.

For each path, all semantic subtrajectories still use the usual residual:

```text
log F_phi(s_i) + sum(log P_theta(edge)) - log F_phi(s_j)
```

with `log F_phi(s_T) = log R_k`. Thus a high-reward path pulls probability
mass toward itself, while lower-reward paths still teach the model which
valid regions of trajectory space have lower mass. They are not discarded.

The only group operation is equal-mass Monte Carlo aggregation. A reward
transform may calibrate the absolute judge score to a positive value, but it
must be global and fixed across questions, never computed from group ranks.

## Runtime path

```text
vLLM/SGLang OpenAI service
  -> active-request scheduler
  -> dynamic crop environment
  -> observation cache
  -> async judge pool
  -> on-policy trajectory buffer
  -> current HF actor recomputation
  -> grouped batch SubTB update
```

The service layer does not provide actor training log-probabilities. The HF
actor remains the source of truth for the differentiable recomputation step.
