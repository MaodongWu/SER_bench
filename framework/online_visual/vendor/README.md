# Vendor References

`deepeyes_reference/` is copied from:

```text
/mnt/nfs/wmd/research/mpla-gfn/baselines/DeepEyes-main/verl/
```

The useful implementation pattern is:

```text
origin_multi_modal_data
  -> visual tool executes bbox crop
  -> observation returns multi_modal_data.image
  -> processor reconstructs prompt token ids and image tensors
  -> next generation turn consumes the new multimodal observation
```

SER does not import this vendor copy at runtime. The pattern is reimplemented
behind `online_visual/backends.py`, `multimodal_tool_env.py`, and
`online_rollout.py`, so that SER can add semantic state boundaries, current
actor log-prob recomputation, `F_phi`, and SubTB without inheriting DeepEyes'
global tool registry or reward contract.

The copied files are reference material, not a second competing trainer.
