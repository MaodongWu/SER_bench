"""Production-oriented online rollout and grouped SubTB building blocks.

These modules deliberately sit beside the validated single-sample prototype.
They provide the contracts needed for a vLLM/SGLang service without silently
changing the existing training entry point.
"""

from .async_judge_pool import AsyncJudgePool
from .group_subtb import assign_group_weights, positive_reward
from .trajectory_buffer import TrajectoryBuffer
from .batch_subtb_bridge import BatchSubTBBridge, BatchSubTBUpdate
from .batch_coordinator import BatchRolloutCoordinator, BatchCoordinatorStats
from .batch_trainer_runner import BatchTrainerRunner, BatchTrainingReport
from .group_assembler import GroupAssembler, RolloutGroupInput
from .vllm_batch_worker import VLLMBatchWorker, WorkerBatch, WorkerBatchResult
from .batch_service_trainer import BatchServiceTrainer, ServiceTrainerConfig

__all__ = ["AsyncJudgePool", "TrajectoryBuffer", "BatchSubTBBridge", "BatchSubTBUpdate", "BatchRolloutCoordinator", "BatchCoordinatorStats", "BatchTrainerRunner", "BatchTrainingReport", "GroupAssembler", "RolloutGroupInput", "VLLMBatchWorker", "WorkerBatch", "WorkerBatchResult", "BatchServiceTrainer", "ServiceTrainerConfig", "assign_group_weights", "positive_reward"]
