#!/usr/bin/env python3
"""Evaluate a trained SER actor with the same online prompt/tool environment.

The evaluator deliberately uses ``OnlineVisualRollout`` rather than LMMS
direct-answer templates.  The external judge only decides semantic answer and
evidence quality after each fresh online rollout; it does not select routes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "SER/framework"))

from online_visual.backends import HFQwenVLBackend
from online_visual.checkpoint import load_checkpoint
from online_visual.flow_head import StateFlowHead
from online_visual.online_rollout import OnlineVisualRollout
from online_visual.reward_adapter import RewardComponents
from online_visual.reward_judge import ExternalVisionRewardJudge


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["vstar", "mme_lite"], required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--judge-api-key-env", default="SILICONFLOW_API_KEY")
    parser.add_argument("--judge-timeout", type=float, default=45.0)
    parser.add_argument("--judge-max-retries", type=int, default=2)
    parser.add_argument("--max-turns", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--action-max-new-tokens", type=int, default=None)
    parser.add_argument("--answer-max-new-tokens", type=int, default=None)
    parser.add_argument("--max-crops", type=int, default=3)
    parser.add_argument("--min-pixels", type=int, default=200704)
    parser.add_argument("--max-pixels", type=int, default=401408)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def vstar_rows(path: Path, image_root: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            if not raw.strip():
                continue
            value = json.loads(raw)
            text = str(value["text"])
            label = str(value["label"]).strip().upper()
            options = text.split("\n")
            option_text = next((line.strip() for line in options if line.startswith(f"({label})")), label)
            rows.append({
                "id": str(value.get("question_id", len(rows))),
                "image": image_root / str(value["image"]),
                "question": text,
                "reference": f"{label}. {option_text}",
                "category": value.get("category", "unknown"),
            })
    return rows


def mme_rows(path: Path, image_root: Path) -> list[dict[str, Any]]:
    values = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for value in values:
        choices = [str(item) for item in value.get("Answer choices", [])]
        choice_text = "\n".join(choices)
        truth = str(value.get("Ground truth", "")).strip().upper()
        selected = next((item for item in choices if item.startswith(f"({truth})")), truth)
        rows.append({
            "id": str(value["Question_id"]),
            "image": image_root / str(value["Image"]),
            "question": f"{value['Text']}\nThe choices are listed below:\n{choice_text}",
            "reference": f"{truth}. {selected}",
            "category": value.get("Category", "unknown"),
        })
    return rows


def load_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = vstar_rows(args.labels, args.image_root) if args.dataset == "vstar" else mme_rows(args.labels, args.image_root)
    if args.limit:
        rows = rows[: args.limit]
    return rows


def main() -> None:
    args = parse_args()
    if args.world_size < 1 or not 0 <= args.rank < args.world_size:
        raise ValueError("rank/world-size are inconsistent")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not args.sft_adapter.joinpath("adapter_config.json").is_file():
        raise FileNotFoundError(args.sft_adapter / "adapter_config.json")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    rows = load_rows(args)
    assigned = rows[args.rank :: args.world_size]
    print(
        f"dataset={args.dataset} rank={args.rank} world_size={args.world_size} "
        f"assigned={len(assigned)}/{len(rows)} device={device}",
        flush=True,
    )

    backend = HFQwenVLBackend(
        str(args.model),
        device=device,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        adapter_path=str(args.sft_adapter),
    )
    backend.configure_training(tuning="lora")
    backend.actor_model.eval()
    hidden_size = int(getattr(backend.model.config, "hidden_size", 3584))
    flow_head = StateFlowHead(hidden_size).to(device)
    load_checkpoint(args.checkpoint, actor=backend.actor_model, flow_head=flow_head, map_location=device)
    backend.actor_model.eval()

    judge = ExternalVisionRewardJudge(
        args.judge_model,
        api_key_env=args.judge_api_key_env,
        timeout=args.judge_timeout,
        max_retries=args.judge_max_retries,
    )
    rollout = OnlineVisualRollout(
        backend,
        max_turns=args.max_turns,
        max_new_tokens=args.max_new_tokens,
        action_max_new_tokens=args.action_max_new_tokens,
        answer_max_new_tokens=args.answer_max_new_tokens,
        max_crops=args.max_crops,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows_out = []
    started = __import__("time").monotonic()
    for index, row in enumerate(assigned, 1):
        image = Image.open(row["image"]).convert("RGB")

        def reward_fn(*, question: str, reference: str, answer: str, evidence: str, images: list[Any]) -> RewardComponents:
            return judge.score(question, reference, answer, evidence, images)

        result = rollout.run(row["id"], image, row["question"], row["reference"], reward_fn=reward_fn)
        components = result.reward_components
        payload = result.trajectory.to_dict()
        payload.update({
            "dataset": args.dataset,
            "question_id": row["id"],
            "category": row["category"],
            "question": row["question"],
            "reference": row["reference"],
            "answer": result.answer,
            "evidence": result.evidence,
            "judge_answer_score": float(components.answer) if components else None,
            "judge_evidence_score": float(components.evidence) if components else None,
            "judge_format_score": float(components.format) if components else None,
            "semantic_correct": bool(components and components.answer >= 0.5),
        })
        rows_out.append(payload)
        elapsed = max(__import__("time").monotonic() - started, 1e-6)
        rate = index / elapsed
        eta = (len(assigned) - index) / max(rate, 1e-9)
        if index == 1 or index % 10 == 0 or index == len(assigned):
            print(
                f"dataset={args.dataset} rank={args.rank} completed={index}/{len(assigned)} "
                f"progress={index / max(len(assigned), 1):.2%} rate={rate:.3f}/s eta={eta / 60:.1f}m",
                flush=True,
            )

    args.output.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows_out) + "\n", encoding="utf-8")
    print(f"status=complete output={args.output} rows={len(rows_out)}", flush=True)


if __name__ == "__main__":
    main()
