"""Measure steady-state GRID training steps for lowlabel.py.

usage: python perf_grid.py --data DIR --auto-avsr DIR --json-out OUT
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import torch

import lowlabel

VARIANTS = ("baseline", "fused", "checkpoint")


def device_sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def memory_gb(device: str) -> dict[str, float]:
    if device != "mps":
        return {"current_gb": 0.0, "driver_gb": 0.0}
    return {
        "current_gb": torch.mps.current_allocated_memory() / 2**30,
        "driver_gb": torch.mps.driver_allocated_memory() / 2**30,
    }


def clip_foreach_probe(device: str) -> dict[str, Any]:
    try:
        param = torch.nn.Parameter(torch.ones(4, device=device))
        param.grad = torch.ones_like(param)
        torch.nn.utils.clip_grad_norm_([param], 1.0, foreach=True)
        return {"device": device, "ok": True}
    except Exception as exc:
        return {"device": device, "ok": False, "error": f"{type(exc).__name__}: {exc}"}


def variant_order(round_index: int) -> list[str]:
    shift = round_index % len(VARIANTS)
    return list(VARIANTS[shift:] + VARIANTS[:shift])


def build_training(args: argparse.Namespace, checkpointing: bool):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    config, model = lowlabel.build(args.auto_avsr, args.size, args.recipe, args.units, False)
    if checkpointing:
        model.activation_checkpoint = lowlabel.ActivationCheckpoint(model.encoder, enabled=True, frontend=model.frontend)
    model.to(args.device).train()
    data = lowlabel.Data(args.data, None)
    train = data.splits["train"]
    if not train:
        raise SystemExit(f"no training rows under {args.data}")
    from datamodule.transforms import AdaptiveTimeMask
    from espnet.nets.pytorch_backend.transformer.label_smoothing_loss import LabelSmoothingLoss

    mask_time = AdaptiveTimeMask(10, 25)
    smoothing = LabelSmoothingLoss(len(config["vocab"]), -1, 0.1, False)
    fused = args.variant == "fused"
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.03, betas=(0.9, 0.98), fused=fused
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)
    return config, model, data, train, mask_time, smoothing, optimizer, schedule


def planned_rows(train: list[dict], batch: int, step: int, seed: int) -> list[dict]:
    order = random.Random(seed).sample(range(len(train)), len(train))
    first = (step * batch) % len(order)
    return [train[order[(first + offset) % len(order)]] for offset in range(batch)]


def make_batch(args: argparse.Namespace, data, train, config: dict, mask_time, step: int):
    batch = config["batch"]
    rows = planned_rows(train, batch, step, args.seed)
    torch.manual_seed(args.seed + 10_000 + step)
    random.seed(args.seed + 10_000 + step)
    return lowlabel.batch_tensors(data, rows, config, mask_time, random.Random(args.seed + step), False)


def run_step(args: argparse.Namespace, config: dict, model, data, train, mask_time, smoothing, optimizer, schedule, step: int) -> dict[str, Any]:
    started = time.perf_counter()
    video, lengths, labels, targets = make_batch(args, data, train, config, mask_time, step)
    data_seconds = time.perf_counter() - started
    with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device != "cpu"):
        loss, _parts = lowlabel.losses(model, config, video.to(args.device), lengths, labels, targets, smoothing)
    forward_memory = memory_gb(args.device)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    backward_memory = memory_gb(args.device)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    optimizer.step()
    schedule.step()
    device_sync(args.device)
    seconds = time.perf_counter() - started
    memory = memory_gb(args.device)
    frames = int(video.shape[0] * video.shape[1])
    return {
        "step": step,
        "seconds": round(seconds, 6),
        "data_seconds": round(data_seconds, 6),
        "frames": frames,
        "frames_per_s": round(frames / seconds, 3),
        "loss": round(float(loss.detach().cpu()), 6),
        "forward_current_gb": forward_memory["current_gb"],
        "forward_driver_gb": forward_memory["driver_gb"],
        "backward_current_gb": backward_memory["current_gb"],
        "backward_driver_gb": backward_memory["driver_gb"],
        **memory,
    }


def summarize_steps(rows: list[dict[str, Any]]) -> dict[str, Any]:
    seconds = [row["seconds"] for row in rows]
    data_seconds = [row["data_seconds"] for row in rows]
    frames_per_s = [row["frames_per_s"] for row in rows]
    return {
        "steps": len(rows),
        "seconds_median": round(statistics.median(seconds), 6),
        "seconds_mean": round(statistics.mean(seconds), 6),
        "seconds_min": round(min(seconds), 6),
        "seconds_max": round(max(seconds), 6),
        "data_seconds_median": round(statistics.median(data_seconds), 6),
        "frames_per_s_median": round(statistics.median(frames_per_s), 3),
        "frames_per_s_mean": round(statistics.mean(frames_per_s), 3),
    }


def shape_record(args: argparse.Namespace, config: dict) -> dict[str, Any]:
    return {
        "size": args.size,
        "recipe": args.recipe,
        "units": args.units,
        "batch": config["batch"],
        "frames": lowlabel.FRAMES,
        "crop": [88, 88],
        "dtype": "bf16-autocast",
        "device": args.device,
    }


def finite_gradient_report(model) -> dict[str, int]:
    tensors = finite_tensors = elements = finite_elements = 0
    for param in model.parameters():
        if param.grad is None:
            continue
        tensors += 1
        elements += param.grad.numel()
        finite = torch.isfinite(param.grad)
        finite_elements += int(finite.sum().item())
        finite_tensors += int(bool(finite.all().item()))
    return {
        "tensors": tensors,
        "finite_tensors": finite_tensors,
        "elements": elements,
        "finite_elements": finite_elements,
    }


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    process_memory = memory_gb(args.device)
    config, model, data, train, mask_time, smoothing, optimizer, schedule = build_training(
        args, args.variant == "checkpoint"
    )
    construction_memory = memory_gb(args.device)
    rows = []
    total = args.warmup_steps + args.measured_steps
    for step in range(total):
        rows.append(
            run_step(args, config, model, data, train, mask_time, smoothing, optimizer, schedule, step)
        )
    measured = rows[args.warmup_steps :]
    memory_rows = rows
    peak_driver = max(row["driver_gb"] for row in memory_rows)
    peak_current = max(row["current_gb"] for row in memory_rows)
    peak_forward_driver = max(row["forward_driver_gb"] for row in memory_rows)
    peak_backward_driver = max(row["backward_driver_gb"] for row in memory_rows)
    peak_forward_current = max(row["forward_current_gb"] for row in memory_rows)
    peak_backward_current = max(row["backward_current_gb"] for row in memory_rows)
    checkpoint_control = getattr(model, "activation_checkpoint", None)
    return {
        "artifact": "grid-lowlabel-perf-worker-v1",
        "variant": args.variant,
        "checkpoint_regions": 0 if checkpoint_control is None else checkpoint_control.regions,
        "checkpoint_forward_calls": 0 if checkpoint_control is None else checkpoint_control.wrapped_calls,
        "torch": torch.__version__,
        "shape": shape_record(args, config),
        "warmup_steps": args.warmup_steps,
        "measured_steps": args.measured_steps,
        "steps": [{**row, "warmup": row["step"] < args.warmup_steps} for row in rows],
        "measured": summarize_steps(measured),
        "memory": {
            "process_start": process_memory,
            "after_construction": construction_memory,
            "peak_driver_gb": round(peak_driver, 6),
            "peak_driver_delta_gb": round(peak_driver - construction_memory["driver_gb"], 6),
            "peak_current_gb": round(peak_current, 6),
            "peak_current_delta_gb": round(peak_current - construction_memory["current_gb"], 6),
            "peak_forward_driver_delta_gb": round(peak_forward_driver - construction_memory["driver_gb"], 6),
            "peak_backward_driver_delta_gb": round(peak_backward_driver - construction_memory["driver_gb"], 6),
            "peak_forward_current_delta_gb": round(peak_forward_current - construction_memory["current_gb"], 6),
            "peak_backward_current_delta_gb": round(peak_backward_current - construction_memory["current_gb"], 6),
        },
        "loss": {"first": rows[0]["loss"], "last": rows[-1]["loss"]},
        "finite_gradients": finite_gradient_report(model),
    }


def build_variant(args: argparse.Namespace, variant: str):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    config, model = lowlabel.build(args.auto_avsr, args.size, args.recipe, args.units, False)
    if variant == "checkpoint":
        model.activation_checkpoint = lowlabel.ActivationCheckpoint(model.encoder, enabled=True, frontend=model.frontend)
    model.to(args.device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.03, betas=(0.9, 0.98), fused=variant == "fused"
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)
    return config, model, optimizer, schedule


def run_paired_worker(args: argparse.Namespace) -> dict[str, Any]:
    data = lowlabel.Data(args.data, None)
    train = data.splits["train"]
    if not train:
        raise SystemExit(f"no training rows under {args.data}")
    states = {}
    config = None
    for variant in VARIANTS:
        variant_config, model, optimizer, schedule = build_variant(args, variant)
        config = variant_config if config is None else config
        states[variant] = {"model": model, "optimizer": optimizer, "schedule": schedule}
    assert config is not None
    from datamodule.transforms import AdaptiveTimeMask
    from espnet.nets.pytorch_backend.transformer.label_smoothing_loss import LabelSmoothingLoss

    mask_time = AdaptiveTimeMask(10, 25)
    smoothing = LabelSmoothingLoss(len(config["vocab"]), -1, 0.1, False)
    rows: list[dict[str, Any]] = []
    total_cycles = args.warmup_steps + args.measured_steps
    for cycle in range(total_cycles):
        for variant in variant_order(cycle):
            state = states[variant]
            row = run_step(
                args, config, state["model"], data, train, mask_time, smoothing,
                state["optimizer"], state["schedule"], cycle,
            )
            row["variant"] = variant
            row["cycle"] = cycle
            row["warmup"] = cycle < args.warmup_steps
            rows.append(row)
    measured_rows = [row for row in rows if not row["warmup"]]
    by_variant: dict[str, Any] = {}
    for variant in VARIANTS:
        variant_rows = [row for row in measured_rows if row["variant"] == variant]
        seconds = [row["seconds"] for row in variant_rows]
        half = max(1, len(seconds) // 2)
        first_half = statistics.median(seconds[:half])
        second_half = statistics.median(seconds[-half:])
        control = getattr(states[variant]["model"], "activation_checkpoint", None)
        by_variant[variant] = {
            **summarize_steps(variant_rows),
            "loss_first": variant_rows[0]["loss"],
            "loss_last": variant_rows[-1]["loss"],
            "thermal_second_over_first_half": round(second_half / first_half, 4),
            "forward_current_gb_median": round(statistics.median(row["forward_current_gb"] for row in variant_rows), 6),
            "finite_gradients": finite_gradient_report(states[variant]["model"]),
            "checkpoint_regions": 0 if control is None else control.regions,
            "checkpoint_forward_calls": 0 if control is None else control.wrapped_calls,
        }
    by_cycle: dict[int, dict[str, dict[str, Any]]] = {}
    for row in measured_rows:
        by_cycle.setdefault(int(row["cycle"]), {})[row["variant"]] = row
    fused_ratios = []
    checkpoint_costs = []
    for rows_in_cycle in by_cycle.values():
        if all(variant in rows_in_cycle for variant in VARIANTS):
            fused_ratios.append(rows_in_cycle["baseline"]["seconds"] / rows_in_cycle["fused"]["seconds"])
            checkpoint_costs.append(rows_in_cycle["checkpoint"]["seconds"] / rows_in_cycle["baseline"]["seconds"])
    return {
        "artifact": "grid-lowlabel-perf-paired-worker-v1",
        "torch": torch.__version__,
        "shape": shape_record(args, config),
        "method": "one process, variants interleaved every step, rotating order",
        "warmup_cycles": args.warmup_steps,
        "measured_cycles": args.measured_steps,
        "variant_order": [variant_order(index) for index in range(total_cycles)],
        "steps": rows,
        "variants": by_variant,
        "pair_ratios": {
            "fused_speedup_by_cycle": [round(value, 6) for value in fused_ratios],
            "fused_speedup_median": round(statistics.median(fused_ratios), 4),
            "fused_speedup_mean": round(statistics.mean(fused_ratios), 4),
            "checkpoint_cost_by_cycle": [round(value, 6) for value in checkpoint_costs],
            "checkpoint_cost_median": round(statistics.median(checkpoint_costs), 4),
            "checkpoint_cost_mean": round(statistics.mean(checkpoint_costs), 4),
        },
    }


def clone_inputs(video, lengths, labels, targets):
    return video.clone(), lengths.clone(), [list(label) for label in labels], None if targets is None else targets.clone()


def capture_grads(model) -> dict[str, torch.Tensor]:
    return {
        name: param.grad.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }


def compare_grads(reference: dict[str, torch.Tensor], other: dict[str, torch.Tensor]) -> dict[str, Any]:
    names = sorted(set(reference) | set(other))
    missing = [name for name in names if name not in reference or name not in other]
    diffs: list[tuple[str, float, float]] = []
    for name in names:
        if name in reference and name in other:
            diff = float((reference[name] - other[name]).abs().max())
            scale = float(reference[name].abs().max())
            diffs.append((name, diff, scale))
    max_name, max_diff, max_scale = max(diffs, key=lambda item: item[1])
    relative = None if max_scale == 0.0 else max_diff / max_scale
    return {
        "gradient_tensors_compared": len(diffs),
        "gradient_missing": missing,
        "gradient_max_abs_diff": max_diff,
        "gradient_max_abs_diff_tensor": max_name,
        "gradient_reference_max_abs": max_scale,
        "gradient_max_relative_diff": relative,
        "gradient_tensors_over_zero": sum(1 for _name, diff, _scale in diffs if diff != 0.0),
        "gradient_tensors_over_1e-6": sum(1 for _name, diff, _scale in diffs if diff > 1e-6),
    }


def run_parity(args: argparse.Namespace) -> dict[str, Any]:
    config0, model0, data, train, mask_time, smoothing, _optimizer, _schedule = build_training(args, False)
    video, lengths, labels, targets = make_batch(args, data, train, config0, mask_time, 0)
    del model0
    runs: list[dict[str, Any]] = []
    for label, checkpointing in (("plain_reference", False), ("plain_repeat", False), ("checkpoint", True)):
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        config, model = lowlabel.build(args.auto_avsr, args.size, args.recipe, args.units, False)
        if checkpointing:
            model.activation_checkpoint = lowlabel.ActivationCheckpoint(model.encoder, enabled=True, frontend=model.frontend)
        model.to(args.device).train()
        step_video, step_lengths, step_labels, step_targets = clone_inputs(video, lengths, labels, targets)
        torch.manual_seed(args.seed + 20_000)
        random.seed(args.seed + 20_000)
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device != "cpu"):
            loss, _parts = lowlabel.losses(
                model, config, step_video.to(args.device), step_lengths, step_labels, step_targets, smoothing
            )
        loss.backward()
        device_sync(args.device)
        control = getattr(model, "activation_checkpoint", None)
        runs.append({
            "label": label,
            "checkpointing": checkpointing,
            "loss": float(loss.detach().cpu()),
            "grads": capture_grads(model),
            "checkpoint_regions": 0 if control is None else control.regions,
            "checkpoint_forward_calls": 0 if control is None else control.wrapped_calls,
        })
        del model
        if args.device == "mps":
            torch.mps.empty_cache()
    by_label = {str(run["label"]): run for run in runs}
    reference = by_label["plain_reference"]
    repeat = by_label["plain_repeat"]
    checked = by_label["checkpoint"]
    reference_grads = cast(dict[str, torch.Tensor], reference["grads"])
    repeat_comparison = compare_grads(reference_grads, cast(dict[str, torch.Tensor], repeat["grads"]))
    checkpoint_comparison = compare_grads(reference_grads, cast(dict[str, torch.Tensor], checked["grads"]))
    return {
        "artifact": "grid-lowlabel-checkpoint-parity-v2",
        "torch": torch.__version__,
        "shape": shape_record(args, config0),
        "loss_plain_reference": reference["loss"],
        "loss_plain_repeat": repeat["loss"],
        "loss_checkpoint": checked["loss"],
        "loss_plain_repeat_abs_diff": abs(float(reference["loss"]) - float(repeat["loss"])),
        "loss_checkpoint_abs_diff": abs(float(reference["loss"]) - float(checked["loss"])),
        "plain_repeat": repeat_comparison,
        "checkpoint": checkpoint_comparison,
        "checkpoint_regions": checked["checkpoint_regions"],
        "checkpoint_forward_calls": checked["checkpoint_forward_calls"],
    }

def aggregate(memory_results: list[dict[str, Any]], continuous: dict[str, Any], paired: dict[str, Any], parity: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    memory_variants = {result["variant"]: result for result in memory_results}
    memory_summary: dict[str, Any] = {}
    for variant, result in memory_variants.items():
        memory_summary[variant] = {
            "peak_driver_delta_gb": result["memory"]["peak_driver_delta_gb"],
            "peak_current_delta_gb": result["memory"]["peak_current_delta_gb"],
            "peak_forward_driver_delta_gb": result["memory"]["peak_forward_driver_delta_gb"],
            "peak_backward_driver_delta_gb": result["memory"]["peak_backward_driver_delta_gb"],
            "peak_forward_current_delta_gb": result["memory"]["peak_forward_current_delta_gb"],
            "peak_backward_current_delta_gb": result["memory"]["peak_backward_current_delta_gb"],
            "checkpoint_regions": result["checkpoint_regions"],
            "checkpoint_forward_calls": result["checkpoint_forward_calls"],
        }
    baseline_driver = memory_summary["baseline"]["peak_driver_delta_gb"]
    checkpoint_driver = memory_summary["checkpoint"]["peak_driver_delta_gb"]
    baseline_forward_current = memory_summary["baseline"]["peak_forward_current_delta_gb"]
    checkpoint_forward_current = memory_summary["checkpoint"]["peak_forward_current_delta_gb"]
    continuous_rows = [row for row in continuous["steps"] if not row["warmup"]]
    late_count = max(3, len(continuous_rows) // 3)
    late_rows = continuous_rows[-late_count:]
    continuous_seconds = [row["seconds"] for row in continuous_rows]
    continuous_half = max(1, len(continuous_seconds) // 2)
    continuous_first_half = statistics.median(continuous_seconds[:continuous_half])
    continuous_second_half = statistics.median(continuous_seconds[-continuous_half:])
    continuous_summary = {
        "all_measured": continuous["measured"],
        "late_window": summarize_steps(late_rows),
        "late_window_steps": len(late_rows),
        "thermal_second_over_first_half": round(continuous_second_half / continuous_first_half, 4),
        "loss_first": continuous["loss"]["first"],
        "loss_last": continuous["loss"]["last"],
        "finite_gradients": continuous["finite_gradients"],
        "steps": continuous["steps"],
        "memory": continuous["memory"],
    }
    fused_cycle_ratios = paired["pair_ratios"]["fused_speedup_by_cycle"]
    checkpoint_cycle_ratios = paired["pair_ratios"]["checkpoint_cost_by_cycle"]

    def ratio_stats(values: list[float]) -> dict[str, float]:
        return {
            "median": round(statistics.median(values), 4),
            "mean": round(statistics.mean(values), 4),
            "stdev": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
            "sem": round(statistics.stdev(values) / (len(values) ** 0.5), 4) if len(values) > 1 else 0.0,
        }

    comparisons = {
        "fused_speedup_paired": ratio_stats(fused_cycle_ratios),
        "checkpoint_step_cost_paired": ratio_stats(checkpoint_cycle_ratios),
        "checkpoint_driver_memory_reduction": round(1 - checkpoint_driver / baseline_driver, 4) if baseline_driver else None,
        "checkpoint_forward_live_memory_reduction": round(1 - checkpoint_forward_current / baseline_forward_current, 4) if baseline_forward_current else None,
    }
    return {
        "artifact": "grid-lowlabel-perf-v2",
        "torch": paired["torch"],
        "shape": paired["shape"],
        "throughput_method": paired["method"] + "; each timed step includes data loading, forward, backward, gradient clipping and optimizer step",
        "memory_method": "one fresh process per variant",
        "warmup_cycles": paired["warmup_cycles"],
        "measured_cycles": paired["measured_cycles"],
        "baseline": continuous_summary,
        "paired_baseline": paired["variants"]["baseline"],
        "fused": paired["variants"]["fused"],
        "checkpoint": paired["variants"]["checkpoint"],
        "memory": memory_summary,
        "comparisons": comparisons,
        "paired": paired,
        "checkpoint_parity": parity,
        "clip_foreach": clip_foreach_probe(args.device),
    }


def shared_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--auto-avsr", required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--size", choices=lowlabel.SIZES, default="small")
    parser.add_argument("--recipe", choices=lowlabel.RECIPES, default="fixed")
    parser.add_argument("--units", choices=("chars", "phones"), default="chars")
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--measured-steps", type=int, default=9)
    parser.add_argument("--memory-steps", type=int, default=2)
    parser.add_argument("--baseline-steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--variant", choices=VARIANTS, default="baseline")
    return parser


def child_command(
    args: argparse.Namespace,
    variant: str | None,
    output: Path,
    mode: str,
    measured_steps: int | None = None,
) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--data", str(args.data),
        "--auto-avsr", str(args.auto_avsr),
        "--json-out", str(output),
        "--size", args.size,
        "--recipe", args.recipe,
        "--units", args.units,
        "--warmup-steps", str(args.warmup_steps),
        "--measured-steps", str(measured_steps if measured_steps is not None else args.measured_steps),
        "--memory-steps", str(args.memory_steps),
        "--baseline-steps", str(args.baseline_steps),
        "--lr", str(args.lr),
        "--seed", str(args.seed),
        "--device", args.device,
    ]
    if mode == "parity":
        command.append("--parity")
    elif mode == "paired":
        command.append("--paired")
    else:
        command += ["--worker", "--variant", variant or "baseline"]
    return command


def run_parent(args: argparse.Namespace) -> dict[str, Any]:
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    stem = args.json_out.with_suffix("")
    memory_results = []
    for variant in VARIANTS:
        output = Path(f"{stem}.memory.{variant}.json")
        subprocess.run(child_command(args, variant, output, "worker", args.memory_steps), check=True)
        memory_results.append(json.loads(output.read_text(encoding="utf-8")))
    continuous_output = Path(f"{stem}.baseline-continuous.json")
    subprocess.run(child_command(args, "baseline", continuous_output, "worker", args.baseline_steps), check=True)
    continuous = json.loads(continuous_output.read_text(encoding="utf-8"))
    paired_output = Path(f"{stem}.paired.json")
    subprocess.run(child_command(args, None, paired_output, "paired"), check=True)
    paired = json.loads(paired_output.read_text(encoding="utf-8"))
    parity_output = Path(f"{stem}.parity.json")
    subprocess.run(child_command(args, None, parity_output, "parity"), check=True)
    parity = json.loads(parity_output.read_text(encoding="utf-8"))
    return aggregate(memory_results, continuous, paired, parity, args)


def main() -> None:
    args = shared_parser().parse_args()
    if args.parity:
        result = run_parity(args)
    elif args.paired:
        result = run_paired_worker(args)
    elif args.worker:
        result = run_worker(args)
    else:
        result = run_parent(args)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(args.json_out), "artifact": result["artifact"]}))


if __name__ == "__main__":
    main()
