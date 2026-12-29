"""Measure fused AdamW on the parameter sets built by lowlabel.py and ssl_raven.py.

usage: python perf_optim.py --auto-avsr DIR --json-out OUT
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

import lowlabel

SITES = ("lowlabel", "ssl-raven")
OPTIMIZERS = ("unfused", "fused")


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


def optimizer_order(round_index: int) -> list[str]:
    return list(OPTIMIZERS if round_index % 2 == 0 else reversed(OPTIMIZERS))


def optimizer_config(site: str) -> dict[str, Any]:
    if site == "lowlabel":
        return {"lr": 2e-4, "weight_decay": 0.03, "betas": (0.9, 0.98)}
    return {"lr": 2e-4, "weight_decay": 0.04, "betas": (0.9, 0.999)}


def lowlabel_module(args: argparse.Namespace):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    _config, model = lowlabel.build(args.auto_avsr, args.lowlabel_size, args.lowlabel_recipe, "chars", False)
    return model.to(args.device)


def ssl_module(args: argparse.Namespace):
    if args.auto_avsr not in sys.path:
        sys.path.insert(0, args.auto_avsr)
    os.environ["COMILLA_SSL_CONFIG"] = json.dumps({
        "encoder_blocks": args.ssl_encoder_blocks,
        "predictor_dim": 512,
        "predictor_blocks": 2,
        "mask_prob": 0.2,
        "mask_length": 3,
        "ema_momentum": 0.999,
        "target_norm": "instance",
        "weight_decay": 0.04,
        "num_workers": 0,
    })
    import ssl_raven

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    module = ssl_raven.SSLModule(SimpleNamespace(lr=2e-4, exp_dir=None, exp_name="perf"))
    return module.to(args.device)


def parameter_set(args: argparse.Namespace) -> tuple[list[torch.nn.Parameter], dict[str, Any]]:
    if args.site == "lowlabel":
        module = lowlabel_module(args)
        shape = {"size": args.lowlabel_size, "recipe": args.lowlabel_recipe, "units": "chars"}
    else:
        module = ssl_module(args)
        shape = {"encoder_blocks": args.ssl_encoder_blocks, "predictor_dim": 512, "predictor_blocks": 2}
    params = [param for param in module.parameters() if param.requires_grad]
    return params, {
        **shape,
        "trainable_parameters": sum(param.numel() for param in params),
        "parameter_tensors": len(params),
    }


def fill_grads(params: list[torch.nn.Parameter], seed: int) -> None:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for param in params:
        noise = torch.randn(param.shape, generator=generator, dtype=torch.float32)
        param.grad = noise.to(device=param.device, dtype=param.dtype) * 1e-4


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    process_memory = memory_gb(args.device)
    params, shape = parameter_set(args)
    construction_memory = memory_gb(args.device)
    fill_grads(params, args.seed)
    fused = args.optimizer == "fused"
    optimizer = torch.optim.AdamW(params, fused=fused, **optimizer_config(args.site))
    optimizer_memory = memory_gb(args.device)
    rows: list[dict[str, Any]] = []
    total = args.warmup_steps + args.measured_steps
    for step in range(total):
        device_sync(args.device)
        started = time.perf_counter()
        optimizer.step()
        device_sync(args.device)
        rows.append({
            "step": step,
            "warmup": step < args.warmup_steps,
            "seconds": round(time.perf_counter() - started, 6),
        })
    measured = rows[args.warmup_steps :]
    times = [row["seconds"] for row in measured]
    return {
        "artifact": "adamw-perf-worker-v1",
        "site": args.site,
        "optimizer": args.optimizer,
        "torch": torch.__version__,
        "device": args.device,
        "shape": shape,
        "warmup_steps": args.warmup_steps,
        "measured_steps": args.measured_steps,
        "steps": rows,
        "measured": {
            "seconds_median": round(statistics.median(times), 6),
            "seconds_mean": round(statistics.mean(times), 6),
            "seconds_min": round(min(times), 6),
            "seconds_max": round(max(times), 6),
        },
        "memory": {
            "process_start": process_memory,
            "after_construction": construction_memory,
            "after_optimizer_creation": optimizer_memory,
            "end": memory_gb(args.device),
        },
    }


def run_paired_worker(args: argparse.Namespace) -> dict[str, Any]:
    params, shape = parameter_set(args)
    fill_grads(params, args.seed)
    optimizers = {
        name: torch.optim.AdamW(params, fused=name == "fused", **optimizer_config(args.site))
        for name in OPTIMIZERS
    }
    rows = []
    total = args.warmup_steps + args.measured_steps
    for cycle in range(total):
        for name in optimizer_order(cycle):
            device_sync(args.device)
            started = time.perf_counter()
            optimizers[name].step()
            device_sync(args.device)
            rows.append({
                "cycle": cycle,
                "optimizer": name,
                "warmup": cycle < args.warmup_steps,
                "seconds": round(time.perf_counter() - started, 6),
            })
    measured = [row for row in rows if not row["warmup"]]
    by_optimizer: dict[str, Any] = {}
    for name in OPTIMIZERS:
        times = [float(row["seconds"]) for row in measured if row["optimizer"] == name]
        half = max(1, len(times) // 2)
        first_half = statistics.median(times[:half])
        second_half = statistics.median(times[-half:])
        by_optimizer[name] = {
            "steps": len(times),
            "seconds_median": round(statistics.median(times), 6),
            "seconds_mean": round(statistics.mean(times), 6),
            "seconds_min": round(min(times), 6),
            "seconds_max": round(max(times), 6),
            "thermal_second_over_first_half": round(second_half / first_half, 4),
        }
    ratios: list[float] = []
    for cycle in range(args.warmup_steps, total):
        pair = {row["optimizer"]: row for row in measured if row["cycle"] == cycle}
        if all(name in pair for name in OPTIMIZERS):
            ratios.append(float(pair["unfused"]["seconds"]) / float(pair["fused"]["seconds"]))
    return {
        "artifact": "adamw-perf-paired-worker-v1",
        "site": args.site,
        "torch": torch.__version__,
        "device": args.device,
        "shape": shape,
        "method": "one process, fused and unfused optimizers interleaved every step on the same parameters",
        "warmup_cycles": args.warmup_steps,
        "measured_cycles": args.measured_steps,
        "steps": rows,
        "optimizers": by_optimizer,
        "pair_ratios": {
            "speedup_by_cycle": [round(value, 6) for value in ratios],
            "speedup_median": round(statistics.median(ratios), 4),
            "speedup_mean": round(statistics.mean(ratios), 4),
        },
    }


def aggregate(memory_results: list[dict[str, Any]], paired_results: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    out_sites: dict[str, Any] = {}
    memory_by_site = {site: {} for site in SITES}
    for result in memory_results:
        memory_by_site[result["site"]][result["optimizer"]] = result
    for paired in paired_results:
        site = paired["site"]
        speedup = paired["pair_ratios"]["speedup_median"]
        unfused = paired["optimizers"]["unfused"]["seconds_median"]
        fused = paired["optimizers"]["fused"]["seconds_median"]
        memory = memory_by_site.get(site, {})
        ratios = paired["pair_ratios"]["speedup_by_cycle"]
        out_sites[site] = {
            "shape": paired["shape"],
            "unfused": paired["optimizers"]["unfused"],
            "fused": paired["optimizers"]["fused"],
            "speedup": speedup,
            "speedup_mean": paired["pair_ratios"]["speedup_mean"],
            "speedup_stdev": round(statistics.stdev(ratios), 4) if len(ratios) > 1 else 0.0,
            "speedup_sem": round(statistics.stdev(ratios) / (len(ratios) ** 0.5), 4) if len(ratios) > 1 else 0.0,
            "speedup_by_cycle": ratios,
            "saved_ms_per_step": round((unfused - fused) * 1000, 4),
            "memory_end_driver_gb": {
                name: round(memory[name]["memory"]["end"]["driver_gb"], 6)
                for name in OPTIMIZERS if name in memory
            },
            "memory_end_current_gb": {
                name: round(memory[name]["memory"]["end"]["current_gb"], 6)
                for name in OPTIMIZERS if name in memory
            },
        }
    return {
        "artifact": "adamw-perf-v2",
        "torch": paired_results[0]["torch"],
        "device": args.device,
        "method": paired_results[0]["method"],
        "warmup_cycles": args.warmup_steps,
        "measured_cycles": args.measured_steps,
        "sites": out_sites,
        "paired": {result["site"]: result for result in paired_results},
    }


def parser() -> argparse.ArgumentParser:
    parse = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parse.add_argument("--auto-avsr", required=True)
    parse.add_argument("--json-out", type=Path, required=True)
    parse.add_argument("--rounds", type=int, default=2)
    parse.add_argument("--warmup-steps", type=int, default=3)
    parse.add_argument("--measured-steps", type=int, default=15)
    parse.add_argument("--seed", type=int, default=0)
    parse.add_argument("--device", default="mps")
    parse.add_argument("--lowlabel-size", choices=lowlabel.SIZES, default="small")
    parse.add_argument("--lowlabel-recipe", choices=lowlabel.RECIPES, default="fixed")
    parse.add_argument("--ssl-encoder-blocks", type=int, default=12)
    parse.add_argument("--worker", action="store_true")
    parse.add_argument("--paired", action="store_true")
    parse.add_argument("--site", choices=SITES, default="lowlabel")
    parse.add_argument("--optimizer", choices=OPTIMIZERS, default="unfused")
    return parse


def child_command(args: argparse.Namespace, site: str, optimizer: str | None, output: Path, paired: bool) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--auto-avsr", str(args.auto_avsr),
        "--json-out", str(output),
        "--rounds", str(args.rounds),
        "--warmup-steps", str(args.warmup_steps),
        "--measured-steps", str(args.measured_steps),
        "--seed", str(args.seed),
        "--device", args.device,
        "--lowlabel-size", args.lowlabel_size,
        "--lowlabel-recipe", args.lowlabel_recipe,
        "--ssl-encoder-blocks", str(args.ssl_encoder_blocks),
        "--site", site,
    ]
    if paired:
        command.append("--paired")
    else:
        command += ["--worker", "--optimizer", optimizer or "unfused"]
    return command


def run_parent(args: argparse.Namespace) -> dict[str, Any]:
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    stem = args.json_out.with_suffix("")
    memory_results = []
    for site in SITES:
        for optimizer in OPTIMIZERS:
            output = Path(f"{stem}.memory.{site}.{optimizer}.json")
            memory_args = argparse.Namespace(**vars(args))
            memory_args.warmup_steps = 1
            memory_args.measured_steps = 1
            subprocess.run(child_command(memory_args, site, optimizer, output, False), check=True)
            memory_results.append(json.loads(output.read_text(encoding="utf-8")))
    paired_results = []
    for site in SITES:
        output = Path(f"{stem}.paired.{site}.json")
        subprocess.run(child_command(args, site, None, output, True), check=True)
        paired_results.append(json.loads(output.read_text(encoding="utf-8")))
    return aggregate(memory_results, paired_results, args)


def main() -> None:
    args = parser().parse_args()
    if args.paired:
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
