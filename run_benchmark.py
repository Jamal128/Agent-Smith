"""Automated SWE-bench multi-model benchmark & ablation runner for Agent Smith.

Dumps target SWE-bench tasks via ``moulinette_eval``, runs a configurable set of
models across multiple providers plus an ablation run, stores all backing
``solution.json`` artifacts under ``benchmark_results/``, and prints ready-to-use
Markdown summary tables for ``BENCHMARK_REPORT.md``.
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent_swebench import run_swebench_agent
from core.models_config import load_models_config
from core.schemas import SolutionOutput

DEFAULT_TASKS = [
    "pydata__xarray-4629",
    "sympy__sympy-14711",
    "sympy__sympy-13480",
]

DEFAULT_MODELS = [
    "openrouter-nemotron-3.5",
    "gemini-3.5-flash-lite",
    "command-a-03-2025",
    "muse-ember-1.1",
    "gemini-3.1-flash-lite",

    ]

_DIFF_FILE_RE = re.compile(r"^\+\+\+\s+b/(.+)$", re.MULTILINE)


def ensure_task_dumped(task_id: str, tasks_dir: Path, moulinette_dir: Path) -> Path:
    """Dump a SWE-bench task via ``moulinette_eval`` if not already cached on disk."""
    tasks_dir.mkdir(parents=True, exist_ok=True)
    out_file = tasks_dir / f"{task_id}.json"
    if out_file.is_file():
        return out_file

    print(f"[dump] Fetching SWE-bench task '{task_id}'...")
    subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(moulinette_dir),
            "moulinette_eval",
            "dump",
            "swebench",
            "--task-id",
            task_id,
            "--output",
            str(out_file.resolve()),
        ],
        check=True,
    )
    return out_file


def extract_patched_files(diff_text: str) -> List[str]:
    """Return repository-relative file paths modified in a unified git diff."""
    return [m.group(1).strip() for m in _DIFF_FILE_RE.finditer(diff_text or "")]


def compute_intermediary_metrics(sol: SolutionOutput) -> Dict[str, Any]:
    """Compute exploration efficiency and submission discipline metrics from ``SolutionOutput``."""
    patched_files = extract_patched_files(sol.solution)
    first_target_touch: Optional[int] = None
    first_tests_pass_step: Optional[int] = None
    final_answer_step: Optional[int] = None

    for step in sol.steps:
        if first_target_touch is None and patched_files:
            if any(pf in step.sandbox_input or pf in step.sandbox_output for pf in patched_files):
                first_target_touch = step.step

        if (
            first_tests_pass_step is None
            and "run_tests" in step.sandbox_input
            and "Exit code: 0" in step.sandbox_output
        ):
            first_tests_pass_step = step.step

        if "final_answer" in step.sandbox_input and "[final_answer]" in step.sandbox_output:
            final_answer_step = step.step

    submission_gap: Optional[int] = None
    if first_tests_pass_step is not None and final_answer_step is not None:
        submission_gap = max(0, final_answer_step - first_tests_pass_step)

    avg_latency_ms = (
        round(sum(s.request_time_ms for s in sol.steps) / len(sol.steps), 1)
        if sol.steps
        else 0.0
    )
    total_retries = sum(s.retries for s in sol.steps)

    return {
        "patched_files": patched_files,
        "first_target_touch_step": first_target_touch,
        "first_tests_pass_step": first_tests_pass_step,
        "submission_discipline_gap": submission_gap,
        "avg_latency_ms": avg_latency_ms,
        "total_retries": total_retries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Agent Smith SWE-bench benchmark suite.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="List of model aliases from models_config.json (need >= 5 across >= 2 providers)",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=DEFAULT_TASKS,
        help="List of SWE-bench instance IDs (need >= 3)",
    )
    parser.add_argument(
        "--ablation-model",
        default="command-a-03-2025",
        help="Model alias used for the zero-shot (--no-examples) ablation comparison",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmark_results",
        help="Directory where backing solution.json files will be saved",
    )
    parser.add_argument("--moulinette-dir", default="moulinette", help="Path to moulinette folder")
    parser.add_argument("--env-file", default=".env", help="Path to .env file with API keys")
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    tasks_dir = out_root / "tasks"
    moulinette_dir = Path(args.moulinette_dir)
    models_cfg = load_models_config()

    task_files: Dict[str, Path] = {
        tid: ensure_task_dumped(tid, tasks_dir, moulinette_dir) for tid in args.tasks
    }

    records: List[Dict[str, Any]] = []

    # 1. Main model x task matrix
    for alias in args.models:
        spec = models_cfg.models[alias]
        for tid, tfile in task_files.items():
            sol_path = out_root / alias / f"{tid}.json"
            if sol_path.is_file():
                print(f"[skip] Loading existing {sol_path}")
                sol = SolutionOutput.model_validate_json(sol_path.read_text(encoding="utf-8"))
            else:
                print(f"\n[run] Model={alias} ({spec.provider}) | Task={tid}")
                try:
                    sol = run_swebench_agent(
                        task_file=tfile,
                        output_file=sol_path,
                        model_alias=alias,
                        enable_fallback=False,
                        env_file=args.env_file,
                        include_examples=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"[error] {alias} failed on {tid}: {exc}")
                    continue

            inter = compute_intermediary_metrics(sol)
            records.append(
                {
                    "variant": "baseline",
                    "alias": alias,
                    "provider": spec.provider,
                    "model_name": spec.model_name,
                    "task_id": tid,
                    "solution": sol,
                    **inter,
                }
            )

    # 2. Ablation run: same tasks & model, without few-shot reasoning examples
    abl_alias = args.ablation_model
    abl_spec = models_cfg.models[abl_alias]
    for tid, tfile in task_files.items():
        sol_path = out_root / f"{abl_alias}_no_examples" / f"{tid}.json"
        if sol_path.is_file():
            sol = SolutionOutput.model_validate_json(sol_path.read_text(encoding="utf-8"))
        else:
            print(f"\n[ablation] Model={abl_alias} (no-examples) | Task={tid}")
            try:
                sol = run_swebench_agent(
                    task_file=tfile,
                    output_file=sol_path,
                    model_alias=abl_alias,
                    enable_fallback=False,
                    env_file=args.env_file,
                    include_examples=False,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[error] Ablation {abl_alias} failed on {tid}: {exc}")
                continue

        inter = compute_intermediary_metrics(sol)
        records.append(
            {
                "variant": "ablation_no_examples",
                "alias": f"{abl_alias} (no-examples)",
                "provider": abl_spec.provider,
                "model_name": abl_spec.model_name,
                "task_id": tid,
                "solution": sol,
                **inter,
            }
        )

    # 3. Print summary tables
    print("\n" + "=" * 80)
    print("BENCHMARK SUMMARY TABLE")
    print("=" * 80)
    print(
        "| Model | Provider | Task | Pass | Iters | In Tokens | Out Tokens | Time (s) | "
        "Avg Latency (ms) | Retries | 1st File Step | Submit Gap |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in records:
        s: SolutionOutput = r["solution"]
        has_patch = bool(s.solution.strip())
        status = "PASS" if (s.success and has_patch) else "FAIL"
        print(
            f"| {r['alias']} | {r['provider']} | {r['task_id']} | {status} | "
            f"{s.iterations} | {s.total_input_tokens} | {s.total_output_tokens} | "
            f"{s.total_time_seconds:.1f} | {r['avg_latency_ms']} | {r['total_retries']} | "
            f"{r['first_target_touch_step'] or '-'} | "
            f"{r['submission_discipline_gap'] if r['submission_discipline_gap'] is not None else '-'} |"
        )


if __name__ == "__main__":
    main()
