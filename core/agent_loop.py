"""Custom Thought -> Code -> Observation agentic orchestrator.

Implements the core reasoning loop from scratch without third-party agent
frameworks, enforcing hard iteration, token, and wall-clock budgets while
recording complete per-step provenance in :class:`core.schemas.SolutionOutput`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from core.code_extractor import extract_code
from core.llm_client import LLMClient, LLMClientError
from core.schemas import SolutionOutput, StepMetrics
from sandbox.executor import SandboxExecutor


@dataclass
class AgentBudget:
    """Execution limits enforced by the agent orchestrator."""

    max_iterations: int
    max_input_tokens: int
    max_output_tokens: int
    timeout_seconds: float
    max_tokens_per_step: Optional[int] = None


class AgentOrchestrator:
    """Executes an autonomous Thought -> Code -> Observation loop until solved or budgeted out."""

    def __init__(
        self,
        llm_client: LLMClient,
        sandbox: SandboxExecutor,
        budget: AgentBudget,
    ) -> None:
        self.llm_client = llm_client
        self.sandbox = sandbox
        self.budget = budget

    def run(
        self,
        task_id: str,
        benchmark: str,
        system_prompt: str,
        user_prompt: str,
    ) -> SolutionOutput:
        """Run the autonomous agent loop for a single task and produce :class:`SolutionOutput`.

        Args:
            task_id: Unique task identifier (MBPP numeric ID as string or SWE-bench instance_id).
            benchmark: Benchmark label (``"mbpp"`` or ``"swebench"``).
            system_prompt: Complete system prompt including dynamic sandbox/MCP manual.
            user_prompt: Initial task prompt describing the problem to solve.

        Returns:
            A populated :class:`SolutionOutput` ready to be written to ``solution.json``.
        """
        start_wall = time.monotonic()
        deadline = start_wall + self.budget.timeout_seconds

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        steps: List[StepMetrics] = []
        total_input_tokens = 0
        total_output_tokens = 0
        total_requests = 0
        final_solution: Optional[str] = None
        failure_reason: Optional[str] = None

        for step_num in range(1, self.budget.max_iterations + 1):
            if time.monotonic() >= deadline:
                failure_reason = (
                    f"Wall-clock timeout reached ({self.budget.timeout_seconds}s) "
                    f"before step {step_num}."
                )
                break

            remaining_output_budget = self.budget.max_output_tokens - total_output_tokens
            if remaining_output_budget <= 0:
                failure_reason = (
                    f"Output token budget exhausted ({total_output_tokens}/{self.budget.max_output_tokens})."
                )
                break

            if total_input_tokens >= self.budget.max_input_tokens:
                failure_reason = (
                    f"Input token budget exhausted ({total_input_tokens}/{self.budget.max_input_tokens})."
                )
                break

            step_max_tokens = remaining_output_budget
            if self.budget.max_tokens_per_step is not None:
                step_max_tokens = min(step_max_tokens, self.budget.max_tokens_per_step)

            try:
                llm_resp = self.llm_client.generate(
                    messages=messages,
                    max_tokens=step_max_tokens,
                )
            except LLMClientError as exc:
                failure_reason = f"LLM API failure on step {step_num}: {exc}"
                break

            total_requests += 1 + llm_resp.retries
            total_input_tokens += llm_resp.input_tokens
            total_output_tokens += llm_resp.output_tokens

            # Check whether this response pushed cumulative token usage past hard limits
            if total_input_tokens > self.budget.max_input_tokens:
                steps.append(
                    StepMetrics(
                        step=step_num,
                        input_tokens=llm_resp.input_tokens,
                        output_tokens=llm_resp.output_tokens,
                        request_time_ms=llm_resp.request_time_ms,
                        api_url=llm_resp.api_url,
                        model_name=llm_resp.model_name,
                        llm_output=llm_resp.content,
                        sandbox_input="",
                        sandbox_output="[aborted] Cumulative input token limit exceeded.",
                        retries=llm_resp.retries,
                    )
                )
                failure_reason = (
                    f"Exceeded max_input_tokens ({total_input_tokens} > {self.budget.max_input_tokens})."
                )
                break

            if total_output_tokens > self.budget.max_output_tokens:
                steps.append(
                    StepMetrics(
                        step=step_num,
                        input_tokens=llm_resp.input_tokens,
                        output_tokens=llm_resp.output_tokens,
                        request_time_ms=llm_resp.request_time_ms,
                        api_url=llm_resp.api_url,
                        model_name=llm_resp.model_name,
                        llm_output=llm_resp.content,
                        sandbox_input="",
                        sandbox_output="[aborted] Cumulative output token limit exceeded.",
                        retries=llm_resp.retries,
                    )
                )
                failure_reason = (
                    f"Exceeded max_output_tokens ({total_output_tokens} > {self.budget.max_output_tokens})."
                )
                break

            extraction = extract_code(llm_resp.content)
            messages.append({"role": "assistant", "content": llm_resp.content})

            if not extraction.is_valid or not extraction.code:
                observation = (
                    f"Observation:\n[extraction_error] {extraction.warning}\n"
                    "Please respond with a concise Thought followed by a single ```python ... ``` "
                    "code block ending with <end_code>."
                )
                steps.append(
                    StepMetrics(
                        step=step_num,
                        input_tokens=llm_resp.input_tokens,
                        output_tokens=llm_resp.output_tokens,
                        request_time_ms=llm_resp.request_time_ms,
                        api_url=llm_resp.api_url,
                        model_name=llm_resp.model_name,
                        llm_output=llm_resp.content,
                        sandbox_input="",
                        sandbox_output=observation,
                        retries=llm_resp.retries,
                    )
                )
                messages.append({"role": "user", "content": observation})
                continue

            exec_result = self.sandbox.run(extraction.code)
            raw_obs = exec_result.to_observation()
            if extraction.warning:
                raw_obs = f"[format_warning] {extraction.warning}\n{raw_obs}"

            observation = f"Observation:\n{raw_obs}"
            steps.append(
                StepMetrics(
                    step=step_num,
                    input_tokens=llm_resp.input_tokens,
                    output_tokens=llm_resp.output_tokens,
                    request_time_ms=llm_resp.request_time_ms,
                    api_url=llm_resp.api_url,
                    model_name=llm_resp.model_name,
                    llm_output=llm_resp.content,
                    sandbox_input=extraction.code,
                    sandbox_output=raw_obs,
                    retries=llm_resp.retries,
                )
            )

            if exec_result.is_final:
                final_solution = exec_result.final_answer
                break

            messages.append({"role": "user", "content": observation})
        else:
            failure_reason = (
                f"Reached maximum iterations ({self.budget.max_iterations}) without calling final_answer()."
            )

        elapsed_seconds = round(time.monotonic() - start_wall, 3)
        succeeded = final_solution is not None

        return SolutionOutput(
            task_id=task_id,
            benchmark=benchmark,
            success=succeeded,
            solution=final_solution if final_solution is not None else "",
            iterations=len(steps),
            total_requests=total_requests,
            total_input_tokens=total_input_tokens,
            total_output_tokens=total_output_tokens,
            total_time_seconds=elapsed_seconds,
            steps=steps,
            system_prompt=system_prompt,
            error=None if succeeded else (failure_reason or "Agent failed to solve the task."),
        )
