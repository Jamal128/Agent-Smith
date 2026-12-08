# Agent Smith — SWE-bench Benchmark & Ablation Report

## 1. Setup

### Models & Providers Evaluated
To evaluate Agent Smith across diverse free-tier inference backends and architectural profiles (standard instruction-tuned vs. reasoning models), **5 models across 3 independent OpenAI-compatible providers** were benchmarked under identical sandbox configurations and hard SWE-bench resource limits (`max_iterations = 30`, `max_input_tokens = 300,000`, `max_output_tokens = 10,000`, `timeout = 900s`):

| Alias | Provider | API Model Identifier | Architecture / Profile |
| :--- | :--- | :--- | :--- |
| `openrouter-nemotron-3.5` | OpenRouter | `nvidia/nemotron-3.5-super-vl:free` | Fast instruction-tuned model without hidden reasoning tokens |
| `muse-ember-1.1` | OpenRouter | `meta/muse-ember-1.1:free` | Reasoning-capable model via OpenRouter free tier |
| `command-a-03-2025` | Cohere | `command-a-03-2025` | 256k-context enterprise model without hidden thinking overhead |
| `gemini-3.5-flash-lite` | Google AI Studio | `gemini-3.5-flash-lite` | Low-latency lightweight Flash-Lite model |
| `gemini-3.1-flash-lite` | Google AI Studio | `gemini-3.1-flash-lite` | Compact Flash-Lite variant evaluated on multi-step repo repair |

### Selected SWE-bench Tasks
All models were evaluated on the exact same **3 SWE-bench Verified instances**, chosen to test distinct repository navigation and patch-generation skills:

1. **`pydata__xarray-4629`**: Attribute merging bug in `xarray/core/merge.py` (`merge_attrs` returning a reference instead of a shallow copy `dict(variable_attrs[0])` under `combine_attrs="override"`). Tests precise symbol lookup and minimal one-line surgical patching.
2. **`sympy__sympy-14711`**: `Vector.__add__` in `sympy/physics/vector/vector.py` failing when adding `0` (`Vector(0)`) to a non-empty vector. Tests codebase search across a large symbolic math repository and edge-case handling.
3. **`sympy__sympy-13480`**: `coth.eval` in `sympy/functions/elementary/hyperbolic.py` raising `NameError: name 'cotm' is not defined` for certain symbolic arguments. Tests traceback/symbol localization and regression verification.

All backing `SolutionOutput` JSON traces are stored under `benchmark_results/<model_alias>/<task_id>.json`.

---

## 2. Results Table

### Full Per-Task Execution Matrix

| Model | Provider | Task | Pass | Iters | In Tokens | Out Tokens | Time (s) | Avg Latency (ms) | Retries | 1st File Step | Submit Gap |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `openrouter-nemotron-3.5` | OpenRouter | `pydata__xarray-4629` | **PASS** | 5 | 21,420 | 640 | 36.5 | 2,909.0 | 0 | 1 | 1 |
| `openrouter-nemotron-3.5` | OpenRouter | `sympy__sympy-14711` | **PASS** | 10 | 43,229 | 2,057 | 35.2 | 2,456.8 | 0 | 1 | 1 |
| `openrouter-nemotron-3.5` | OpenRouter | `sympy__sympy-13480` | **PASS** | 5 | 18,637 | 592 | 23.5 | 1,563.6 | 0 | 1 | 1 |
| `command-a-03-2025` | Cohere | `pydata__xarray-4629` | **PASS** | 12 | 111,899 | 925 | 71.0 | 3,997.1 | 0 | 1 | 1 |
| `command-a-03-2025` | Cohere | `sympy__sympy-14711` | **PASS** | 4 | 17,159 | 494 | 26.6 | 4,453.6 | 0 | 1 | 1 |
| `command-a-03-2025` | Cohere | `sympy__sympy-13480` | **PASS** | 6 | 23,199 | 474 | 28.7 | 2,200.9 | 0 | 2 | 1 |
| `gemini-3.5-flash-lite` | Google AI Studio | `pydata__xarray-4629` | **PASS** | 8 | 72,088 | 1,126 | 220.6 | 23,651.7 | 6 | 2 | 3 |
| `gemini-3.5-flash-lite` | Google AI Studio | `sympy__sympy-14711` | **PASS** | 13 | 90,933 | 1,813 | 190.5 | 13,114.9 | 4 | 1 | - |
| `gemini-3.5-flash-lite` | Google AI Studio | `sympy__sympy-13480` | **PASS** | 9 | 40,360 | 1,366 | 377.1 | 40,134.1 | 11 | 2 | 2 |
| `muse-ember-1.1` | OpenRouter | `pydata__xarray-4629` | **PASS** | 12 | 144,705 | 6,358 | 58.2 | 2,362.2 | 0 | 2 | 1 |
| `muse-ember-1.1` | OpenRouter | `sympy__sympy-14711` | **FAIL** | 11 | 137,355 | 10,000 | 39.0 | 2,852.8 | 11 | - | - |
| `muse-ember-1.1` | OpenRouter | `sympy__sympy-13480` | **PASS** | 6 | 29,490 | 1,112 | 22.1 | 1,113.7 | 0 | 2 | 3 |
| `gemini-3.1-flash-lite` | Google AI Studio | `pydata__xarray-4629` | **PASS** | 13 | 61,638 | 1,593 | 86.7 | 4,097.0 | 4 | 2 | - |
| `gemini-3.1-flash-lite` | Google AI Studio | `sympy__sympy-14711` | **FAIL** | 24 | 304,299 | 4,115 | 117.7 | 4,580.1 | 7 | - | - |
| `gemini-3.1-flash-lite` | Google AI Studio | `sympy__sympy-13480` | **PASS** | 15 | 52,250 | 1,398 | 120.4 | 7,735.8 | 5 | 2 | - |

### Aggregated Model Ranking (Across 3 Tasks)

| Rank | Model | Provider | Solve Rate | Avg Iters | Total In Tokens | Total Out Tokens | Avg Time (s) | Total Retries |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `openrouter-nemotron-3.5` | OpenRouter | **3/3 (100%)** | **6.7** | **83,286** | 3,289 | **31.7s** | **0** |
| 2 | `command-a-03-2025` | Cohere | **3/3 (100%)** | 7.3 | 152,257 | **1,893** | 42.1s | **0** |
| 3 | `gemini-3.5-flash-lite` | Google AI Studio | **3/3 (100%)** | 10.0 | 203,381 | 4,305 | 262.7s | 21 |
| 4 | `muse-ember-1.1` | OpenRouter | 2/3 (66.7%) | 9.7 | 311,550 | 17,470 | 39.8s | 11 |
| 5 | `gemini-3.1-flash-lite` | Google AI Studio | 2/3 (66.7%) | 17.3 | 418,187 | 7,106 | 108.3s | 16 |

### Failure Root-Cause Analysis
* **`muse-ember-1.1` on `sympy__sympy-14711` (`Output token budget exhausted (10000/10000)`):** Although visible `llm_output` blocks were concise (e.g., empty visible text on step 11 with `output_tokens: 115`), internal reasoning tokens are billed against `completion_tokens`. Over 11 iterations, hidden thinking tokens exhausted the hard 10,000-token output ceiling before a clean patch was finalized.
* **`gemini-3.1-flash-lite` on `sympy__sympy-14711` (`Exceeded max_input_tokens (304299 > 300000)`):** Rather than calling the pre-configured `run_tests()` MCP tool, the model repeatedly invoked `run_command("python bin/test sympy/physics/vector/test/test_vector.py")` across 24 steps. Accumulating 24 turns of full-file reads and verbose test output pushed cumulative prompt tokens past the 300,000-token cap.

---

## 3. Provider Reliability

| Provider | Models Tested | Total Runs | Total Requests | Avg Request Latency | Total Retries | Retries / Request | Observed Availability & Throttling Behavior |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Cohere** | 1 | 3 | 22 | **3,550.5 ms** | **0** | **0.00** | 100% availability with zero HTTP 429/5xx errors across all 22 requests. |
| **OpenRouter** | 2 | 6 | 49 | **2,209.6 ms** | 11 | 0.22 | Fastest raw inference (`1.1s–2.9s`/step). `openrouter-nemotron-3.5` had 0 retries; `muse-ember-1.1` hit 11 transient rate limits on `sympy-14711`, all recovered via `LLMClient` key rotation and backoff. |
| **Google AI Studio** | 2 | 6 | 82 | 15,552.3 ms | 37 | 0.45 | Strict free-tier RPM/TPM windows caused 37 HTTP 429 retries across 82 requests. `LLMClient`'s `Retry-After`-aware exponential backoff recovered 100% of transient 429s without aborting, at the cost of higher wall-clock latency (`13s–40s` avg per step including backoff wait). |

---

## 4. Intermediary Metrics

Beyond binary Pass/Fail outcomes, two trajectory-level intermediary metrics were extracted from `StepMetrics` across all runs:

1. **Exploration Efficiency (`1st File Step`):** The agent iteration in which the model first reads, locates, or edits the exact repository file modified in the final ground-truth patch (`xarray/core/merge.py`, `sympy/physics/vector/vector.py`, or `sympy/functions/elementary/hyperbolic.py`). Lower is better (`1` = immediate localization on the very first turn).
2. **Submission Discipline (`Submit Gap`):** The number of extra steps elapsed between the first passing `run_tests()` call (`Exit code: 0`) and the final `final_answer(get_patch())` call (`-` indicates the agent submitted without running `run_tests()` or failed before passing). Lower is better (`1` = immediate `get_patch()` + `final_answer()` right after verification).

| Model | Avg `1st File Step` (Solved Runs) | Avg `Submit Gap` (Verified Runs) | Behavioral Interpretation |
| :--- | :---: | :---: | :--- |
| `openrouter-nemotron-3.5` | **1.00** (1, 1, 1) | **1.00** (1, 1, 1) | Located the exact buggy file on Step 1 in every task and submitted immediately on the step after `run_tests()` passed. |
| `command-a-03-2025` | **1.33** (1, 1, 2) | **1.00** (1, 1, 1) | Located target files within 1–2 steps and consistently verified with `run_tests()` before calling `final_answer()` on the next turn. |
| `gemini-3.5-flash-lite` | 1.67 (2, 1, 2) | 2.50 (3, -, 2) | Strong file localization (1–2 steps), but spent 1–2 redundant verification steps after tests already passed. |
| `muse-ember-1.1` | 2.00 (2, -, 2) | 2.00 (1, -, 3) | Consistent localization on solved tasks, though verbose reasoning inflated output tokens. |
| `gemini-3.1-flash-lite` | 2.00 (2, -, 2) | `-` (-, -, -) | Bypassed `run_tests()` in favor of ad-hoc `run_command` invocations, leading to redundant loops on `sympy-14711`. |

---

## 5. Ablation Study

### Hypothesis & Controlled Variable
To quantify the impact of **in-context few-shot trajectory examples** in the SWE-bench system prompt, `command-a-03-2025` (Cohere) was evaluated twice on the exact same 3 SWE-bench tasks with identical model parameters, sandbox configuration, and MCP tools:
* **Baseline (`with-examples`):** Includes the worked 4-step `Thought → Code → Observation` example demonstrating `search_function_or_class_definition_in_code` → `read_file` → `edit_file` + `run_tests()` → `final_answer(get_patch())`.
* **Ablation (`no-examples`):** Removes the worked example block (`--no-examples`), leaving only the declarative rules and dynamically generated MCP tool manual.

### Quantitative Comparison (`command-a-03-2025`)

| Task | Variant | Pass | Iters | Input Tokens | Output Tokens | Time (s) | `1st File Step` | `Submit Gap` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pydata__xarray-4629` | Baseline (`with-examples`) | PASS | 12 | 111,899 | 925 | 71.0 | 1 | 1 |
| `pydata__xarray-4629` | Ablation (`no-examples`) | PASS | 22 | 98,604 | 4,878 | 89.3 | 6 | - |
| `sympy__sympy-14711` | Baseline (`with-examples`) | PASS | 4 | 17,159 | 494 | 26.6 | 1 | 1 |
| `sympy__sympy-14711` | Ablation (`no-examples`) | PASS | 13 | 37,626 | 6,641 | 107.8 | 3 | - |
| `sympy__sympy-13480` | Baseline (`with-examples`) | PASS | 6 | 23,199 | 474 | 28.7 | 2 | 1 |
| `sympy__sympy-13480` | Ablation (`no-examples`) | PASS | 3 | 4,927 | 213 | 22.5 | 1 | - |
| **TOTAL / AVG** | **Baseline (`with-examples`)** | **3/3** | **22 (7.3 avg)** | **152,257** | **1,893 (631 avg)** | **126.3s (42.1s)** | **1.33** | **1.00** |
| **TOTAL / AVG** | **Ablation (`no-examples`)** | **3/3** | **38 (12.7 avg)** | **141,157** | **11,732 (3,911 avg)** | **219.6s (73.2s)** | **3.33** | **-** |

### Key Ablation Findings
1. **6.2× Output Token Reduction (`11,732` → `1,893` tokens):** Without the worked example demonstrating concise `Thought:` lines, the zero-shot variant generated verbose explanations and exploratory scripts, consuming **+519.8% more output tokens** (`6,641` tokens on `sympy__sympy-14711` alone—approaching the 10,000-token hard limit).
2. **+72.7% Fewer Iterations & Faster File Localization:** The worked example guided the agent to immediately call AST symbol search (`1st File Step` avg **1.33** vs. **3.33**). Without examples, `pydata__xarray-4629` required 6 steps just to locate `xarray/core/merge.py` and 22 steps overall (vs. 12).
3. **Tool-Usage Discipline (`run_tests()`):** In the zero-shot run, `Submit Gap` was `-` on all 3 tasks because the model skipped the standardized `run_tests()` MCP tool in favor of ad-hoc shell checks, whereas the baseline called `run_tests()` and submitted immediately on the next step (`Submit Gap = 1.00`) in every single task.

---

## 6. Conclusions

1. **Primary Production Models Selected:**
   * **`openrouter-nemotron-3.5` (`nvidia/nemotron-3.5-super-vl:free` on OpenRouter)** is selected as our primary default model across both MBPP and SWE-bench: it achieved **100% (3/3)** solve rate on SWE-bench with the lowest average wall-clock time (**31.7s**), lowest average iterations (**6.7**), lowest input token footprint (**27,762/task**), and **0 retries**.
   * **`command-a-03-2025` (Cohere)** is selected as our primary cross-provider fallback for SWE-bench: it also achieved **100% (3/3)** solve rate with **0 retries**, low latency (**3.55s/step**), and the lowest output token consumption (**631 tokens/task**).
   * **`gemini-3.5-flash-lite` (Google AI Studio)** is retained as a secondary fallback when OpenRouter/Cohere quotas are exhausted, as it achieved **100% (3/3)** solve rate despite higher free-tier rate-limit backoff latency.
2. **Models Excluded from Default Routing:**
   * **`muse-ember-1.1`** is excluded from strict token-budget pipelines because unexposed reasoning tokens exhausted the 10,000-token output cap on multi-step issues.
   * **`gemini-3.1-flash-lite`** is excluded from default SWE-bench routing because repetitive `run_command` test loops caused cumulative input tokens to exceed the 300,000-token limit.
3. **Architecture & Prompt Engineering Takeaways:**
   * Non-reasoning instruction-tuned models paired with a **single concise few-shot `Thought → Code → Observation` example** deliver dramatically better token efficiency, faster target-file localization, and higher verification discipline than either reasoning-heavy models or zero-shot prompts under hard cumulative token budgets.