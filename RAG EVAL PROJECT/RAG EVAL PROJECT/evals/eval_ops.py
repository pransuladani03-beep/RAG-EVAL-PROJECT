
"""
Operational evals, merged: LATENCY, COST, RELIABILITY.

These three answer the OPERATIONAL question -- can the RAG app run reliably,
quickly, and economically? -- as opposed to the quality/safety evals, which
judge whether the answers are good. None of the three needs a golden dataset or
an LLM judge: they are software + telemetry measurements.

The one change from the three standalone files: each eval now exposes a run_*()
that PRINTS its report (for reading live) AND RETURNS a flat dict of metrics.
run_ops() runs all three against one pipeline and returns a single operational
snapshot -- the operational slice of the snapshot that regression testing will
diff against a baseline. The measurement logic itself is unchanged.

Per-eval notes, preserved:

  LATENCY   -- non-deterministic, so we take a distribution and report
               percentiles (p95/p99 tail, not the misleading mean) against an
               SLO -- not against a ground truth. We measure end-to-end AND
               time-to-first-token (perceived, what a streaming UI feels like),
               decompose retrieval vs generation, discard warmup runs (cold
               start), and stay single-user (load testing is a separate job).

  COST      -- derived, not measured: cost = tokens x price. Near-deterministic
               (temp=0 -> stable token counts), so it is an honest OFFLINE
               metric for unit economics: "can I afford to turn this on for N
               users/day?" is answerable before launch. Providers cache the
               fixed system prompt, so the real bill often runs BELOW this
               estimate; we surface cached tokens so you can watch it happen.

  RELIABILITY -- can we serve requests without failing? success / error / retry
               rates, with an exponential-backoff retry wrapper. On an ideal
               single-laptop setup this reads ~100% success; the numbers only
               get meaningful under real concurrency and flaky external APIs.
"""



import math
import time
from dotenv import load_dotenv

from src.rag_pipeline import RagPipeline
from src.generator import generate, generate_stream, prompt, llm

load_dotenv()

# Compose prompt | llm before StrOutputParser() so AIMessage.usage_metadata is preserved.
measured_chain = prompt | llm

QUESTIONS = [
    "What is the difference between reference-based and reference-free evals?",
    "Explain what faithfulness measures in a RAG pipeline.",
    "How does the G-Eval metric assign a score?",
    "What is MMLU and why is contamination a problem?",
]


def percentile(values, p):
    """Return the p-th linear-interpolation percentile of non-NaN values."""
    clean = sorted(v for v in values if not math.isnan(v))
    if not clean:
        return float("nan")
    k = (len(clean) - 1) * (p / 100.0)
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return clean[int(k)]
    return clean[lo] * (hi - k) + clean[hi] * (k - lo)


def col_avg(rows, key):
    """Return the arithmetic mean of rows[i][key], or 0.0 when empty."""
    return sum(r[key] for r in rows) / len(rows) if rows else 0.0


def retrieve_context(pipeline, question):
    """Retrieve chunk texts for a question using the pipeline's retriever."""
    return [doc.page_content for doc in pipeline.retriever.invoke(question)]


# ============================================================
# LATENCY
# ============================================================
LAT_REPEATS = 5
LAT_WARMUP_RUNS = 2
LAT_MEASURE_TTFT = True
LAT_STAGE_LEVEL = True
SLO_P95_MS = 2000
SLO_TTFT_P95_MS = 1200


def lat_end_to_end(pipeline, question):
    """Run full pipeline invocation and return the answer."""
    return pipeline.invoke(question)["answer"]


def lat_stages(pipeline, question):
    """Measure retrieval and non-streaming generation latency in milliseconds."""
    t0 = time.perf_counter()
    context = retrieve_context(pipeline, question)
    t1 = time.perf_counter()
    answer = generate(question, context)
    t2 = time.perf_counter()
    return answer, {"retrieval": (t1 - t0) * 1000, "generation": (t2 - t1) * 1000}


def lat_stages_streaming(pipeline, question):
    """Measure retrieval, generation, and TTFT (query start to first visible token)."""
    t0 = time.perf_counter()
    context = retrieve_context(pipeline, question)
    t1 = time.perf_counter()

    first_token_t = None
    pieces = []
    for piece in generate_stream(question, context):
        if first_token_t is None:
            first_token_t = time.perf_counter()
        pieces.append(piece)
    t2 = time.perf_counter()

    ttft_ms = (first_token_t - t0) * 1000 if first_token_t else float("nan")
    return "".join(pieces), {
        "retrieval": (t1 - t0) * 1000,
        "generation": (t2 - t1) * 1000,
        "ttft": ttft_ms,
    }


def lat_benchmark(pipeline):
    """Run warmup and measured latency iterations across QUESTIONS."""
    print(f"[latency] warming up ({LAT_WARMUP_RUNS} runs, discarded)...")
    for i in range(LAT_WARMUP_RUNS):
        lat_end_to_end(pipeline, QUESTIONS[i % len(QUESTIONS)])

    total_ms, retrieval_ms, generation_ms, ttft_ms, answer_lengths = [], [], [], [], []
    print("[latency] measuring...")
    for question in QUESTIONS:
        for _ in range(LAT_REPEATS):
            start = time.perf_counter()
            if LAT_MEASURE_TTFT:
                answer, stage = lat_stages_streaming(pipeline, question)
                retrieval_ms.append(stage["retrieval"])
                generation_ms.append(stage["generation"])
                ttft_ms.append(stage["ttft"])
            elif LAT_STAGE_LEVEL:
                answer, stage = lat_stages(pipeline, question)
                retrieval_ms.append(stage["retrieval"])
                generation_ms.append(stage["generation"])
            else:
                answer = lat_end_to_end(pipeline, question)
            total_ms.append((time.perf_counter() - start) * 1000)
            answer_lengths.append(len(answer or ""))

    return {
        "total": total_ms,
        "retrieval": retrieval_ms,
        "generation": generation_ms,
        "ttft": ttft_ms,
        "answer_len": answer_lengths,
    }


def lat_summarize(samples):
    """Summarize latency samples into count, mean, percentiles, min, and max."""
    clean = [s for s in samples if not math.isnan(s)]
    if not clean:
        nan = float("nan")
        return {"n": 0, "mean": nan, "p50": nan, "p95": nan, "p99": nan, "min": nan, "max": nan}
    return {
        "n": len(clean),
        "mean": sum(clean) / len(clean),
        "p50": percentile(clean, 50),
        "p95": percentile(clean, 95),
        "p99": percentile(clean, 99),
        "min": min(clean),
        "max": max(clean),
    }


def lat_print_row(label, s):
    print(
        f"{label:<12} | n={s['n']:<3} "
        f"mean={s['mean']:7.1f}  p50={s['p50']:7.1f}  "
        f"p95={s['p95']:7.1f}  p99={s['p99']:7.1f}  "
        f"min={s['min']:7.1f}  max={s['max']:7.1f}"
    )


def lat_slo_line(label, p95, budget):
    verdict = "PASS" if p95 <= budget else "FAIL"
    print(f"SLO: {label:<22} p95 <= {budget:>5} ms  ->  p95 = {p95:7.0f} ms   [{verdict}]")


def lat_report(results):
    """Print the latency breakdown and SLO verdicts."""
    print("\n" + "=" * 78)
    print("LATENCY (milliseconds)")
    print("=" * 78)
    print(f"{'stage':<12} | {'samples':<5} {'mean':>11} {'p50':>11} {'p95':>11} {'p99':>11} {'min':>11} {'max':>11}")
    print("-" * 78)

    total = lat_summarize(results["total"])
    lat_print_row("end-to-end", total)
    if results["ttft"]:
        lat_print_row("ttft", lat_summarize(results["ttft"]))
    if results["retrieval"]:
        lat_print_row("retrieval", lat_summarize(results["retrieval"]))
        lat_print_row("generation", lat_summarize(results["generation"]))

    lengths = results["answer_len"]
    avg_len = sum(lengths) / len(lengths) if lengths else 0.0
    print("-" * 78)
    print(f"avg answer length: {avg_len:.0f} chars (latency scales with output length -- keep in mind when comparing configs)")
    print("=" * 78)
    lat_slo_line("full answer", total["p95"], SLO_P95_MS)
    if results["ttft"]:
        lat_slo_line("first token (perceived)", lat_summarize(results["ttft"])["p95"], SLO_TTFT_P95_MS)
    print("=" * 78)


def run_latency(pipeline, verbose=True):
    """Measure latency; print the report and return a flat metrics dict."""
    results = lat_benchmark(pipeline)
    if verbose:
        lat_report(results)

    total = lat_summarize(results["total"])
    lengths = results["answer_len"]
    metrics = {
        "e2e_mean_ms": total["mean"],
        "e2e_p50_ms": total["p50"],
        "e2e_p95_ms": total["p95"],
        "e2e_p99_ms": total["p99"],
        "avg_answer_len": sum(lengths) / len(lengths) if lengths else 0.0,
        "slo_e2e_pass": total["p95"] <= SLO_P95_MS,
    }
    if results["ttft"]:
        ttft = lat_summarize(results["ttft"])
        metrics["ttft_p95_ms"] = ttft["p95"]
        metrics["slo_ttft_pass"] = ttft["p95"] <= SLO_TTFT_P95_MS
    if results["retrieval"]:
        metrics["retrieval_p95_ms"] = lat_summarize(results["retrieval"])["p95"]
        metrics["generation_p95_ms"] = lat_summarize(results["generation"])["p95"]
    return metrics


# ============================================================
# COST
# ============================================================
COST_REPEATS = 3
PRICE_INPUT_PER_1M = 0.15
PRICE_CACHED_INPUT_PER_1M = 0.075
PRICE_OUTPUT_PER_1M = 0.60
QUERIES_PER_DAY = 2000
USD_TO_INR = 92.0
COST_BUDGET_PER_QUERY_USD = 0.0015


def cost_measure_tokens(pipeline, question):
    """Retrieve context, invoke prompt | llm, and extract token usage counts."""
    context_text = "\n\n".join(retrieve_context(pipeline, question))
    msg = measured_chain.invoke({"question": question, "context": context_text})
    usage = msg.usage_metadata or {}
    details = usage.get("input_token_details") or {}
    return {
        "input": usage.get("input_tokens", 0),
        "output": usage.get("output_tokens", 0),
        "cached": details.get("cache_read", 0) or 0,
    }


def cost_usd(input_tokens, output_tokens, cached_tokens):
    """Compute USD cost breakdown for uncached input, cached input, and output tokens."""
    uncached_input = max(input_tokens - cached_tokens, 0)
    c_in = uncached_input / 1_000_000 * PRICE_INPUT_PER_1M
    c_cached = cached_tokens / 1_000_000 * PRICE_CACHED_INPUT_PER_1M
    c_out = output_tokens / 1_000_000 * PRICE_OUTPUT_PER_1M
    return {"input": c_in, "cached": c_cached, "output": c_out, "total": c_in + c_cached + c_out}


def cost_benchmark(pipeline):
    """Collect per-call token counts and derived USD costs across QUESTIONS."""
    rows = []
    print("[cost] measuring token usage...")
    for question in QUESTIONS:
        for _ in range(COST_REPEATS):
            tok = cost_measure_tokens(pipeline, question)
            cost = cost_usd(tok["input"], tok["output"], tok["cached"])
            rows.append({**tok, **{f"cost_{k}": v for k, v in cost.items()}})
    return rows


def cost_report(rows):
    """Print token averages, per-query/monthly cost projections, and budget verdict."""
    avg_in = col_avg(rows, "input")
    avg_out = col_avg(rows, "output")
    avg_cached = col_avg(rows, "cached")
    avg_cost = col_avg(rows, "cost_total")
    min_cost = min((r["cost_total"] for r in rows), default=0.0)
    max_cost = max((r["cost_total"] for r in rows), default=0.0)
    out_share = 100 * col_avg(rows, "cost_output") / avg_cost if avg_cost else 0.0

    print("\n" + "=" * 70)
    print(f"COST  (gpt-4o-mini @ ${PRICE_INPUT_PER_1M}/${PRICE_OUTPUT_PER_1M} per 1M in/out)")
    print("=" * 70)
    print(f"samples                : {len(rows)}")
    print(f"avg input tokens       : {avg_in:8.0f}   ({avg_cached:.0f} cached)")
    print(f"avg output tokens      : {avg_out:8.0f}")
    print("-" * 70)
    print(f"avg cost / query       : ${avg_cost:.6f}   (Rs {avg_cost * USD_TO_INR:.4f})")
    print(f"   min / max           : ${min_cost:.6f} / ${max_cost:.6f}   <- tight range = cost is stable, unlike latency")
    print(f"   input vs output     : {100 - out_share:.0f}% input / {out_share:.0f}% output (output is 4x the rate -> long answers dominate)")
    print("-" * 70)

    daily = avg_cost * QUERIES_PER_DAY
    monthly = daily * 30
    print(f"projection @ {QUERIES_PER_DAY}/day :")
    print(f"   per day             : ${daily:8.2f}   (Rs {daily * USD_TO_INR:8.2f})")
    print(f"   per month           : ${monthly:8.2f}   (Rs {monthly * USD_TO_INR:8.2f})")
    print("=" * 70)

    verdict = "PASS" if avg_cost <= COST_BUDGET_PER_QUERY_USD else "FAIL"
    print(f"BUDGET: cost/query <= ${COST_BUDGET_PER_QUERY_USD:.6f}  ->  ${avg_cost:.6f}   [{verdict}]")
    print("=" * 70)
    print("note: production caching of the (large, fixed) system prompt can push the")
    print("real bill BELOW this estimate -- watch the 'cached' count grow online.")


def run_cost(pipeline, verbose=True):
    """Measure cost; print the report and return a flat metrics dict."""
    rows = cost_benchmark(pipeline)
    if verbose:
        cost_report(rows)

    avg_cost = col_avg(rows, "cost_total")
    out_share = 100 * col_avg(rows, "cost_output") / avg_cost if avg_cost else 0.0
    return {
        "cost_per_query_usd": avg_cost,
        "cost_per_query_inr": avg_cost * USD_TO_INR,
        "avg_input_tokens": col_avg(rows, "input"),
        "avg_output_tokens": col_avg(rows, "output"),
        "avg_cached_tokens": col_avg(rows, "cached"),
        "output_cost_share_pct": out_share,
        "monthly_usd": avg_cost * QUERIES_PER_DAY * 30,
        "budget_pass": avg_cost <= COST_BUDGET_PER_QUERY_USD,
    }


# ============================================================
# RELIABILITY
# ============================================================
REL_REPEATS = 5
MAX_RETRIES = 2
BACKOFF_BASE_S = 0.5


class Reliability:
    """Counters for total calls, successes, failures, and retry attempts."""

    def __init__(self):
        self.calls = 0
        self.successes = 0
        self.failures = 0
        self.retries = 0


def call_with_retries(fn, reliability):
    """Execute fn with exponential backoff and update reliability counters."""
    reliability.calls += 1
    for attempt in range(MAX_RETRIES + 1):
        try:
            result = fn()
            reliability.successes += 1
            return result
        except Exception as e:
            if attempt < MAX_RETRIES:
                reliability.retries += 1
                time.sleep(BACKOFF_BASE_S * (2 ** attempt))
            else:
                reliability.failures += 1
                print(f"[reliability] FAILED after {MAX_RETRIES} retries: {e}")
                return None


def rel_benchmark(pipeline):
    """Invoke the pipeline repeatedly with retries to measure reliability."""
    reliability = Reliability()
    print("[reliability] measuring...")
    for question in QUESTIONS:
        for _ in range(REL_REPEATS):
            call_with_retries(lambda q=question: pipeline.invoke(q), reliability)
    return reliability


def rel_report(rel):
    """Print request totals and success, error, and retry rates."""
    calls = rel.calls or 1
    print("\n" + "=" * 60)
    print("RELIABILITY")
    print("=" * 60)
    print(f"total requests : {rel.calls}")
    print(f"successful     : {rel.successes}")
    print(f"failed         : {rel.failures}")
    print("-" * 60)
    print(f"success rate   : {100 * rel.successes / calls:.2f}%")
    print(f"error rate     : {100 * rel.failures / calls:.2f}%")
    print(f"retry rate     : {100 * rel.retries / calls:.2f}%")
    print("=" * 60)


def run_reliability(pipeline, verbose=True):
    """Measure reliability; print the report and return a flat metrics dict."""
    rel = rel_benchmark(pipeline)
    if verbose:
        rel_report(rel)

    calls = rel.calls or 1
    return {
        "total_requests": rel.calls,
        "success_rate": 100 * rel.successes / calls,
        "error_rate": 100 * rel.failures / calls,
        "retry_rate": 100 * rel.retries / calls,
    }


# ============================================================
# ENTRYPOINT
# ============================================================
def run_ops(pipeline=None, verbose=True):
    """Run latency, cost, and reliability evals and return a namespaced snapshot."""
    pipeline = pipeline or RagPipeline()
    latency = run_latency(pipeline, verbose=verbose)
    cost = run_cost(pipeline, verbose=verbose)
    reliability = run_reliability(pipeline, verbose=verbose)

    snapshot = {}
    for prefix, metrics in (("latency", latency), ("cost", cost), ("reliability", reliability)):
        snapshot.update({f"{prefix}.{k}": v for k, v in metrics.items()})
    return snapshot


def main():
    snapshot = run_ops(verbose=True)
    print("\n" + "=" * 70)
    print("OPERATIONAL SNAPSHOT  (feeds regression testing)")
    print("=" * 70)
    for key, value in snapshot.items():
        shown = f"{value:.6f}" if isinstance(value, float) else str(value)
        print(f"  {key:<30} {shown}")
    print("=" * 70)


if __name__ == "__main__":
    main()
