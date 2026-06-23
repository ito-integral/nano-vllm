import argparse
import math
import time
from random import Random


PERCENTILES = (50, 90, 95, 99)
MODEL_PATH = "/home/a/dm/models/Qwen3-0.6B"


def percentile(values, percent):
    values = sorted(values)
    rank = (len(values) - 1) * percent / 100
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return values[lower]
    weight = rank - lower
    return values[lower] * (1 - weight) + values[upper] * weight


def print_report(engine, outputs, elapsed):
    records = []
    for output in outputs:
        if engine == "nano":
            token_ids = output["token_ids"]
            metrics = output["metrics"]
        else:
            token_ids = output.outputs[0].token_ids
            raw = output.metrics
            if raw is None:
                raise RuntimeError("vLLM metrics are disabled")
            ttft = raw.first_token_latency
            decode = max(0.0, raw.last_token_ts - raw.first_token_ts)
            metrics = {
                "ttft": ttft,
                "tpot": decode / (len(token_ids) - 1) if len(token_ids) > 1 else None,
                "e2e": ttft + decode,
            }
        records.append({**metrics, "output_tokens": len(token_ids)})

    total_tokens = sum(record["output_tokens"] for record in records)
    per_request_throughput = [
        record["output_tokens"] / record["e2e"] for record in records
    ]
    metric_rows = (
        ("TTFT (ms)", [record["ttft"] * 1000 for record in records]),
        (
            "TPOT (ms/token)",
            [record["tpot"] * 1000 for record in records if record["tpot"] is not None],
        ),
        ("E2E (s)", [record["e2e"] for record in records]),
        ("Per-request tok/s", per_request_throughput),
    )

    print(f"\nEngine: {engine}")
    print(f"Requests: {len(records)}")
    print(f"Total output tokens: {total_tokens}")
    print(f"Benchmark E2E: {elapsed:.3f} s")
    print(f"Aggregate output throughput: {total_tokens / elapsed:.2f} tok/s\n")
    print("| Metric | P50 | P90 | P95 | P99 |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, values in metric_rows:
        cells = " | ".join(f"{percentile(values, p):.3f}" for p in PERCENTILES)
        print(f"| {name} | {cells} |")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("nano", "vllm"), required=True)
    parser.add_argument("--num-seqs", type=int, default=256)
    parser.add_argument("--max-input-len", type=int, default=1024)
    parser.add_argument("--max-output-len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    rng = Random(args.seed)
    prompts = [
        [rng.randint(0, 10000) for _ in range(rng.randint(100, args.max_input_len))]
        for _ in range(args.num_seqs)
    ]

    if args.engine == "nano":
        from nanovllm import LLM, SamplingParams

        llm = LLM(MODEL_PATH, enforce_eager=False, max_model_len=4096)
        engine_prompts = prompts
    else:
        from vllm import LLM, SamplingParams

        llm = LLM(
            MODEL_PATH,
            enforce_eager=False,
            max_model_len=4096,
            disable_log_stats=False,
        )
        engine_prompts = [dict(prompt_token_ids=prompt) for prompt in prompts]

    sampling_params = [
        SamplingParams(
            temperature=0.6,
            ignore_eos=True,
            max_tokens=rng.randint(100, args.max_output_len),
        )
        for _ in range(args.num_seqs)
    ]

    llm.generate(["Benchmark: "], SamplingParams(), use_tqdm=False)
    start = time.perf_counter()
    outputs = llm.generate(engine_prompts, sampling_params, use_tqdm=False)
    elapsed = time.perf_counter() - start
    print_report(args.engine, outputs, elapsed)


if __name__ == "__main__":
    main()