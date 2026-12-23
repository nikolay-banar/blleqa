from __future__ import annotations

import argparse
import json
from pathlib import Path

COST_TABLE_COLUMNS = [
    "Model",
    "Setup",
    "Answers",
    "InputTokens",
    "OutputTokens",
    "ReasoningTokens",
    "CostUSD",
    "CostUSDNoCache",
]


def _input_price(usage: dict) -> float:
    """Price per input token that was effectively paid, cache discount included."""
    tokens = usage.get("prompt_tokens") or 0
    details = usage.get("cost_details") or {}
    return (details.get("upstream_inference_prompt_cost") or 0) / tokens if tokens else 0.0


def _cached_tokens(usage: dict) -> int:
    return (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0


def _full_input_prices(calls: list[tuple[str, dict]]) -> dict[str, float]:
    """Full input price per provider: caching only lowers it, so take the highest."""
    prices: dict[str, float] = {}
    for provider, usage in calls:
        prices[provider] = max(prices.get(provider, 0.0), _input_price(usage))
    return prices


def _cost_without_cache(usage: dict, full_price: float) -> float:
    """Charged cost plus the cache discount on the input tokens.

    Any other discount OpenRouter applied to the call is kept.
    """
    details = usage.get("cost_details") or {}
    prompt_cost = details.get("upstream_inference_prompt_cost") or 0
    list_cost = prompt_cost + (details.get("upstream_inference_completions_cost") or 0)
    if not _cached_tokens(usage) or not list_cost:
        return usage["cost"]
    cache_discount = max(0.0, full_price * usage["prompt_tokens"] - prompt_cost)
    return usage["cost"] + cache_discount * usage["cost"] / list_cost


def load_calls(generation_file: Path) -> list[tuple[str, dict]] | None:
    """Return (provider, usage) per answer, or None if any cost is missing."""
    payload = json.loads(generation_file.read_text(encoding="utf-8"))
    raws = [answer.get("raw") or {} for answer in payload.get("answers", [])]
    calls = [(str(raw.get("provider")), raw.get("usage") or {}) for raw in raws]
    if not calls or any(usage.get("cost") is None for _, usage in calls):
        return None
    return calls


def summarize_calls(
    calls: list[tuple[str, dict]],
    model_calls: list[tuple[str, dict]],
    *,
    model_name: str,
    setup_name: str,
) -> dict[str, object]:
    """Sum one run. model_calls are the calls of all runs of the same model."""
    usages = [usage for _, usage in calls]
    # Prices can change between runs, so prefer uncached answers from this run.
    prices = _full_input_prices(model_calls)
    prices.update(_full_input_prices([c for c in calls if not _cached_tokens(c[1])]))
    return {
        "Model": model_name,
        "Setup": setup_name,
        "Answers": len(calls),
        "InputTokens": sum(usage.get("prompt_tokens") or 0 for usage in usages),
        "OutputTokens": sum(usage.get("completion_tokens") or 0 for usage in usages),
        "ReasoningTokens": sum(
            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            for usage in usages
        ),
        "CostUSD": float(sum(usage["cost"] for usage in usages)),
        "CostUSDNoCache": float(
            sum(_cost_without_cache(usage, prices[provider]) for provider, usage in calls)
        ),
    }


def format_markdown(rows: list[dict[str, object]]) -> str:
    lines = [COST_TABLE_COLUMNS, ["---"] * len(COST_TABLE_COLUMNS)]
    for row in rows:
        lines.append(
            [
                f"{value:.4f}" if isinstance(value, float) else str(value)
                for value in (row[column] for column in COST_TABLE_COLUMNS)
            ]
        )
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize token usage and cost of saved generation runs."
    )
    parser.add_argument("--generation-dir", default="outputs/gen")
    parser.add_argument("--config-dir", default="src/generation/model_configs")
    parser.add_argument("--lang", required=True, choices=("nl", "fr"))
    parser.add_argument("--table-md-file", help="Optional Markdown output path.")
    args = parser.parse_args()

    # Only files named after a model config are real runs (skips debug outputs).
    models = {path.stem for path in Path(args.config_dir).glob("*.json")}
    runs: dict[tuple[str, str, str], list[tuple[str, dict]]] = {}
    # Both languages are read, because full prices are shared between a model's runs.
    for path in sorted(Path(args.generation_dir).glob("*/*/*.json")):
        run_lang, setup_name = path.parts[-3], path.parts[-2]
        if path.stem not in models:
            if run_lang == args.lang:
                print(f"Skipping {path}: no matching model config.")
            continue
        calls = load_calls(path)
        if calls is None:
            if run_lang == args.lang:
                print(f"Skipping {path}: usage or cost is missing for some answers.")
            continue
        runs[run_lang, setup_name, path.stem] = calls

    model_calls: dict[str, list[tuple[str, dict]]] = {}
    for (_, _, model_name), calls in runs.items():
        model_calls.setdefault(model_name, []).extend(calls)
    rows = [
        summarize_calls(
            calls, model_calls[model_name], model_name=model_name, setup_name=setup_name
        )
        for (run_lang, setup_name, model_name), calls in runs.items()
        if run_lang == args.lang
    ]

    table = format_markdown(rows)
    print(table)
    if args.table_md_file and rows:
        output_file = Path(args.table_md_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(table, encoding="utf-8")
        print(f"Wrote Markdown cost table to {args.table_md_file}")


if __name__ == "__main__":
    main()
