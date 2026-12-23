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
]


def summarize_generation_file(
    generation_file: Path, *, model_name: str, setup_name: str
) -> dict[str, object] | None:
    """Sum the OpenRouter usage saved with each answer.

    Returns None if any answer has no usage or cost, so totals are never partial.
    """
    payload = json.loads(generation_file.read_text(encoding="utf-8"))
    answers = payload.get("answers", [])
    usages = [(answer.get("raw") or {}).get("usage") or {} for answer in answers]
    if not usages or any(usage.get("cost") is None for usage in usages):
        return None
    return {
        "Model": model_name,
        "Setup": setup_name,
        "Answers": len(answers),
        "InputTokens": sum(usage.get("prompt_tokens") or 0 for usage in usages),
        "OutputTokens": sum(usage.get("completion_tokens") or 0 for usage in usages),
        "ReasoningTokens": sum(
            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            for usage in usages
        ),
        "CostUSD": float(sum(usage["cost"] for usage in usages)),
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
    rows: list[dict[str, object]] = []
    for path in sorted((Path(args.generation_dir) / args.lang).glob("*/*.json")):
        if path.stem not in models:
            print(f"Skipping {path}: no matching model config.")
            continue
        row = summarize_generation_file(
            path, model_name=path.stem, setup_name=path.parent.name
        )
        if row is None:
            print(f"Skipping {path}: usage or cost is missing for some answers.")
            continue
        rows.append(row)

    table = format_markdown(rows)
    print(table)
    if args.table_md_file and rows:
        output_file = Path(args.table_md_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(table, encoding="utf-8")
        print(f"Wrote Markdown cost table to {args.table_md_file}")


if __name__ == "__main__":
    main()
