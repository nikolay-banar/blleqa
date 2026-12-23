"""Generate bLLeQA answers through a subscription CLI instead of a paid API.

Supported runners, set by "runner" in the model config: "claude" (Claude Code),
"codex" (OpenAI Codex) and "agy" (Google Antigravity). Prompts, medium effort and
output format match generate.py, but each CLI adds its own layer around the model,
so keep these runs under their own model name (e.g. claude-haiku-5.5-cli).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, NamedTuple

from generation.pipeline.open_router import QA_SCHEMA, _normalize_chunks

MODEL_CONFIG_DIR = Path(__file__).resolve().parents[1] / "model_configs"
MAX_CONSECUTIVE_FAILURES = 3
LIMIT_MESSAGE = re.compile(
    r"\b429\b|quota|out of credits|resource_exhausted|(usage|rate|session|weekly|hit your) limit"
    r"|limit reached|not logged in|please log ?in|authentication",
    re.IGNORECASE,
)
# With an API key set, a CLI may bill the key instead of the subscription.
API_KEY_VARIABLES = {
    "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "CODEX_API_KEY",
    "GEMINI_API_KEY", "GOOGLE_API_KEY", "CLAUDECODE",
}
CODEX_DISABLED_FEATURES = (
    "shell_tool", "unified_exec", "code_mode_host", "apps", "plugins", "remote_plugin",
    "multi_agent", "browser_use", "browser_use_external", "in_app_browser", "computer_use",
    "image_generation", "view_image", "hooks", "goals", "tool_suggest", "sleep_tool",
    "workspace_dependencies", "skill_mcp_dependency_install",
)
CODEX_ANSWER_ITEMS = {"agent_message", "reasoning", "error"}
AGY_DENIED = ("command", "read_file", "write_file", "read_url", "execute_url", "mcp")


class CliError(RuntimeError):
    """One question failed; it is retried on the next run."""


class LimitReached(CliError):
    """The plan's limit (or the login) blocks every further question."""


class Reply(NamedTuple):
    answer: object  # parsed JSON, following QA_SCHEMA
    prompt_tokens: int
    output_tokens: int  # reasoning included
    reasoning_tokens: int
    requests: int
    details: dict  # the CLI's own result, kept for reference


def _json_lines(stdout: str) -> list[dict]:
    events = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


# --- Claude Code ---------------------------------------------------------------


def claude_command(item: dict, config: dict, folder: Path) -> tuple[list[str], str]:
    command = [
        "claude", "-p", "--model", config["name"], "--effort", "medium",
        "--tools", "", "--safe-mode", "--strict-mcp-config",
        "--system-prompt", item["system_prompt"],
        "--json-schema", json.dumps(QA_SCHEMA),
        "--output-format", "json", "--no-session-persistence",
    ]
    return command, item["user_prompt"]


def claude_reply(stdout: str, config: dict) -> Reply:
    events = _json_lines(stdout)
    if not events:
        raise CliError("no JSON result")
    result = events[-1]
    if result.get("is_error") or result.get("structured_output") is None:
        status = result.get("api_error_status") or ""
        raise CliError(f"{status} {result.get('result') or result.get('subtype')}".strip())
    if set(result.get("modelUsage") or {}) != {config["name"]}:
        raise CliError(f"answered by other models: {sorted(result.get('modelUsage') or {})}")
    usage = result["usage"]
    return Reply(
        answer=result["structured_output"],
        prompt_tokens=sum(
            usage.get(key) or 0
            for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        ),
        output_tokens=usage["output_tokens"],
        reasoning_tokens=(usage.get("output_tokens_details") or {}).get("thinking_tokens") or 0,
        # Sometimes an extra round is needed; usage then sums all requests.
        requests=max(1, (result.get("num_turns") or 2) - 1),
        details=result,
    )


# --- Codex ---------------------------------------------------------------------


def codex_command(item: dict, config: dict, folder: Path) -> tuple[list[str], str]:
    (folder / "system.txt").write_text(item["system_prompt"], encoding="utf-8")
    (folder / "schema.json").write_text(json.dumps(QA_SCHEMA), encoding="utf-8")
    work = folder / "work"
    work.mkdir()
    settings = {
        "model_reasoning_effort": "medium",
        "model_instructions_file": str(folder / "system.txt"),
        "approval_policy": "never",
        "web_search": "disabled",
        "skills.include_instructions": False,
        "project_doc_max_bytes": 0,
    }
    command = [
        "codex", "exec", "--ignore-user-config", "--ignore-rules", "--ephemeral",
        "--skip-git-repo-check", "--sandbox", "read-only", "--cd", str(work),
        "--model", config["name"],
    ]
    for key, value in settings.items():
        command += ["--config", f"{key}={json.dumps(value)}"]
    for feature in CODEX_DISABLED_FEATURES:
        command += ["--disable", feature]
    command += ["--output-schema", str(folder / "schema.json"), "--json", "-"]
    return command, item["user_prompt"]


def codex_reply(stdout: str, config: dict) -> Reply:
    events = _json_lines(stdout)
    for event in events:
        if event.get("type") == "turn.failed":
            raise CliError(str((event.get("error") or {}).get("message") or event))
    items = [e["item"] for e in events if e.get("type") == "item.completed" and e.get("item")]
    tools = {item.get("type") for item in items} - CODEX_ANSWER_ITEMS
    if tools:
        raise CliError(f"used tools, answer rejected: {sorted(map(str, tools))}")
    messages = [item["text"] for item in items if item.get("type") == "agent_message"]
    turns = [e["usage"] for e in events if e.get("type") == "turn.completed" and e.get("usage")]
    if not messages or not turns:
        failures = [str(e.get("message")) for e in events if e.get("type") == "error"]
        raise CliError("; ".join(failures) or "no completed answer")
    return Reply(
        answer=json.loads(messages[-1]),
        prompt_tokens=sum(usage["input_tokens"] for usage in turns),
        output_tokens=sum(usage["output_tokens"] for usage in turns),
        reasoning_tokens=sum(usage.get("reasoning_output_tokens") or 0 for usage in turns),
        requests=len(turns),
        details={"items": items, "usage": turns},
    )


# --- Antigravity ---------------------------------------------------------------


def agy_command(item: dict, config: dict, folder: Path) -> tuple[list[str], str]:
    # The effort is part of the model name, e.g. gemini-4-hydrogen-medium.
    settings = {"permissions": {"deny": [f"{action}(*)" for action in AGY_DENIED]}}
    command = [
        "agy", "--model", config["name"], "--sandbox", "--disable-slash-commands",
        "--settings", json.dumps(settings), "--json-schema", json.dumps(QA_SCHEMA),
        "--input-format", "stream-json", "--output-format", "stream-json",
    ]
    # agy has no system prompt option, so it goes in front of the question.
    prompt = f"{item['system_prompt']}\n\n{item['user_prompt']}"
    message = {"event": "user", "message": {"content": prompt}}
    return command, json.dumps(message, ensure_ascii=False) + "\n"


def agy_reply(stdout: str, config: dict) -> Reply:
    events = _json_lines(stdout)
    steps = [e.get("step_update") or {} for e in events if e.get("event") == "step_update"]
    results = [e.get("result") or {} for e in events if e.get("event") == "result"]
    # Failures before the stream starts come as a bare result.
    results = results or [e for e in events if "status" in e]
    if not results:
        raise CliError("no result")
    result = results[-1]
    if result.get("status") != "SUCCESS":
        raise CliError(str(result.get("error") or result.get("status")))
    tools = {step.get("tool_name") for step in steps if step.get("step_type") == "tool"}
    if tools or any(step.get("subagent_info") for step in steps):
        raise CliError(f"used tools, answer rejected: {sorted(map(str, tools)) or 'subagents'}")
    if result.get("structured_output") is None:
        raise CliError("no structured output")
    usage = result["usage"]
    answers = {s.get("step_index") for s in steps if s.get("step_type") == "agent_response"}
    return Reply(
        answer=result["structured_output"],
        prompt_tokens=usage["input_tokens"],
        output_tokens=usage["output_tokens"],
        reasoning_tokens=usage.get("thinking_tokens") or 0,
        requests=max(1, len(answers)),
        details=result,
    )


class Runner(NamedTuple):
    label: str
    command: Callable[[dict, dict, Path], tuple[list[str], str]]
    reply: Callable[[str, dict], Reply]


RUNNERS = {
    "claude": Runner("Claude Code", claude_command, claude_reply),
    "codex": Runner("Codex CLI", codex_command, codex_reply),
    "agy": Runner("Antigravity CLI", agy_command, agy_reply),
}


# --- Shared --------------------------------------------------------------------


def _usage(reply: Reply, config: dict) -> dict:
    """Usage in OpenRouter's shape, priced at the normal uncached API rates."""
    price, long_prompt = config["usd_per_mtok"], config.get("long_prompt")
    # The long-prompt price applies per request, not to their sum.
    if long_prompt and reply.prompt_tokens / reply.requests > long_prompt["over_tokens"]:
        price = long_prompt
    prompt_cost = reply.prompt_tokens * price["input"] / 1e6
    output_cost = reply.output_tokens * price["output"] / 1e6
    return {
        "prompt_tokens": reply.prompt_tokens,
        "completion_tokens": reply.output_tokens,
        "completion_tokens_details": {"reasoning_tokens": reply.reasoning_tokens},
        "prompt_tokens_details": {"cached_tokens": 0},
        "cost": prompt_cost + output_cost,
        "cost_details": {
            "upstream_inference_prompt_cost": prompt_cost,
            "upstream_inference_completions_cost": output_cost,
        },
    }


def _failure(message: str) -> CliError:
    message = re.sub(r"\s+", " ", message).strip()[:500]
    return LimitReached(message) if LIMIT_MESSAGE.search(message) else CliError(message)


def ask(item: dict, config: dict, timeout: int) -> dict:
    runner = RUNNERS[config["runner"]]
    environment = {k: v for k, v in os.environ.items() if k not in API_KEY_VARIABLES}
    # Without this, Claude Code can send the whole prompt a second time.
    environment["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    # An empty folder per question, so no project files or instructions are picked up.
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        command, stdin = runner.command(item, config, folder)
        work = folder / "work"
        work.mkdir(exist_ok=True)
        try:
            done = subprocess.run(
                command, input=stdin, capture_output=True, encoding="utf-8",
                errors="replace", cwd=work, env=environment, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            raise CliError(f"no answer within {timeout} seconds") from None
    try:
        reply = runner.reply(done.stdout, config)
        if not isinstance(reply.answer, (dict, list)):
            raise CliError("the answer is not a JSON object")
        cleaned = _normalize_chunks(reply.answer)
        if not cleaned:
            raise CliError("empty answer")
    except CliError as error:
        text = str(error)
        if text.startswith("no "):  # the reason is then usually on stderr
            text += f": {done.stderr.strip()[-400:]}"
        raise _failure(text) from None
    except (KeyError, TypeError, ValueError) as error:
        raise CliError(f"unexpected output: {error!r}") from None
    content = json.dumps(reply.answer, ensure_ascii=False)
    return {
        "id": item["id"],
        "raw": {
            "model": config["name"],
            "provider": runner.label,
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": _usage(reply, config),
            "cli": reply.details,
        },
        "cleaned": cleaned,
    }


def _save(path: Path, answers: dict[str, dict], errors: list[dict]) -> None:
    payload = {"answers": [answers[key] for key in sorted(answers)], "errors": errors}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def run(inputs: list[dict], config: dict, path: Path, concurrency: int, timeout: int) -> bool:
    """Answer the unfinished questions. Returns True when all are answered."""
    path.parent.mkdir(parents=True, exist_ok=True)
    answers: dict[str, dict] = {}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        answers = {answer["id"]: answer for answer in saved["answers"]}
    todo = [item for item in inputs if item["id"] not in answers]
    print(f"{len(inputs) - len(todo)} done, {len(todo)} to go -> {path}", flush=True)

    errors: list[dict] = []
    failures = 0
    stop = threading.Event()

    def work(item: dict) -> dict | None:
        return None if stop.is_set() else ask(item, config, timeout)

    with ThreadPoolExecutor(concurrency) as pool:
        futures = {pool.submit(work, item): item["id"] for item in todo}
        try:
            for future in as_completed(futures):
                qid = futures[future]
                try:
                    answer = future.result()
                except Exception as error:  # noqa: BLE001 - saved, and retried on the next run
                    errors.append({"id": qid, "error": str(error)[:500]})
                    failures += 1
                    print(f"{qid}: {error}", flush=True)
                    limit = isinstance(error, LimitReached)
                    if (limit or failures >= MAX_CONSECUTIVE_FAILURES) and not stop.is_set():
                        stop.set()
                        reason = "Limit or login problem" if limit else "Several failures in a row"
                        print(f"{reason}: starting no new questions.", flush=True)
                else:
                    if answer is None:
                        continue
                    failures = 0
                    answers[qid] = answer
                    print(f"{qid}: ok ({len(answers)} saved)", flush=True)
                if answers:  # an empty file would look like a finished run
                    _save(path, answers, errors)
        except KeyboardInterrupt:
            stop.set()
            print("Stopping; finished answers are saved.", flush=True)
            raise SystemExit(130) from None
    complete = all(item["id"] in answers for item in inputs)
    print(f"{len(answers)} answers, {len(errors)} errors.", flush=True)
    if not complete:
        print("Not complete yet: run the same command again to continue.", flush=True)
    return complete


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--context-file", required=True)
    parser.add_argument("--model", required=True, help="Name of a config with a runner.")
    parser.add_argument("--lang", default="nl", choices=("nl", "fr"))
    parser.add_argument("--outputs-dir", default="outputs/gen")
    parser.add_argument("--max-concurrency", type=int, default=3)
    parser.add_argument("--limit", type=int, help="Only use the first N questions.")
    parser.add_argument("--timeout", type=int, default=600, help="Seconds per question.")
    args = parser.parse_args()

    config_path = MODEL_CONFIG_DIR / f"{args.model}.json"
    if not config_path.exists():
        parser.error(f"no model config {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("runner") not in RUNNERS:
        parser.error(f"{args.model} has no runner ({', '.join(RUNNERS)}); use generate.py")
    if not shutil.which(config["runner"]):
        parser.error(f"the program '{config['runner']}' was not found in this terminal")

    from generation.pipeline.blleqa import load_blleqa_test_inputs

    inputs = load_blleqa_test_inputs(args.context_file, lang=args.lang)[: args.limit]
    path = Path(args.outputs_dir) / args.lang / Path(args.context_file).stem / f"{args.model}.json"
    if not run(inputs, config, path, args.max_concurrency, args.timeout):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
