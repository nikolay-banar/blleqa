import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from generation.cli import generate_via_cli as cli  # noqa: E402

ANSWER = {"qa_chunks": [{"text": "Ja.", "supported_sources": ["12"]}]}
PRICE = {"usd_per_mtok": {"input": 1, "output": 2}}
CONFIGS = {name: {"name": "m", "runner": name, **PRICE} for name in cli.RUNNERS}
QUOTA = "Individual quota reached. Resets in 92h."
CREDITS = "Your workspace is out of credits."


def lines(*events):
    return "\n".join(json.dumps(event) for event in events)


def claude(**extra):
    usage = {
        "input_tokens": 2, "cache_creation_input_tokens": 90, "cache_read_input_tokens": 8,
        "output_tokens": 10, "output_tokens_details": {"thinking_tokens": 4},
    }
    return lines({"structured_output": ANSWER, "usage": usage, "num_turns": 2,
                  "modelUsage": {"m": {}}, **extra})


def codex(*items):
    done = [{"type": "item.completed", "item": item} for item in items]
    usage = {"input_tokens": 100, "output_tokens": 10, "reasoning_output_tokens": 4}
    message = {"type": "agent_message", "text": json.dumps(ANSWER)}
    return lines(*done, {"type": "item.completed", "item": message},
                 {"type": "turn.completed", "usage": usage})


def agy(*steps):
    usage = {"input_tokens": 100, "output_tokens": 10, "thinking_tokens": 4}
    result = {"status": "SUCCESS", "structured_output": ANSWER, "usage": usage}
    return lines(*({"event": "step_update", "step_update": step} for step in steps),
                 {"event": "result", "result": result})


GOOD = {
    "claude": claude(),
    "codex": codex({"type": "error", "message": "Code Mode is unavailable"}),
    "agy": agy({"step_type": "agent_response", "step_index": 1}),
}
BAD = [
    ("claude", lines({"is_error": True, "result": "You've hit your limit"}), cli.LimitReached),
    ("claude", claude(modelUsage={"m": {}, "other": {}}), cli.CliError),
    ("claude", "", cli.CliError),
    ("codex", lines({"type": "turn.failed", "error": {"message": CREDITS}}), cli.LimitReached),
    ("codex", codex({"type": "command_execution"}), cli.CliError),
    ("codex", "not json", cli.CliError),
    ("agy", lines({"status": "ERROR", "error": QUOTA}), cli.LimitReached),
    ("agy", agy({"step_type": "tool", "tool_name": "search_web"}), cli.CliError),
]


class GenerateViaCliTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        path = {"PATH": f"{self.folder}:/usr/bin:/bin", "OPENAI_API_KEY": "x",
                "ANTHROPIC_API_KEY": "x", "GEMINI_API_KEY": "x"}
        patch = mock.patch.dict(os.environ, path)
        patch.start()
        self.addCleanup(patch.stop)

    def fake(self, name, stdout):
        """A stand-in program that records its input and prints a fixed output."""
        (self.folder / "stdout").write_text(stdout)
        program = self.folder / name
        program.write_text(
            f'#!/bin/bash\ncat > "{self.folder}/stdin"\nenv > "{self.folder}/env"\n'
            f'echo x >> "{self.folder}/calls"\ncat "{self.folder}/stdout"\n'
        )
        program.chmod(0o755)

    def ask(self, name):
        item = {"id": "1", "system_prompt": "SYS", "user_prompt": "Vraag é" + "x" * 500_000}
        return cli.ask(item, CONFIGS[name], timeout=20)

    def test_good_answers(self):
        for name, stdout in GOOD.items():
            with self.subTest(name):
                self.fake(name, stdout)
                answer = self.ask(name)
                usage = answer["raw"]["usage"]
                self.assertEqual(answer["cleaned"], ANSWER["qa_chunks"])
                self.assertEqual((usage["prompt_tokens"], usage["completion_tokens"]), (100, 10))
                self.assertEqual(usage["completion_tokens_details"]["reasoning_tokens"], 4)
                self.assertAlmostEqual(usage["cost"], 120e-6)
                self.assertIn("Vraag é", (self.folder / "stdin").read_text())
                self.assertNotIn("_API_KEY", (self.folder / "env").read_text())

    def test_bad_answers(self):
        for name, stdout, expected in BAD:
            with self.subTest(name=name, stdout=stdout[:60]):
                self.fake(name, stdout)
                with self.assertRaises(cli.CliError) as caught:
                    self.ask(name)
                self.assertIs(type(caught.exception), expected)

    def test_long_prompt_price_is_per_request(self):
        config = {**PRICE, "long_prompt": {"over_tokens": 100, "input": 5, "output": 10}}
        self.assertAlmostEqual(cli._usage(cli.Reply({}, 150, 0, 0, 2, {}), config)["cost"], 150e-6)
        self.assertAlmostEqual(cli._usage(cli.Reply({}, 150, 0, 0, 1, {}), config)["cost"], 750e-6)

    def test_limit_stops_and_rerun_continues(self):
        inputs = [{"id": str(i), "system_prompt": "S", "user_prompt": "Q"} for i in range(6)]
        path = self.folder / "out" / "m.json"
        self.fake("codex", BAD[3][1])
        self.assertFalse(cli.run(inputs[:1], CONFIGS["codex"], path, 1, 20))
        self.assertFalse(path.exists())
        (self.folder / "calls").unlink()
        self.fake("codex", GOOD["codex"])
        self.assertTrue(cli.run(inputs[:2], CONFIGS["codex"], path, 1, 20))
        self.fake("codex", BAD[3][1])
        self.assertFalse(cli.run(inputs, CONFIGS["codex"], path, 1, 20))
        self.assertLessEqual(len((self.folder / "calls").read_text().split()), 4)
        self.assertEqual(len(json.loads(path.read_text())["answers"]), 2)
        self.fake("codex", GOOD["codex"])
        self.assertTrue(cli.run(inputs, CONFIGS["codex"], path, 3, 20))
        saved = json.loads(path.read_text())
        self.assertEqual((len(saved["answers"]), saved["errors"]), (6, []))


if __name__ == "__main__":
    unittest.main()
