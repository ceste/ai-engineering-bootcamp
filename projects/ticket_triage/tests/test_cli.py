import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch

from ticket_triage.cli import main
from ticket_triage.ollama_client import OllamaClient, Reply

ARGS = ["--ticket-id", "T001", "--customer-id", "1001",
        "--description", "I forgot my password."]


class TestCLI(unittest.TestCase):
    def invoke(self, *args):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main([*ARGS, *args]), 0)
        return out.getvalue()

    def test_entry_point(self):
        run = subprocess.run([sys.executable, "-m", "ticket_triage", *ARGS,
                              "--engine", "rule"], capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(run.stdout)["routing_department"], "account_support")

    def test_pretty(self):
        self.assertIn("account_support", self.invoke("--engine", "rule", "--output", "pretty"))

    def test_invalid_context(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            self.invoke("--affected-users", "0")
        self.assertEqual(caught.exception.code, 2)

    @patch.object(OllamaClient, "chat")
    def test_immediate_review(self, chat):
        for flags in [("--security-flag",), ("--affected-users", "101")]:
            data = json.loads(self.invoke(*flags))
            self.assertEqual(data["attempts"], 0)
            self.assertEqual(data["status"], "human_review")
            self.assertEqual(data["operational_priority"], "high")
        chat.assert_not_called()

    @patch.object(OllamaClient, "chat")
    def test_routed(self, chat):
        chat.return_value = Reply('{"category":"account","priority":"medium",'
                                  '"requires_human_escalation":false}', 1, 0.01, 27)
        for engine in ["llm", "hybrid"]:
            data = json.loads(self.invoke("--engine", engine, "--affected-users", "100"))
            self.assertEqual(data["routing_department"], "account_support")
            self.assertEqual(data["status"], "accepted")
        self.assertEqual(chat.call_count, 2)
