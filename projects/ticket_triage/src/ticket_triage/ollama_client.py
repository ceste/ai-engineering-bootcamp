"""Small synchronous Ollama chat client. The caller owns conversation history."""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import requests


class GenerationError(RuntimeError):
    """The server returned unusable or incomplete output."""

@dataclass(frozen=True)
class Reply:
    text: str
    attempts: int
    elapsed_s: float
    generated_tokens: int | None


def _read_reply(response: requests.Response, emit: Callable[[str], None] | None) -> tuple[str, int | None]:
    """Read one JSON document or a sequence of newline-delimited documents."""
    if emit is None:
        documents = [response.json()]
    else:
        documents = (
            json.loads(line) for line in response.iter_lines(chunk_size=1) if line
        )

    parts = []
    for data in documents:
        if not isinstance(data, dict):
            raise GenerationError("Expected a JSON object.")
        if "error" in data:
            raise GenerationError(str(data["error"]))
        message = data.get("message", {})
        if not isinstance(message, dict):
            raise GenerationError("Invalid message object.")
        text = message.get("content", "")
        if not isinstance(text, str):
            raise GenerationError("Expected text content.")
        if text:
            parts.append(text)
            if emit is not None:
                emit(text)
        if data.get("done") is True:
            if data.get("done_reason") != "stop":
                raise GenerationError(f"Unexpected stop: {data.get('done_reason')}")
            answer = "".join(parts).strip()
            if not answer:
                raise GenerationError("Empty answer.")
            return answer, data.get("eval_count")
    raise GenerationError("Missing completion record.")


@dataclass(frozen=True)
class OllamaClient:
    base_url: str = "http://localhost:11434"
    model: str = "qwen3:4b-instruct"
    timeout: float = 60
    max_retries: int = 2

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        emit: Callable[[str], None] | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        response_format: Literal["json"] | dict[str, object] | None = None,
    ) -> Reply:
        """Retry only connection timeouts and pre-stream 503 responses."""
        if self.max_retries < 0 or self.timeout <= 0 or max_tokens <= 0:
            raise ValueError("Check retry, timeout and token limits.")
        if not messages or not self.model.strip():
            raise ValueError("Messages and model are required.")

        stream = emit is not None
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "think": False,
            "options": {
                "num_ctx": 4096,
                "num_predict": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
            },
        }


        if response_format is not None:

            if response_format == "json":

                payload["format"] = "json"

            elif isinstance(response_format, dict) and response_format:

                payload["format"] = response_format

            else:

                raise ValueError(
                    "response_format must be 'json', "
                    "a non-empty JSON schema dictionary, or None."
                )

        start = time.perf_counter()
        for attempt in range(1, self.max_retries + 2):
            try:
                response = requests.post(
                    self.base_url.rstrip("/") + "/api/chat",
                    json=payload,
                    timeout=(3, self.timeout),
                    stream=stream,
                )
            except requests.ConnectTimeout:
                if attempt > self.max_retries:
                    raise
            else:
                with response:
                    if response.status_code != 503 or attempt > self.max_retries:
                        response.raise_for_status()
                        try:
                            answer, tokens = _read_reply(response, emit)
                        except json.JSONDecodeError as exc:
                            raise GenerationError("Malformed JSON.") from exc
                        return Reply(answer, attempt, time.perf_counter() - start, tokens)
            time.sleep(0.5 * 2 ** (attempt - 1))
        raise AssertionError("Unreachable retry state")
