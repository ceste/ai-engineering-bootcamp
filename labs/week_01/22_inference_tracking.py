"""Run ticket classification and persist an experiment record."""

import hashlib
import json

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ticket_triage.config_loader import load_config
from ticket_triage.ollama_client import OllamaClient
from ticket_triage.prompt_loader import PromptLoader


MODEL = "qwen3:4b-instruct"

PROMPT_NAME = "classification"
PROMPT_VERSION = "v1.2.0"

CONFIG_NAME = "telecommunications"

TEMPERATURE = 0.0
MAX_TOKENS = 32
TOP_P = 0.95

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIRECTORY = (
    REPOSITORY_ROOT / "outputs" / "experiments"
)


def calculate_hash(text: str) -> str:
    """Calculate a SHA-256 content digest."""

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def save_experiment(
    record: dict,
    output_directory: Path,
) -> Path:
    """Save an experiment record without overwriting existing files."""

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    experiment_id = record["experiment_id"]

    filename = f"experiment_{experiment_id}.json"

    output_path = output_directory / filename

    with output_path.open(
        mode="x",
        encoding="utf-8",
    ) as file:

        json.dump(
            record,
            file,
            indent=4,
            ensure_ascii=False,
        )

        file.write("\n")

    return output_path


def main() -> None:
    """Run one classification experiment."""

    # 1. Generate experiment metadata

    experiment_id = str(uuid4())

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    # 2. Load business configuration

    config = load_config(CONFIG_NAME)

    # 3. Load prompt template

    loader = PromptLoader()

    prompt = loader.load(
        name=PROMPT_NAME,
        version=PROMPT_VERSION,
    )

    # 4. Render the system prompt

    variables = config.to_prompt_variables()

    rendered_prompt = prompt.render(
        **variables
    )

    rendered_hash = calculate_hash(
        rendered_prompt
    )

    # 5. Prepare synthetic customer ticket

    ticket_id = "T08"

    ticket = (
        "I cannot log in after purchasing "
        "a new internet package."
    )

    expected = "account"

    # 6. Prepare messages

    messages = [
        {
            "role": "system",
            "content": rendered_prompt,
        },
        {
            "role": "user",
            "content": ticket,
        },
    ]

    # 7. Initialize Ollama client

    client = OllamaClient(
        base_url="http://localhost:11434",
        model=MODEL,
        timeout=60,
        max_retries=2,
    )

    # 8. Run inference

    reply = client.chat(
        messages,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        top_p=TOP_P,
    )

    # 9. Normalize and validate prediction

    prediction = reply.text.strip().lower()

    is_valid = prediction in config.categories

    is_correct = prediction == expected

    # 10. Build experiment record

    record = {
        "experiment_id": experiment_id,
        "timestamp_utc": timestamp,

        "model": {
            "name": MODEL,
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
            "top_p": TOP_P,
        },

        "configuration": {
            "name": CONFIG_NAME,
            "version": config.config_version,
            "hash": config.config_hash,
        },

        "prompt": {
            "name": prompt.name,
            "version": prompt.version,
            "template_hash": prompt.template_hash,
            "rendered_hash": rendered_hash,
            "rendered_content": rendered_prompt,
            "characters": len(rendered_prompt),
        },

        "input": {
            "ticket_id": ticket_id,
            "ticket": ticket,
            "expected": expected,
        },

        "output": {
            "raw_prediction": reply.text,
            "prediction": prediction,
            "valid": is_valid,
            "correct": is_correct,
        },

        "performance": {
            "latency_seconds": reply.elapsed_s,
            "generated_tokens": reply.generated_tokens,
            "attempts": reply.attempts,
        },
    }

    # 11. Persist experiment record

    output_path = save_experiment(
        record,
        OUTPUT_DIRECTORY,
    )

    # 12. Display results

    print("=== EXPERIMENT METADATA ===")

    print("Experiment ID:", experiment_id)
    print("Timestamp:", timestamp)
    print("Model:", MODEL)

    print("\n=== CONFIGURATION ===")

    print("Industry:", config.industry)
    print("Config version:", config.config_version)
    print("Config hash:", config.config_hash[:12])

    print("\n=== PROMPT ===")

    print("Prompt version:", prompt.version)
    print("Template hash:", prompt.template_hash[:12])
    print("Rendered hash:", rendered_hash[:12])
    print("Characters:", len(rendered_prompt))

    print("\n=== CLASSIFICATION ===")

    print("Ticket:", ticket)
    print("Expected:", expected)
    print("Prediction:", prediction)
    print("Valid:", is_valid)
    print("Correct:", is_correct)

    print("\n=== PERFORMANCE ===")

    print(f"Latency: {reply.elapsed_s:.3f}s")
    print("Generated tokens:", reply.generated_tokens)
    print("Attempts:", reply.attempts)

    print("\n=== STORAGE ===")

    print("Saved to:", output_path)


if __name__ == "__main__":
    main()