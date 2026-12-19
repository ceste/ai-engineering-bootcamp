import os


def parse_bool(value: str) -> bool:
    """Convert a true or false string into a Boolean."""

    normalized = value.strip().lower()

    if normalized == "true":
        return True

    if normalized == "false":
        return False

    raise ValueError(f"Invalid Boolean value: {value!r}")


def load_config() -> dict[str, str | int | float | bool]:
    """Load and validate the local LLM configuration."""

    base_url = os.getenv(
        "TRIAGE_BASE_URL",
        "http://localhost:11434",
    ).strip()

    model = os.getenv(
        "TRIAGE_MODEL",
        "qwen3:4b",
    ).strip()

    temperature = float(
        os.getenv("TRIAGE_TEMPERATURE", "0.0")
    )

    max_tokens = int(
        os.getenv("TRIAGE_MAX_TOKENS", "256")
    )

    thinking = parse_bool(
        os.getenv("TRIAGE_THINKING", "false")
    )

    timeout = int(
        os.getenv("TRIAGE_TIMEOUT", "60")
    )

    top_p = float(
        os.getenv("TRIAGE_TOP_P", "0.9")
    )

    try:
        max_retries = int(
            os.getenv("TRIAGE_MAX_RETRIES", "2")
        )

    except ValueError as error:
        raise ValueError(
            "TRIAGE_MAX_RETRIES must be an integer."
        ) from error

    if not base_url:
        raise ValueError("Base URL cannot be empty.")

    if not model:
        raise ValueError("Model name cannot be empty.")

    if not 0.0 <= temperature <= 2.0:
        raise ValueError(
            "Temperature must be between 0.0 and 2.0."
        )

    if max_tokens <= 0:
        raise ValueError("Max tokens must be positive.")

    if timeout <= 0:
        raise ValueError("Timeout must be positive.")

    if not 0.0 <= top_p <= 1.0:
        raise ValueError(
            "TRIAGE_TOP_P must be between 0 and 1."
        )

    if max_retries < 0:
        raise ValueError(
            "TRIAGE_MAX_RETRIES must be zero or greater."
        )

    return {
        "base_url": base_url,
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "thinking": thinking,
        "timeout": timeout,
        "top_p": top_p,
        "max_retries": max_retries,
    }


def main() -> None:
    """Display validated, non-sensitive configuration."""

    config = load_config()

    print("=== LLM Configuration ===")

    for key, value in config.items():
        print(
            f"{key:<15} "
            f"{str(value):<25} "
            f"({type(value).__name__})"
        )


if __name__ == "__main__":
    main()