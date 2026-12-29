from ticket_triage.classifier import TicketClassifier
from ticket_triage.rule_classifier import RuleBasedClassifier
from ticket_triage.hybrid import HybridClassifier
from ticket_triage.ollama_client import OllamaClient


def create_classifier(
    engine: str,
    *,
    model: str = "qwen3:4b-instruct",
    prompt_version: str = "v2.2.0",
):
    if engine not in {"rule", "llm", "hybrid"}:
        raise ValueError(f"Unsupported engine: {engine}")

    if engine == "rule":
        return RuleBasedClassifier()

    classifier = TicketClassifier(
        client=OllamaClient(
            model=model,
            max_retries=0,
        ),
        prompt_version=prompt_version,
    )

    if engine == "llm":
        return classifier

    return HybridClassifier(
        classifier,
        RuleBasedClassifier(),
    )