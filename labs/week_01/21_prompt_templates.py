"""Demonstrate prompt templates, versioning and content hashes."""

import hashlib

from dataclasses import dataclass

from ticket_triage.ollama_client import OllamaClient


MODEL = "qwen3:4b-instruct"


@dataclass(frozen=True)
class PromptTemplate:
    """Represent a versioned prompt template."""

    name: str
    version: str
    description: str
    template: str

    def render(self, **variables: str) -> str:
        """Render the template using supplied variables."""

        return self.template.format(**variables).strip()

    @property
    def template_hash(self) -> str:
        """Return the SHA-256 digest of the template."""

        return hashlib.sha256(
            self.template.encode("utf-8")
        ).hexdigest()


PROMPT_REGISTRY = {
    "v1.0.0": PromptTemplate(
        name="ticket_classifier",
        version="v1.0.0",
        description="Basic zero-shot classification",
        template="""
You are a {industry} customer support classifier.

Classify the customer ticket into one category.

Available categories:
{categories}

Return only the lowercase category name.
""".strip(),
    ),

    "v1.1.0": PromptTemplate(
        name="ticket_classifier",
        version="v1.1.0",
        description="Add explicit category definitions",
        template="""
You are a {industry} customer support classifier.

Classify the customer ticket into one category.

Available categories:
{categories}

Category definitions:
{definitions}

Return only the lowercase category name.
""".strip(),
    ),

    "v1.2.0": PromptTemplate(
        name="ticket_classifier",
        version="v1.2.0",
        description="Add category definitions and decision rules",
        template="""
You are a {industry} customer support classifier.

Classify the customer ticket into one category.

Available categories:
{categories}

Category definitions:
{definitions}

Decision rules:
{rules}

Return only the lowercase category name.
Do not provide explanations.
""".strip(),
    ),
}


PROMPT_VARIABLES = {
    "industry": "telecommunications",
    # "industry": "digital banking",

    "categories": """
- billing
- technical
- account
- other
""".strip(),

    "definitions": """
billing: Payments, incorrect charges and refunds.
technical: Connectivity and service performance.
account: Login, authentication and account suspension.
other: General inquiries.
""".strip(),

    "rules": """
1. Prioritize the primary unresolved customer problem.
2. Login and authentication problems belong to account.
3. Successful payment without service belongs to technical.
4. Explicit refund requests belong to billing.
5. Unspecified failures belong to technical.
""".strip(),
}


def get_prompt(version: str) -> PromptTemplate:
    """Retrieve a prompt template by version."""

    if version not in PROMPT_REGISTRY:
        raise ValueError(
            f"Unknown prompt version: {version}"
        )

    return PROMPT_REGISTRY[version]


def calculate_hash(text: str) -> str:
    """Calculate the content hash of a string."""

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def build_messages(
    system_prompt: str,
    ticket: str,
) -> list[dict[str, str]]:
    """Build the system and user messages."""

    return [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": ticket,
        },
    ]


def inspect_registry() -> None:
    """Display available prompt versions."""

    print("\n=== PROMPT REGISTRY ===")

    for prompt in PROMPT_REGISTRY.values():

        print(f"\nName: {prompt.name}")
        print(f"Version: {prompt.version}")
        print(f"Description: {prompt.description}")
        print(f"Template hash: {prompt.template_hash[:12]}")


def main() -> None:
    """Run inference using multiple prompt versions."""

    client = OllamaClient(
        base_url="http://localhost:11434",
        model=MODEL,
        timeout=60,
        max_retries=2,
    )

    ticket = (
        "I cannot log in after purchasing "
        "a new internet package."
    )

    inspect_registry()

    print("\n=== PROMPT VERSION EXPERIMENT ===")

    print(f"Model: {MODEL}")
    print(f"Ticket: {ticket}")

    for version in PROMPT_REGISTRY:

        prompt = get_prompt(version)

        rendered_prompt = prompt.render(
            **PROMPT_VARIABLES
        )

        rendered_hash = calculate_hash(
            rendered_prompt
        )

        messages = build_messages(
            system_prompt=rendered_prompt,
            ticket=ticket,
        )

        print("\n" + "=" * 70)

        print(f"Version: {prompt.version}")

        print(
            f"Description: {prompt.description}"
        )

        print(
            f"Template hash: {prompt.template_hash[:12]}"
        )

        print(
            f"Rendered hash: {rendered_hash[:12]}"
        )

        print(
            f"Prompt characters: {len(rendered_prompt)}"
        )

        print("\n--- RENDERED PROMPT ---")

        print(rendered_prompt)

        reply = client.chat(
            messages,
            temperature=0.0,
            max_tokens=32,
        )

        print("\n--- INFERENCE RESULT ---")

        print(f"Prediction: {reply.text!r}")
        print(f"Generated tokens: {reply.generated_tokens}")
        print(f"Latency: {reply.elapsed_s:.3f}s")

        print("=" * 70)


if __name__ == "__main__":
    main()