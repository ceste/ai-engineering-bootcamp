"""Load and transform business configuration for ticket triage."""

import hashlib
import re

from dataclasses import dataclass
from pathlib import Path

import yaml


DEFAULT_CONFIG_DIRECTORY = (
    Path(__file__).resolve().parents[2] / "config"
)


@dataclass(frozen=True)
class BusinessConfig:
    """Represent business configuration for ticket classification."""

    config_version: str
    industry: str
    categories: list[str]
    definitions: dict[str, str]
    rules: list[str]
    config_hash: str

    def to_prompt_variables(self) -> dict[str, str]:
        """Convert business configuration into prompt variables."""

        categories = "\n".join(
            f"- {category}"
            for category in self.categories
        )

        definitions = "\n".join(
            f"{category}: {definition}"
            for category, definition in self.definitions.items()
        )

        rules = "\n".join(
            f"{index}. {rule}"
            for index, rule in enumerate(
                self.rules,
                start=1,
            )
        )

        return {
            "industry": self.industry,
            "categories": categories,
            "definitions": definitions,
            "rules": rules,
        }


def validate_config(config: dict) -> None:
    """Validate the required business configuration fields."""

    required_fields = {
        "config_version",
        "industry",
        "categories",
        "definitions",
        "rules",
    }

    missing_fields = required_fields - set(config)

    if missing_fields:

        missing = ", ".join(sorted(missing_fields))

        raise ValueError(
            f"Missing configuration fields: {missing}"
        )

    for field in ("config_version", "industry"):

        if not isinstance(config[field], str):
            raise ValueError(
                f"{field} must be a string."
            )

        if not config[field].strip():
            raise ValueError(
                f"{field} cannot be empty."
            )

    categories = config["categories"]

    if not isinstance(categories, list) or not categories:
        raise ValueError(
            "Categories must be a non-empty list."
        )

    if not all(
        isinstance(category, str) and category.strip()
        for category in categories
    ):
        raise ValueError(
            "Every category must be a non-empty string."
        )

    if len(categories) != len(set(categories)):
        raise ValueError(
            "Duplicate categories are not allowed."
        )

    definitions = config["definitions"]

    if not isinstance(definitions, dict):
        raise ValueError(
            "Definitions must be a dictionary."
        )

    if set(categories) != set(definitions):
        raise ValueError(
            "Categories and definition keys must match."
        )

    if not all(
        isinstance(value, str) and value.strip()
        for value in definitions.values()
    ):
        raise ValueError(
            "Every definition must be a non-empty string."
        )

    rules = config["rules"]

    if not isinstance(rules, list) or not rules:
        raise ValueError(
            "Rules must be a non-empty list."
        )

    if not all(
        isinstance(rule, str) and rule.strip()
        for rule in rules
    ):
        raise ValueError(
            "Every rule must be a non-empty string."
        )


def load_config(
    name: str,
    config_directory: Path | None = None,
) -> BusinessConfig:
    """Load and validate a YAML business configuration."""

    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError(
            f"Invalid configuration name: {name}"
        )

    if config_directory is None:
        config_directory = DEFAULT_CONFIG_DIRECTORY

    path = Path(config_directory) / f"{name}.yaml"

    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    content = path.read_text(encoding="utf-8")

    try:
        config = yaml.safe_load(content)

    except yaml.YAMLError as error:

        raise ValueError(
            f"Invalid YAML configuration: {path}"
        ) from error

    if not isinstance(config, dict):
        raise ValueError(
            "Configuration must contain a dictionary."
        )

    validate_config(config)

    config_hash = hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()

    return BusinessConfig(
        config_version=config["config_version"],
        industry=config["industry"],
        categories=config["categories"],
        definitions=config["definitions"],
        rules=config["rules"],
        config_hash=config_hash,
    )