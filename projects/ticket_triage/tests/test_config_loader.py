"""Automated tests for business configuration loading."""

import hashlib

from pathlib import Path

import pytest
import yaml

from ticket_triage.config_loader import (
    BusinessConfig,
    load_config,
    validate_config,
)


@pytest.fixture
def valid_config() -> dict:
    """Return a fresh valid business configuration."""

    return {
        "config_version": "1.0.0",
        "industry": "telecommunications",

        "categories": [
            "billing",
            "technical",
        ],

        "definitions": {
            "billing": "Payment issues.",
            "technical": "Network issues.",
        },

        "rules": [
            "Classify the main issue.",
            "Return one category.",
        ],
    }


@pytest.fixture
def config_file(
    tmp_path: Path,
    valid_config: dict,
) -> Path:
    """Create a temporary valid YAML configuration."""

    path = tmp_path / "telecommunications.yaml"

    content = yaml.safe_dump(
        valid_config,
        sort_keys=False,
    )

    path.write_text(
        content,
        encoding="utf-8",
    )

    return path


def test_load_valid_config(config_file: Path) -> None:
    """Verify that a valid configuration can be loaded."""

    config = load_config(
        "telecommunications",
        config_directory=config_file.parent,
    )

    assert isinstance(config, BusinessConfig)

    assert config.config_version == "1.0.0"

    assert config.industry == "telecommunications"

    assert config.categories == [
        "billing",
        "technical",
    ]

    assert config.definitions["billing"] == "Payment issues."

    assert len(config.rules) == 2


def test_prompt_variable_conversion(
    config_file: Path,
) -> None:
    """Verify conversion into formatted prompt variables."""

    config = load_config(
        "telecommunications",
        config_directory=config_file.parent,
    )

    variables = config.to_prompt_variables()

    assert variables["industry"] == "telecommunications"

    assert variables["categories"] == (
        "- billing\n"
        "- technical"
    )

    assert variables["definitions"] == (
        "billing: Payment issues.\n"
        "technical: Network issues."
    )

    assert variables["rules"] == (
        "1. Classify the main issue.\n"
        "2. Return one category."
    )

    assert all(
        isinstance(value, str)
        for value in variables.values()
    )


def test_config_hash(config_file: Path) -> None:
    """Verify that the configuration hash matches its content."""

    config = load_config(
        "telecommunications",
        config_directory=config_file.parent,
    )

    content = config_file.read_text(
        encoding="utf-8"
    )

    expected_hash = hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()

    assert config.config_hash == expected_hash


def test_missing_config_file(tmp_path: Path) -> None:
    """Reject a configuration file that does not exist."""

    with pytest.raises(
        FileNotFoundError,
        match="Configuration file not found",
    ):

        load_config(
            "telecommunications",
            config_directory=tmp_path,
        )


def test_invalid_yaml(tmp_path: Path) -> None:
    """Reject malformed YAML."""

    path = tmp_path / "telecommunications.yaml"

    path.write_text(
        "categories: [billing, technical",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Invalid YAML configuration",
    ):

        load_config(
            "telecommunications",
            config_directory=tmp_path,
        )


@pytest.mark.parametrize(
    "field",
    [
        "config_version",
        "industry",
        "categories",
        "definitions",
        "rules",
    ],
)
def test_missing_required_field(
    valid_config: dict,
    field: str,
) -> None:
    """Reject configurations missing mandatory fields."""

    del valid_config[field]

    with pytest.raises(
        ValueError,
        match="Missing configuration fields",
    ):

        validate_config(valid_config)


def test_duplicate_categories(valid_config: dict) -> None:
    """Reject duplicate category names."""

    valid_config["categories"].append("billing")

    with pytest.raises(
        ValueError,
        match="Duplicate categories",
    ):

        validate_config(valid_config)


def test_missing_category_definition(
    valid_config: dict,
) -> None:
    """Reject categories without corresponding definitions."""

    valid_config["categories"].append("fraud")

    with pytest.raises(
        ValueError,
        match="Categories and definition keys must match",
    ):

        validate_config(valid_config)


def test_empty_rules(valid_config: dict) -> None:
    """Reject an empty list of business rules."""

    valid_config["rules"] = []

    with pytest.raises(
        ValueError,
        match="Rules must be a non-empty list",
    ):

        validate_config(valid_config)


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("industry", 123),
        ("industry", ""),
        ("config_version", None),
        ("categories", "billing"),
        ("categories", []),
        ("categories", ["billing", None]),
        ("definitions", []),
        ("rules", "Classify the ticket."),
        ("rules", ["Valid rule", ""]),
    ],
)
def test_invalid_field_values(
    valid_config: dict,
    field: str,
    invalid_value: object,
) -> None:
    """Reject invalid field types and empty values."""

    valid_config[field] = invalid_value

    with pytest.raises(ValueError):

        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_name",
    [
        "",
        "Telecommunications",
        "invalid name",
        "config.yaml",
        "123config",
    ],
)
def test_invalid_config_name(
    tmp_path: Path,
    invalid_name: str,
) -> None:
    """Reject unsupported configuration names."""

    with pytest.raises(
        ValueError,
        match="Invalid configuration name",
    ):

        load_config(
            invalid_name,
            config_directory=tmp_path,
        )