"""Automated tests for prompt loading and rendering."""

import hashlib

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from ticket_triage.config_loader import load_config
from ticket_triage.prompt_loader import (
    PromptLoader,
    PromptTemplate,
)


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def sample_prompt() -> PromptTemplate:
    """Return a simple prompt template."""

    return PromptTemplate(
        name="classification",
        version="v1.0.0",
        template=(
            "Industry: {industry}\n"
            "Categories: {categories}"
        ),
    )


@pytest.fixture
def prompt_directory(tmp_path: Path) -> Path:
    """Create temporary prompt documents."""

    directory = tmp_path / "classification"

    directory.mkdir()

    templates = {
        "v1.0.0": "Classify {ticket}.",
        "v1.2.0": "Classify {ticket} into {categories}.",
        "v1.10.0": "Classify {ticket} using {rules}.",
    }

    for version, content in templates.items():

        path = directory / f"{version}.txt"

        path.write_text(
            content,
            encoding="utf-8",
        )

    return tmp_path


# ============================================================
# PromptTemplate unit tests
# ============================================================


def test_required_variables(
    sample_prompt: PromptTemplate,
) -> None:
    """Identify required template placeholders."""

    assert sample_prompt.required_variables == {
        "industry",
        "categories",
    }


def test_render_prompt(
    sample_prompt: PromptTemplate,
) -> None:
    """Render a prompt using valid variables."""

    rendered = sample_prompt.render(
        industry="telecommunications",
        categories="billing, technical",
    )

    expected = (
        "Industry: telecommunications\n"
        "Categories: billing, technical"
    )

    assert rendered == expected


def test_missing_prompt_variable(
    sample_prompt: PromptTemplate,
) -> None:
    """Reject missing template variables."""

    with pytest.raises(
        ValueError,
        match="Missing prompt variables: categories",
    ):

        sample_prompt.render(
            industry="telecommunications",
        )


def test_extra_prompt_variable(
    sample_prompt: PromptTemplate,
) -> None:
    """Allow additional unused business variables."""

    rendered = sample_prompt.render(
        industry="telecommunications",
        categories="billing, technical",
        rules="Return one category.",
    )

    assert rendered == (
        "Industry: telecommunications\n"
        "Categories: billing, technical"
    )


def test_template_hash(
    sample_prompt: PromptTemplate,
) -> None:
    """Verify the template content digest."""

    expected_hash = hashlib.sha256(
        sample_prompt.template.encode("utf-8")
    ).hexdigest()

    assert sample_prompt.template_hash == expected_hash


def test_template_hash_changes(
    sample_prompt: PromptTemplate,
) -> None:
    """Verify that content changes affect the hash."""

    modified_prompt = PromptTemplate(
        name="classification",
        version="v1.0.0",
        template=sample_prompt.template + "!",
    )

    assert (
        sample_prompt.template_hash
        != modified_prompt.template_hash
    )


def test_template_is_frozen(
    sample_prompt: PromptTemplate,
) -> None:
    """Prevent reassignment of template attributes."""

    with pytest.raises(FrozenInstanceError):

        sample_prompt.version = "v2.0.0"


def test_repeated_placeholders() -> None:
    """Return unique names for repeated placeholders."""

    prompt = PromptTemplate(
        name="classification",
        version="v1.0.0",
        template="{industry} support for {industry}.",
    )

    assert prompt.required_variables == {"industry"}


# ============================================================
# PromptLoader unit tests
# ============================================================


def test_load_existing_prompt(
    prompt_directory: Path,
) -> None:
    """Load an existing prompt document."""

    loader = PromptLoader(prompt_directory)

    prompt = loader.load(
        "classification",
        "v1.0.0",
    )

    assert isinstance(prompt, PromptTemplate)

    assert prompt.name == "classification"

    assert prompt.version == "v1.0.0"

    assert prompt.template == "Classify {ticket}."


def test_missing_prompt(
    prompt_directory: Path,
) -> None:
    """Reject a nonexistent prompt version."""

    loader = PromptLoader(prompt_directory)

    with pytest.raises(
        FileNotFoundError,
        match="Prompt template not found",
    ):

        loader.load(
            "classification",
            "v9.9.9",
        )


def test_missing_prompt_directory(
    tmp_path: Path,
) -> None:
    """Reject a nonexistent root directory."""

    missing_directory = tmp_path / "missing"

    with pytest.raises(
        FileNotFoundError,
        match="Prompt directory not found",
    ):

        PromptLoader(missing_directory)


def test_empty_prompt(
    prompt_directory: Path,
) -> None:
    """Reject empty prompt documents."""

    path = (
        prompt_directory
        / "classification"
        / "v2.0.0.txt"
    )

    path.write_text(
        "   \n",
        encoding="utf-8",
    )

    loader = PromptLoader(prompt_directory)

    with pytest.raises(
        ValueError,
        match="Prompt template is empty",
    ):

        loader.load(
            "classification",
            "v2.0.0",
        )


def test_version_sorting(
    prompt_directory: Path,
) -> None:
    """Sort versions using numerical ordering."""

    loader = PromptLoader(prompt_directory)

    versions = loader.list_versions(
        "classification"
    )

    assert versions == [
        "v1.0.0",
        "v1.2.0",
        "v1.10.0",
    ]


def test_missing_prompt_category(
    prompt_directory: Path,
) -> None:
    """Reject a missing prompt category."""

    loader = PromptLoader(prompt_directory)

    with pytest.raises(
        FileNotFoundError,
        match="Prompt category not found",
    ):

        loader.list_versions("routing")


@pytest.mark.parametrize(
    "invalid_version",
    [
        "",
        "latest",
        "1.0.0",
        "v1",
        "v1.2",
        "v1.2.3.txt",
    ],
)
def test_invalid_prompt_version(
    prompt_directory: Path,
    invalid_version: str,
) -> None:
    """Reject unsupported prompt version formats."""

    loader = PromptLoader(prompt_directory)

    with pytest.raises(
        ValueError,
        match="Invalid prompt version",
    ):

        loader.load(
            "classification",
            invalid_version,
        )


@pytest.mark.parametrize(
    "invalid_name",
    [
        "",
        "Classification",
        "invalid name",
        "123classification",
    ],
)
def test_invalid_prompt_name(
    prompt_directory: Path,
    invalid_name: str,
) -> None:
    """Reject unsupported prompt names."""

    loader = PromptLoader(prompt_directory)

    with pytest.raises(
        ValueError,
        match="Invalid prompt name",
    ):

        loader.load(
            invalid_name,
            "v1.0.0",
        )


# ============================================================
# Integration tests
# ============================================================


@pytest.mark.parametrize(
    ("version", "expected_characters", "expected_hash"),
    [
        ("v1.0.0", 211, "c47fe42fb990"),
        ("v1.1.0", 414, "a8f8e6dff16d"),
        ("v1.2.0", 723, "700366b33ede"),
        # ("v1.2.0", 724, "700366b33ede"),
    ],
)
def test_real_prompt_rendering(
    version: str,
    expected_characters: int,
    expected_hash: str,
) -> None:
    """Verify the approved telecommunications prompt snapshots."""

    config = load_config("telecommunications")

    loader = PromptLoader()

    prompt = loader.load(
        "classification",
        version,
    )

    rendered = prompt.render(
        **config.to_prompt_variables()
    )

    rendered_hash = hashlib.sha256(
        rendered.encode("utf-8")
    ).hexdigest()

    assert len(rendered) == expected_characters

    assert rendered_hash.startswith(expected_hash)