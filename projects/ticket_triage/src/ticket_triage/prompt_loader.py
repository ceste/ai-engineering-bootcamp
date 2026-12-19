"""Load, inspect and render versioned prompt templates."""

import hashlib
import re

from dataclasses import dataclass
from pathlib import Path
from string import Formatter


DEFAULT_PROMPT_DIRECTORY = (
    Path(__file__).resolve().parents[2] / "prompts"
)


@dataclass(frozen=True)
class PromptTemplate:
    """Represent a versioned prompt template."""

    name: str
    version: str
    template: str

    @property
    def template_hash(self) -> str:
        """Return the SHA-256 digest of the template."""

        return hashlib.sha256(
            self.template.encode("utf-8")
        ).hexdigest()

    @property
    def required_variables(self) -> set[str]:
        """Return all required template placeholders."""

        formatter = Formatter()

        return {
            field_name
            for _, field_name, _, _ in formatter.parse(
                self.template
            )
            if field_name is not None
        }

    def render(self, **variables: str) -> str:
        """Render the template after validating placeholders."""

        supplied_variables = set(variables)

        missing_variables = (
            self.required_variables - supplied_variables
        )

        if missing_variables:

            missing = ", ".join(
                sorted(missing_variables)
            )

            raise ValueError(
                f"Missing prompt variables: {missing}"
            )

        return self.template.format(**variables).strip()


class PromptLoader:
    """Load versioned prompt templates from the filesystem."""

    def __init__(
        self,
        prompt_directory: Path | None = None,
    ) -> None:

        if prompt_directory is None:
            prompt_directory = DEFAULT_PROMPT_DIRECTORY

        self.prompt_directory = Path(
            prompt_directory
        ).resolve()

        if not self.prompt_directory.is_dir():

            raise FileNotFoundError(
                f"Prompt directory not found: "
                f"{self.prompt_directory}"
            )

    @staticmethod
    def _validate_name(name: str) -> None:
        """Validate the prompt directory name."""

        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):

            raise ValueError(
                f"Invalid prompt name: {name}"
            )

    @staticmethod
    def _validate_version(version: str) -> None:
        """Validate the prompt version format."""

        if not re.fullmatch(r"v\d+\.\d+\.\d+", version):

            raise ValueError(
                f"Invalid prompt version: {version}"
            )

    def load(
        self,
        name: str,
        version: str,
    ) -> PromptTemplate:
        """Load a prompt template by name and version."""

        self._validate_name(name)
        self._validate_version(version)

        path = (
            self.prompt_directory
            / name
            / f"{version}.txt"
        )

        if not path.is_file():

            raise FileNotFoundError(
                f"Prompt template not found: {path}"
            )

        template = path.read_text(
            encoding="utf-8"
        ).strip()

        if not template:

            raise ValueError(
                f"Prompt template is empty: {path}"
            )

        return PromptTemplate(
            name=name,
            version=version,
            template=template,
        )

    def list_versions(
        self,
        name: str,
    ) -> list[str]:
        """Return available prompt versions."""

        self._validate_name(name)

        directory = self.prompt_directory / name

        if not directory.is_dir():

            raise FileNotFoundError(
                f"Prompt category not found: {directory}"
            )

        versions = [
            path.stem
            for path in directory.glob("v*.txt")
            if path.is_file()
            and re.fullmatch(
                r"v\d+\.\d+\.\d+",
                path.stem,
            )
        ]

        return sorted(
            versions,
            key=lambda version: tuple(
                int(part)
                for part in version[1:].split(".")
            ),
        )