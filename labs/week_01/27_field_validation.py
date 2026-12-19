"""Explore Literal, Enum, Field and custom Pydantic validation."""

from enum import Enum
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)


class Category(str, Enum):
    """Supported customer complaint categories."""

    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    OTHER = "other"


class Priority(str, Enum):
    """Supported ticket priority levels."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class LiteralClassification(BaseModel):
    """Restrict classification using Literal."""

    category: Literal[
        "billing",
        "technical",
        "account",
        "other",
    ]

    priority: Literal[
        "low",
        "medium",
        "high",
    ]


class TicketClassification(BaseModel):
    """Validate structured ticket classification."""

    model_config = ConfigDict(
        extra="forbid",
    )

    ticket_id: str = Field(
        pattern=r"^T[0-9]{3}$",
        description="Ticket identifier such as T001.",
    )

    category: Category

    priority: Priority

    requires_human_escalation: bool = Field(
        strict=True,
    )

    confidence: float = Field(
        ge=0.0,
        le=1.0,
        strict=True,
    )

    summary: str = Field(
        min_length=10,
        max_length=200,
    )

    retry_count: int = Field(
        default=0,
        ge=0,
        le=5,
        strict=True,
    )

    customer_id: int = Field(gt=0, strict=True)
    customer_segment: Literal["prepaid", "postpaid", "enterprise"]
    affected_users: int = Field(ge=1, le=1_000_000, strict=True)
    resolution_hours: int | None = Field(
        default=None,
        ge=0,
        le=720,
        strict=True,
    )


    @field_validator("summary", mode="before")
    @classmethod
    def clean_summary(cls, value: object) -> object:
        """Remove surrounding whitespace before validation."""

        if isinstance(value, str):
            return value.strip()

        return value


def demonstrate_literal() -> None:
    """Demonstrate allowed values using Literal."""

    print("\n=== 1. LITERAL VALIDATION ===")

    examples = [
        "billing",
        "technical",
        "account",
        "other",
        "banana",
        "BILLING",
        "payment",
    ]

    for category in examples:

        try:

            result = LiteralClassification(
                category=category,
                priority="high",
            )

            print(f"{result.category:<15} ACCEPTED")

        except ValidationError as error:

            print(f"{category:<15} REJECTED")

            print(error.errors()[0]["msg"])


def demonstrate_enum() -> None:
    """Explore enumeration names and values."""

    print("\n=== 2. ENUM BASICS ===")

    print("Enum member:", Category.BILLING)

    print("Member name:", Category.BILLING.name)

    print("Member value:", Category.BILLING.value)

    print("Member type:", type(Category.BILLING))

    print(
        "Equal to string:",
        Category.BILLING == "billing",
    )

    print("\nAvailable categories:")

    for category in Category:

        print(
            f"{category.name:<15} {category.value}"
        )

    print("\nAvailable priorities:")

    for priority in Priority:

        print(
            f"{priority.name:<15} {priority.value}"
        )


def get_valid_ticket() -> dict:
    """Return a valid synthetic ticket."""

    # return {
    #     "ticket_id": "T001",
    #     "category": "billing",
    #     "priority": "high",
    #     "requires_human_escalation": True,
    #     "confidence": 0.95,
    #     "summary": "Customer was charged twice.",
    #     "retry_count": 0,
    # }

    return {
        "ticket_id": "T001",
        "category": "billing",
        "priority": "high",
        "requires_human_escalation": True,
        "confidence": 0.95,
        "summary": "Customer was charged twice.",
        "retry_count": 0,
        "customer_id": 1001,
        "customer_segment": "prepaid",
        "affected_users": 1,
        "resolution_hours": 24,
    }


def demonstrate_valid_ticket() -> None:
    """Validate a complete ticket."""

    print("\n=== 3. VALID TICKET ===")

    data = get_valid_ticket()

    ticket = TicketClassification.model_validate(
        data
    )

    print("Validated object:")
    print(ticket)

    print("\nCategory:", ticket.category)

    print("Category value:", ticket.category.value)

    print("Priority:", ticket.priority)

    print("Priority value:", ticket.priority.value)

    print("\nSerialized JSON:")

    print(ticket.model_dump_json(indent=4))


def demonstrate_field_constraints() -> None:
    """Test invalid values against individual constraints."""

    print("\n=== 4. FIELD CONSTRAINTS ===")

    scenarios = [
        ("Invalid category", "category", "banana"),

        ("Invalid priority", "priority", "urgent"),

        ("Negative retry count", "retry_count", -5),

        ("Excessive retry count", "retry_count", 10),

        ("Negative confidence", "confidence", -0.1),

        ("Excessive confidence", "confidence", 1.5),

        ("Invalid ticket ID", "ticket_id", "ABC123"),

        ("Short summary", "summary", "Help"),

        ("Long summary", "summary", "A" * 201),

        ("Whitespace summary", "summary", " " * 20),

        (
            "String boolean",
            "requires_human_escalation",
            "false",
        ),

        ("String retry count", "retry_count", "3"),
    ]

    for name, field, value in scenarios:

        data = get_valid_ticket()

        data[field] = value

        print(f"\n--- {name} ---")

        try:

            ticket = TicketClassification.model_validate(
                data
            )

            print("Validation: SUCCESS")

            print(ticket)

        except ValidationError as error:

            print("Validation: FAILED")

            for issue in error.errors():

                print("Field:", issue["loc"])
                print("Type:", issue["type"])
                print("Reason:", issue["msg"])


def demonstrate_boundary_values() -> None:
    """Test values on and around constraint boundaries."""

    print("\n=== 5. BOUNDARY VALUES ===")

    values = [
        -0.01,
        0.0,
        0.01,
        0.50,
        0.99,
        1.0,
        1.01,
    ]

    for value in values:

        data = get_valid_ticket()

        data["confidence"] = value

        try:

            TicketClassification.model_validate(data)

            print(f"{value:>6.2f}  ACCEPTED")

        except ValidationError:

            print(f"{value:>6.2f}  REJECTED")


def demonstrate_custom_validator() -> None:
    """Demonstrate automatic whitespace normalization."""

    print("\n=== 6. CUSTOM VALIDATOR ===")

    data = get_valid_ticket()

    data["summary"] = (
        "     Customer was charged twice.     "
    )

    print("Original:", repr(data["summary"]))

    ticket = TicketClassification.model_validate(
        data
    )

    print("Cleaned:", repr(ticket.summary))


def demonstrate_schema_limitations() -> None:
    """Demonstrate a semantically incorrect valid response."""

    print("\n=== 7. SEMANTIC LIMITATIONS ===")

    data = get_valid_ticket()

    data["category"] = "technical"

    ticket = TicketClassification.model_validate(
        data
    )

    print("Validation: SUCCESS")

    print(ticket.model_dump_json(indent=4))

    print("\nExpected category: billing")

    print("Predicted category:", ticket.category.value)

    print(
        "Correct:",
        ticket.category == Category.BILLING,
    )


def main() -> None:
    """Run all field validation experiments."""

    demonstrate_literal()

    demonstrate_enum()

    demonstrate_valid_ticket()

    demonstrate_field_constraints()

    demonstrate_boundary_values()

    demonstrate_custom_validator()

    demonstrate_schema_limitations()


if __name__ == "__main__":
    main()