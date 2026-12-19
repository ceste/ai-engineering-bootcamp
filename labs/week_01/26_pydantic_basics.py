"""Explore Pydantic models and runtime data validation."""

from pydantic import BaseModel, ConfigDict, ValidationError


class TicketClassification(BaseModel):
    """Basic ticket classification model."""

    category: str
    priority: str
    requires_human_escalation: bool


class StrictTicketClassification(BaseModel):
    """Ticket classification with strict validation."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
    )

    category: str
    priority: str
    requires_human_escalation: bool


class SupportTicket(BaseModel):
    """Support ticket with required and default fields."""

    ticket_id: str
    description: str
    customer_id: int

    priority: str = "medium"

    assigned_agent: str | None = None

    resolved: bool = False

    
    customer_name: str | None = None
    retry_count : int = 0


def demonstrate_model_creation() -> None:
    """Create a Pydantic object directly."""

    print("\n=== 1. MODEL CREATION ===")

    ticket = TicketClassification(
        category="billing",
        priority="high",
        requires_human_escalation=True,
    )

    print("Object:", ticket)
    print("Object type:", type(ticket))

    print("\nCategory:", ticket.category)
    print("Priority:", ticket.priority)

    print(
        "Escalation:",
        ticket.requires_human_escalation,
    )


def demonstrate_dictionary_validation() -> None:
    """Validate a Python dictionary."""

    print("\n=== 2. DICTIONARY VALIDATION ===")

    data = {
        "category": "technical",
        "priority": "medium",
        "requires_human_escalation": False,
    }

    print("Input:", data)
    print("Input type:", type(data))

    ticket = TicketClassification.model_validate(
        data
    )

    print("\nValidated object:", ticket)
    print("Output type:", type(ticket))


def demonstrate_json_validation() -> None:
    """Parse and validate a JSON string."""

    print("\n=== 3. JSON VALIDATION ===")

    raw_response = """
    {
        "category": "account",
        "priority": "high",
        "requires_human_escalation": true
    }
    """

    print("Raw response:", raw_response)
    print("Input type:", type(raw_response))

    ticket = TicketClassification.model_validate_json(
        raw_response
    )

    print("\nValidated object:", ticket)
    print("Output type:", type(ticket))

    print("\nCategory:", ticket.category)

    print(
        "Escalation type:",
        type(ticket.requires_human_escalation),
    )


def demonstrate_serialization() -> None:
    """Convert a Pydantic object into other representations."""

    print("\n=== 4. SERIALIZATION ===")

    ticket = TicketClassification(
        category="billing",
        priority="high",
        requires_human_escalation=True,
    )

    dictionary = ticket.model_dump()

    json_text = ticket.model_dump_json(
        indent=4
    )

    print("Dictionary:")
    print(dictionary)
    print(type(dictionary))

    print("\nJSON:")
    print(json_text)
    print(type(json_text))


def demonstrate_default_values() -> None:
    """Demonstrate required, nullable and default fields."""

    print("\n=== 5. DEFAULT VALUES ===")

    base_data = {
        "ticket_id": "T001",
        "description": "My internet is very slow.",
    }

    scenarios = {
        "Missing customer ID": {},

        "Valid customer ID": {
            "customer_id": 12345,
        },

        "Customer ID as string": {
            "customer_id": "12345",
        },

        "Nullable customer name": {
            "customer_id": 12345,
            "customer_name": None,
        },

        "Missing retry count": {
            "customer_id": 12345,
            "customer_name": "Chandra",
        },

        "Negative retry count": {
            "customer_id": 12345,
            "retry_count": -5,
        },
    }

    for name, values in scenarios.items():

        print(f"\n--- {name} ---")

        data = {
            **base_data,
            **values,
        }

        print("Input:", data)

        try:

            ticket = SupportTicket.model_validate(data)

            print("Validation: SUCCESS")

            print(ticket.model_dump_json(indent=4))

            print(
                "Customer ID type:",
                type(ticket.customer_id),
            )

        except ValidationError as error:

            print("Validation: FAILED")

            for issue in error.errors():

                print("Field:", issue["loc"])
                print("Reason:", issue["msg"])


def demonstrate_type_coercion() -> None:
    """Compare default and strict type handling."""

    print("\n=== 6. TYPE COERCION ===")

    data = {
        "category": "billing",
        "priority": "high",
        "requires_human_escalation": "false",
    }

    print("Original input:", data)

    print(
        "Original escalation type:",
        type(data["requires_human_escalation"]),
    )

    ticket = TicketClassification.model_validate(
        data
    )

    print("\nDefault validation:")

    print(ticket)

    print(
        "Converted escalation:",
        ticket.requires_human_escalation,
    )

    print(
        "Converted escalation type:",
        type(ticket.requires_human_escalation),
    )

    print("\nStrict validation:")

    try:

        StrictTicketClassification.model_validate(
            data
        )

    except ValidationError as error:

        print("Validation failed.")
        print(error)


def demonstrate_extra_fields() -> None:
    """Compare default and forbidden extra fields."""

    print("\n=== 7. EXTRA FIELDS ===")

    data = {
        "category": "technical",
        "priority": "medium",
        "requires_human_escalation": False,
        "unexpected_field": "Something unexpected",
    }

    print("Original input:")
    print(data)

    ticket = TicketClassification.model_validate(
        data
    )

    print("\nDefault validation:")
    print(ticket.model_dump())

    print("\nStrict validation:")

    try:

        StrictTicketClassification.model_validate(
            data
        )

    except ValidationError as error:

        print("Validation failed.")
        print(error)


def demonstrate_validation_errors() -> None:
    """Inspect multiple validation failures."""

    print("\n=== 8. VALIDATION ERRORS ===")

    invalid_data = {
        "category": 123,
        "requires_human_escalation": "sometimes",
        "unknown_field": "unexpected",
    }

    try:

        StrictTicketClassification.model_validate(
            invalid_data
        )

    except ValidationError as error:

        print("Validation failed.")

        print(
            "Number of errors:",
            error.error_count(),
        )

        for issue in error.errors():

            print("\nField:", issue["loc"])

            print("Error type:", issue["type"])

            print("Message:", issue["msg"])

            print("Input:", repr(issue["input"]))


def demonstrate_validation_limitations() -> None:
    """Demonstrate the limitations of basic type validation."""

    print("\n=== 9. VALIDATION LIMITATIONS ===")

    data = {
        "category": "banana",
        "priority": "extremely_super_urgent",
        "requires_human_escalation": False,
    }

    ticket = StrictTicketClassification.model_validate(
        data
    )

    print("Validation successful.")

    print(ticket.model_dump_json(indent=4))


def main() -> None:
    """Run all Pydantic demonstrations."""

    demonstrate_model_creation()

    demonstrate_dictionary_validation()

    demonstrate_json_validation()

    demonstrate_serialization()

    demonstrate_default_values()

    demonstrate_type_coercion()

    demonstrate_extra_fields()

    demonstrate_validation_errors()

    demonstrate_validation_limitations()


if __name__ == "__main__":
    main()