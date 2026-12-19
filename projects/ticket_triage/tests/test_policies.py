"""Unit tests for deterministic ticket triage policies."""

import pytest

from ticket_triage.config_loader import load_config

from ticket_triage.policies import (
    LARGE_INCIDENT_THRESHOLD,
    ROUTING_MAP,
    apply_business_rules,
    determine_department,
    validate_business_rules,
)

from ticket_triage.schemas import (
    ModelPrediction,
    TicketContext,
)


# ============================================================
# Shared fixtures
# ============================================================


@pytest.fixture
def normal_context() -> TicketContext:
    """Return a normal customer context."""

    return TicketContext(
        customer_id=1001,
        security_flag=False,
        affected_users=1,
    )


@pytest.fixture
def security_context() -> TicketContext:
    """Return a confirmed security incident."""

    return TicketContext(
        customer_id=1002,
        security_flag=True,
        affected_users=1,
    )


@pytest.fixture
def normal_prediction() -> ModelPrediction:
    """Return a routine model prediction."""

    return ModelPrediction(
        category="technical",
        priority="medium",
        requires_human_escalation=False,
    )


# ============================================================
# Department routing
# ============================================================


@pytest.mark.parametrize(
    "category,expected_department",
    [
        ("billing", "billing_support"),
        ("technical", "technical_support"),
        ("account", "account_support"),
        ("other", "general_support"),
    ],
)
def test_department_routing(
    category,
    expected_department,
) -> None:

    department = determine_department(category)

    assert department == expected_department


@pytest.mark.parametrize(
    "category",
    [
        "fraud",
        "payment",
        "BILLING",
        "",
        "unknown",
    ],
)
def test_unknown_department_category(category) -> None:

    with pytest.raises(
        ValueError,
        match="Unsupported ticket category",
    ):

        determine_department(category)


def test_routing_matches_business_configuration() -> None:

    config = load_config("telecommunications")

    assert set(ROUTING_MAP) == set(config.categories)


def test_routing_matches_prediction_schema() -> None:

    schema = ModelPrediction.model_json_schema()

    categories = schema["properties"]["category"]["enum"]

    assert set(ROUTING_MAP) == set(categories)


# ============================================================
# Normal predictions
# ============================================================


def test_normal_prediction_has_no_violations(
    normal_prediction,
    normal_context,
) -> None:

    violations = validate_business_rules(
        normal_prediction,
        normal_context,
    )

    assert violations == []


def test_normal_prediction_remains_unchanged(
    normal_prediction,
    normal_context,
) -> None:

    final, corrections = apply_business_rules(
        normal_prediction,
        normal_context,
    )

    assert final == normal_prediction
    assert corrections == []


# ============================================================
# R01: High priority requires escalation
# ============================================================


def test_high_priority_requires_escalation(
    normal_context,
) -> None:

    prediction = ModelPrediction(
        category="billing",
        priority="high",
        requires_human_escalation=False,
    )

    violations = validate_business_rules(
        prediction,
        normal_context,
    )

    assert len(violations) == 1
    assert violations[0].startswith("R01:")


def test_high_priority_escalation_correction(
    normal_context,
) -> None:

    prediction = ModelPrediction(
        category="billing",
        priority="high",
        requires_human_escalation=False,
    )

    final, corrections = apply_business_rules(
        prediction,
        normal_context,
    )

    assert final.priority == "high"
    assert final.requires_human_escalation is True

    assert len(corrections) == 1
    assert corrections[0].startswith("R01:")


def test_already_escalated_high_priority(
    normal_context,
) -> None:

    prediction = ModelPrediction(
        category="billing",
        priority="high",
        requires_human_escalation=True,
    )

    final, corrections = apply_business_rules(
        prediction,
        normal_context,
    )

    assert final == prediction
    assert corrections == []


# ============================================================
# R02 and R03: Security incidents
# ============================================================


@pytest.mark.parametrize(
    "priority",
    ["low", "medium"],
)
def test_security_requires_high_priority(
    security_context,
    priority,
) -> None:

    prediction = ModelPrediction(
        category="account",
        priority=priority,
        requires_human_escalation=True,
    )

    violations = validate_business_rules(
        prediction,
        security_context,
    )

    assert len(violations) == 1
    assert violations[0].startswith("R02:")


def test_security_requires_escalation(
    security_context,
) -> None:

    prediction = ModelPrediction(
        category="account",
        priority="low",
        requires_human_escalation=False,
    )

    violations = validate_business_rules(
        prediction,
        security_context,
    )

    rule_ids = {
        violation.split(":")[0]
        for violation in violations
    }

    assert rule_ids == {"R02", "R03"}


@pytest.mark.parametrize(
    "priority,escalation,expected_corrections",
    [
        ("low", False, 2),
        ("medium", False, 2),
        ("high", False, 1),
        ("low", True, 1),
        ("medium", True, 1),
        ("high", True, 0),
    ],
)
def test_security_corrections(
    security_context,
    priority,
    escalation,
    expected_corrections,
) -> None:

    prediction = ModelPrediction(
        category="account",
        priority=priority,
        requires_human_escalation=escalation,
    )

    final, corrections = apply_business_rules(
        prediction,
        security_context,
    )

    assert final.priority == "high"
    assert final.requires_human_escalation is True

    assert len(corrections) == expected_corrections

    assert validate_business_rules(
        final,
        security_context,
    ) == []


# ============================================================
# R04: Large incidents
# ============================================================


def test_large_incident_threshold() -> None:

    assert LARGE_INCIDENT_THRESHOLD == 100


@pytest.mark.parametrize(
    "affected_users,expected_priority,expected_escalation",
    [
        (1, "medium", False),
        (50, "medium", False),
        (99, "medium", False),
        (100, "medium", False),
        (101, "high", True),
        (500, "high", True),
        (5000, "high", True),
        (1_000_000, "high", True),
    ],
)
def test_large_incident_boundary(
    normal_prediction,
    affected_users,
    expected_priority,
    expected_escalation,
) -> None:

    context = TicketContext(
        customer_id=1003,
        security_flag=False,
        affected_users=affected_users,
    )

    final, corrections = apply_business_rules(
        normal_prediction,
        context,
    )

    assert final.priority == expected_priority

    assert (
        final.requires_human_escalation
        is expected_escalation
    )

    assert validate_business_rules(final, context) == []


def test_large_incident_rule_dependency(
    normal_prediction,
) -> None:

    context = TicketContext(
        customer_id=1004,
        security_flag=False,
        affected_users=5000,
    )

    violations = validate_business_rules(
        normal_prediction,
        context,
    )

    assert len(violations) == 1
    assert violations[0].startswith("R04:")

    final, corrections = apply_business_rules(
        normal_prediction,
        context,
    )

    assert len(corrections) == 2

    assert corrections[0].startswith("R04:")
    assert corrections[1].startswith("R01:")

    assert final.priority == "high"
    assert final.requires_human_escalation is True


# ============================================================
# Multiple simultaneous violations
# ============================================================


def test_combined_security_and_large_incident() -> None:

    prediction = ModelPrediction(
        category="technical",
        priority="low",
        requires_human_escalation=False,
    )

    context = TicketContext(
        customer_id=1005,
        security_flag=True,
        affected_users=5000,
    )

    violations = validate_business_rules(
        prediction,
        context,
    )

    rule_ids = {
        violation.split(":")[0]
        for violation in violations
    }

    assert rule_ids == {"R02", "R03", "R04"}

    final, corrections = apply_business_rules(
        prediction,
        context,
    )

    assert len(corrections) == 2

    assert final.priority == "high"
    assert final.requires_human_escalation is True

    assert validate_business_rules(final, context) == []


# ============================================================
# Original prediction preservation
# ============================================================


def test_original_prediction_preserved(
    normal_prediction,
    security_context,
) -> None:

    original_data = normal_prediction.model_dump()

    final, corrections = apply_business_rules(
        normal_prediction,
        security_context,
    )

    assert normal_prediction.model_dump() == original_data

    assert final != normal_prediction
    assert final is not normal_prediction

    assert len(corrections) == 2


@pytest.mark.parametrize(
    "category",
    [
        "billing",
        "technical",
        "account",
        "other",
    ],
)
def test_policy_preserves_category(
    category,
    security_context,
) -> None:

    prediction = ModelPrediction(
        category=category,
        priority="low",
        requires_human_escalation=False,
    )

    final, corrections = apply_business_rules(
        prediction,
        security_context,
    )

    assert final.category == category


def test_existing_escalation_is_preserved(
    normal_context,
) -> None:

    prediction = ModelPrediction(
        category="account",
        priority="medium",
        requires_human_escalation=True,
    )

    final, corrections = apply_business_rules(
        prediction,
        normal_context,
    )

    assert final.requires_human_escalation is True
    assert corrections == []


# ============================================================
# Idempotency
# ============================================================


@pytest.mark.parametrize(
    "security_flag,affected_users",
    [
        (False, 1),
        (False, 100),
        (False, 101),
        (True, 1),
        (True, 5000),
    ],
)
def test_policy_idempotency(
    normal_prediction,
    security_flag,
    affected_users,
) -> None:

    context = TicketContext(
        customer_id=1006,
        security_flag=security_flag,
        affected_users=affected_users,
    )

    first, first_corrections = apply_business_rules(
        normal_prediction,
        context,
    )

    second, second_corrections = apply_business_rules(
        first,
        context,
    )

    assert first == second
    assert second_corrections == []

    assert validate_business_rules(second, context) == []


# ============================================================
# Exhaustive combination testing
# ============================================================


@pytest.mark.parametrize(
    "category",
    ["billing", "technical", "account", "other"],
)
@pytest.mark.parametrize(
    "priority",
    ["low", "medium", "high"],
)
@pytest.mark.parametrize(
    "escalation",
    [True, False],
)
@pytest.mark.parametrize(
    "security_flag",
    [True, False],
)
@pytest.mark.parametrize(
    "affected_users",
    [1, 100, 101, 5000],
)
def test_all_policy_combinations(
    category,
    priority,
    escalation,
    security_flag,
    affected_users,
) -> None:

    prediction = ModelPrediction(
        category=category,
        priority=priority,
        requires_human_escalation=escalation,
    )

    context = TicketContext(
        customer_id=1007,
        security_flag=security_flag,
        affected_users=affected_users,
    )

    final, corrections = apply_business_rules(
        prediction,
        context,
    )

    # Independently calculate expected decisions.

    expected_priority = (
        "high"
        if security_flag or affected_users > 100
        else priority
    )

    expected_escalation = (
        escalation
        or expected_priority == "high"
    )

    assert final.category == category
    assert final.priority == expected_priority

    assert (
        final.requires_human_escalation
        is expected_escalation
    )

    # Check that all business policies are satisfied.

    assert validate_business_rules(final, context) == []

    # Check that original input remains unchanged.

    assert prediction.priority == priority

    assert (
        prediction.requires_human_escalation
        is escalation
    )

    # Check repeated execution.

    repeated, repeated_corrections = apply_business_rules(
        final,
        context,
    )

    assert repeated == final
    assert repeated_corrections == []