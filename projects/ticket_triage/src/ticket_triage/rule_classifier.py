"""Deterministic baseline for support ticket classification."""

import re
import time

from ticket_triage.policies import (
    LARGE_INCIDENT_THRESHOLD,
    apply_business_rules,
    determine_department,
    validate_business_rules,
)

from ticket_triage.schemas import (
    ModelPrediction,
    Priority,
    TicketContext,
    TicketInput,
    TriageResult,
    TriageStatus,
)


# ============================================================
# Keyword dictionaries
# ============================================================

BILLING = (
    "payment",
    "bill",
    "billing",
    "invoice",
    "refund",
    "charge",
    "charged",
    "charges",
    "paid",
    "transaction",
    "pembayaran",
    "tagihan",
    "bayar",
)

ACCOUNT = (
    "login",
    "log in",
    "sign in",
    "password",
    "account",
    "authentication",
    "verification code",
    "otp",
    "locked",
    "suspended",
    "akun",
    "kata sandi",
)

TECHNICAL = (
    "internet",
    "connection",
    "connectivity",
    "signal",
    "network",
    "data pack",
    "mobile data",
    "download",
    "downloads",
    "upload",
    "uploads",
    "call",
    "calls",
    "sms",
    "text messages",
    "roaming",
    "hotspot",
    "router",
    "broadband",
    "buffering",
    "reception",
    "wifi",
    "koneksi",
    "sinyal",
    "jaringan",
)

FAILURE = (
    "failed",
    "failure",
    "broken",
    "error",
    "problem",
    "issue",
    "not working",
    "does not work",
    "cannot",
    "unable",
    "gagal",
    "rusak",
    "tidak bisa",
)

SECURITY = (
    "unauthorized",
    "without my permission",
    "hacked",
    "fraud",
    "compromised",
    "stolen",
    "suspicious login",
    "took over",
    "account takeover",
    "someone else",
    "diretas",
)

FINANCIAL_RISK = (
    "charged twice",
    "double charge",
    "duplicate charge",
    "unauthorized charge",
    "never authorized",
    "charged multiple times",
    "ditagih dua kali",
)

MAJOR_DISRUPTION = (
    "complete outage",
    "total outage",
    "no service",
    "no internet",
    "completely down",
    "lost all",
    "service has been down",
    "major disruption",
    "mati total",
)

INFORMATION_REQUEST = (
    "where",
    "when",
    "which",
    "what",
    "how much",
    "do you accept",
    "opening hours",
    "available",
    "dimana",
    "kapan",
    "berapa",
)

MANUAL_ACTION = (
    "manual",
    "manually",
    "human agent",
    "support agent",
    "investigate",
    "process a refund",
    "refund request",
)


# ============================================================
# Keyword matching
# ============================================================

def contains_any(
    text: str,
    keywords: tuple[str, ...],
) -> bool:

    return any(
        re.search(
            rf"(?<!\w){re.escape(keyword)}(?!\w)",
            text,
        )
        for keyword in keywords
    )


# ============================================================
# Rule-based classifier
# ============================================================

class RuleBasedClassifier:
    """Classify complaints without an LLM."""

    def predict(
        self,
        description: str,
    ) -> ModelPrediction:

        text = " ".join(
            description.lower().split()
        )

        billing = contains_any(text, BILLING)
        account = contains_any(text, ACCOUNT)
        technical = contains_any(text, TECHNICAL)

        failure = contains_any(text, FAILURE)
        security = contains_any(text, SECURITY)

        financial_risk = contains_any(
            text, FINANCIAL_RISK
        )

        disruption = contains_any(
            text, MAJOR_DISRUPTION
        )

        information = contains_any(
            text, INFORMATION_REQUEST
        )

        manual = contains_any(
            text, MANUAL_ACTION
        )

        refund = contains_any(
            text,
            ("refund", "pengembalian dana"),
        )

        successful_payment = contains_any(
            text,
            (
                "paid successfully",
                "payment successful",
                "payment went through",
                "payment was successful",
            ),
        )

        # ----------------------------------------------------
        # 1. Identify ambiguous failures
        # ----------------------------------------------------

        identifiable_issue = any(
            [billing, account, technical, security,
             financial_risk, disruption, refund]
        )

        ambiguous_failure = (
            failure and not identifiable_issue
        )

        # ----------------------------------------------------
        # 2. Determine category
        # ----------------------------------------------------

        if financial_risk or refund:

            category = "billing"

        elif successful_payment and technical:

            category = "technical"

        elif security and account:

            category = "account"

        elif billing:

            category = "billing"

        elif account:

            category = "account"

        elif technical or failure or disruption:

            category = "technical"

        else:

            category = "other"

        # ----------------------------------------------------
        # 3. Determine priority
        # ----------------------------------------------------

        if security or financial_risk or disruption:

            priority = "high"

        elif refund or manual or failure:

            priority = "medium"

        elif information and not account:

            priority = "low"

        elif category == "other":

            priority = "low"

        else:

            priority = "medium"

        # ----------------------------------------------------
        # 4. Determine escalation independently
        # ----------------------------------------------------

        escalation = any(
            [
                priority == "high",
                security,
                financial_risk,
                manual,
                ambiguous_failure,
            ]
        )

        return ModelPrediction(
            category=category,
            priority=priority,
            requires_human_escalation=escalation,
        )

    # --------------------------------------------------------
    # 5. Application orchestration
    # --------------------------------------------------------

    def classify(
        self,
        ticket: TicketInput,
        context: TicketContext,
    ) -> TriageResult:

        started = time.perf_counter()

        # Apply the same immediate deferral conditions
        # as the LLM classifier.

        if (
            context.security_flag
            or context.affected_users > LARGE_INCIDENT_THRESHOLD
        ):

            return TriageResult(
                ticket_id=ticket.ticket_id,
                status=TriageStatus.HUMAN_REVIEW,
                operational_priority=Priority.HIGH,
                requires_human_escalation=True,
                attempts=0,
                latency_seconds=(
                    time.perf_counter() - started
                ),
                errors=[
                    "Confirmed urgent incident. "
                    "Classification deferred."
                ],
            )

        original = self.predict(ticket.description)

        violations = validate_business_rules(
            original,
            context,
        )

        final, corrections = apply_business_rules(
            original,
            context,
        )

        remaining = validate_business_rules(
            final,
            context,
        )

        if remaining:
            raise ValueError(
                f"Unresolved policy violations: {remaining}"
            )

        department = determine_department(
            final.category
        )

        status = (
            TriageStatus.RECOVERED_BY_OVERRIDE
            if corrections
            else TriageStatus.ACCEPTED
        )

        return TriageResult(
            ticket_id=ticket.ticket_id,
            status=status,
            original_prediction=original,
            final_prediction=final,
            routing_department=department,
            requires_human_escalation=(
                final.requires_human_escalation
            ),
            attempts=1,
            latency_seconds=(
                time.perf_counter() - started
            ),
            corrections=corrections,
            errors=violations,
        )