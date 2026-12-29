"""Orchestrate support ticket classification and failure recovery."""

import time

import requests

from pydantic import ValidationError

from ticket_triage.config_loader import load_config

from ticket_triage.ollama_client import (
    GenerationError,
    OllamaClient,
)

from ticket_triage.prompt_loader import PromptLoader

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

from ticket_triage.observability import (
    trace_model_attempt,
    audit_trace_event,
)

class TicketClassifier:
    """Classify tickets with bounded retries and human fallback."""

    def __init__(
        self,
        client: OllamaClient | None = None,
        *,
        industry: str = "telecommunications",
        prompt_version: str = "v2.0.0",
        max_tokens: int = 128,
        temperature: float = 0.0,
        max_attempts: int = 3,
        retry_delay: float = 0.5,
    ) -> None:
        """Initialize the classifier and its recovery policy."""

        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")

        if temperature < 0:
            raise ValueError("temperature cannot be negative.")

        if type(max_attempts) is not int or not 1 <= max_attempts <= 3:
            raise ValueError(
                "max_attempts must be an integer between 1 and 3."
            )

        if retry_delay < 0:
            raise ValueError("retry_delay cannot be negative.")

        self.client = (
            client
            if client is not None
            else OllamaClient(max_retries=0)
        )

        if self.client.max_retries != 0:
            raise ValueError(
                "Disable client retries when using TicketClassifier."
            )

        self.industry = industry
        self.prompt_version = prompt_version
        self.max_tokens = max_tokens
        self.temperature = temperature

        self.max_attempts = max_attempts
        self.retry_delay = retry_delay

        self.config = load_config(industry)

        self.prompt_loader = PromptLoader()

        self.prompt = self.prompt_loader.load(
            "classification",
            prompt_version,
        )

        self.system_prompt = self.prompt.render(
            **self.config.to_prompt_variables()
        )

        self.response_schema = (
            ModelPrediction.model_json_schema()
        )

    def _build_messages(
        self,
        ticket: TicketInput,
        corrective_instruction: str | None = None,
    ) -> list[dict[str, str]]:
        """Prepare the classification request."""

        system_prompt = self.system_prompt

        if corrective_instruction:

            system_prompt += (
                "\n\nADDITIONAL OUTPUT REQUIREMENT\n"
                + corrective_instruction
            )

        return [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": ticket.description,
            },
        ]

    def _human_review(
        self,
        *,
        ticket: TicketInput,
        attempts: int,
        started_at: float,
        errors: list[str],
        priority: Priority | None = None,
    ) -> TriageResult:
        """Return a human-review decision without inventing a prediction."""

        return TriageResult(
            ticket_id=ticket.ticket_id,
            status=TriageStatus.HUMAN_REVIEW,
            operational_priority=priority,
            requires_human_escalation=True,
            attempts=attempts,
            latency_seconds=time.perf_counter() - started_at,
            errors=errors,
        )

    def _wait_before_retry(
        self,
        attempt: int,
    ) -> None:
        """Apply exponential backoff between attempts."""

        delay = self.retry_delay * (2 ** (attempt - 1))

        time.sleep(delay)

    def classify(
        self,
        ticket: TicketInput,
        context: TicketContext,
    ) -> TriageResult:
        """Classify a ticket with bounded failure recovery."""

        started_at = time.perf_counter()

        errors: list[str] = []

        corrective_instruction: str | None = None

        token_budget = self.max_tokens

        # Step 1: Handle confirmed urgent incidents immediately.

        if context.security_flag:

            return self._human_review(
                ticket=ticket,
                attempts=0,
                started_at=started_at,
                priority=Priority.HIGH,
                errors=[
                    "Confirmed security incident. "
                    "Classification deferred."
                ],
            )

        if context.affected_users > LARGE_INCIDENT_THRESHOLD:

            return self._human_review(
                ticket=ticket,
                attempts=0,
                started_at=started_at,
                priority=Priority.HIGH,
                errors=[
                    "Confirmed large incident. "
                    "Classification deferred."
                ],
            )

        # Step 2: Run bounded inference attempts.

        for attempt in range(1, self.max_attempts + 1):

            messages = self._build_messages(
                ticket,
                corrective_instruction,
            )

            try:

                # reply = self.client.chat(
                #     messages,
                #     response_format=self.response_schema,
                #     max_tokens=token_budget,
                #     temperature=self.temperature,
                # )

                with trace_model_attempt(attempt):
                    reply = self.client.chat(
                        messages,
                        response_format=self.response_schema,
                        max_tokens=token_budget,
                        temperature=self.temperature,
                    )

            except requests.ConnectTimeout:

                errors.append(
                    f"Attempt {attempt}: Connection timeout."
                )

            except requests.HTTPError as error:

                status_code = (
                    error.response.status_code
                    if error.response is not None
                    else None
                )

                errors.append(
                    f"Attempt {attempt}: HTTP {status_code}."
                )

                if status_code != 503:
                    break

            except requests.ReadTimeout:

                errors.append(
                    f"Attempt {attempt}: Read timeout."
                )

                break

            except requests.RequestException as error:

                errors.append(
                    f"Attempt {attempt}: "
                    f"{type(error).__name__}."
                )

                break

            except GenerationError as error:

                errors.append(
                    f"Attempt {attempt}: Generation failed."
                )

                if str(error) == "Unexpected stop: length":

                    token_budget = min(
                        token_budget * 2,
                        max(self.max_tokens, 512),
                    )

                    errors.append(
                        "Generation truncated. "
                        f"Token budget adjusted to {token_budget}."
                    )

            else:

                # Step 3: Validate the model output.

                try:

                    prediction = (
                        ModelPrediction.model_validate_json(
                            reply.text
                        )
                    )

                except ValidationError as error:

                    error_types = [
                        issue["type"]
                        for issue in error.errors()
                    ]

                    audit_trace_event(
                            "llm_output_validation_failed",
                            attempt=attempt,
                            error_types=error_types,
                        )

                    errors.append(
                        f"Attempt {attempt}: "
                        f"Prediction validation failed: "
                        f"{', '.join(error_types)}."
                    )

                    corrective_instruction = (
                        "The previous response failed validation. "
                        "Return one complete JSON object. "
                        "Use only allowed categories and priorities. "
                        "Use a JSON boolean for escalation. "
                        "Do not include additional fields."
                    )

                else:

                    # Step 4: Validate business policies.

                    audit_trace_event(
                        "llm_output_validation_passed",
                        attempt=attempt,
                    )

                    violations = validate_business_rules(
                        prediction,
                        context,
                    )

                    final_prediction, corrections = (
                        apply_business_rules(
                            prediction,
                            context,
                        )
                    )

                    audit_trace_event(
                        "business_policy_checked",
                        attempt=attempt,
                        violations_count=len(violations),
                        corrections_count=len(corrections),
                    )

                    # Step 5: Determine department.

                    department = determine_department(
                        final_prediction.category
                    )

                    # Step 6: Determine recovery status.

                    if corrections:

                        status = (
                            TriageStatus.RECOVERED_BY_OVERRIDE
                        )

                    elif attempt > 1:

                        status = (
                            TriageStatus.RECOVERED_BY_RETRY
                        )

                    else:

                        status = TriageStatus.ACCEPTED

                    # Step 7: Return successful result.

                    return TriageResult(
                        ticket_id=ticket.ticket_id,
                        status=status,
                        original_prediction=prediction,
                        final_prediction=final_prediction,
                        routing_department=department,
                        requires_human_escalation=(
                            final_prediction
                            .requires_human_escalation
                        ),
                        attempts=attempt,
                        latency_seconds=(
                            time.perf_counter() - started_at
                        ),
                        corrections=corrections,
                        errors=errors + violations,
                    )

            # Step 8: Wait only when another attempt is available.

            if attempt < self.max_attempts:

                self._wait_before_retry(attempt)

        # Step 9: No usable prediction was obtained.

        return self._human_review(
            ticket=ticket,
            attempts=attempt,
            started_at=started_at,
            errors=errors,
        )