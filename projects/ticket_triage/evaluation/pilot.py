"""Read the synthetic pilot without running inference."""
import csv
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from ticket_triage.schemas import TicketInput, TicketContext, ModelPrediction


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(pattern=r"^[PC][0-9]{2}$")
    split: Literal["routine", "challenge"]
    group: str = Field(min_length=1)
    description: str = Field(min_length=1, max_length=5000)
    security: Literal["0", "1"]
    users: int = Field(gt=0)
    category: Literal["billing", "technical", "account", "other"]
    priority: Literal["low", "medium", "high"]
    escalate: Literal["0", "1"]
    action: Literal["route", "defer"]

    def inputs(self):
        ticket = TicketInput(ticket_id=self.id, description=self.description)
        context = TicketContext(customer_id=1115 if self.group == "boundary" else 1000 + int(self.id[1:]) +
                                (100 if self.split == "challenge" else 0),
                                security_flag=self.security == "1",
                                affected_users=self.users)
        return ticket, context

    def text_target(self):
        return ModelPrediction(category=self.category, priority=self.priority,
                               requires_human_escalation=self.escalate == "1")

    def operational_target(self):
        if self.action == "defer":
            return dict(status="human_review", operational_priority="high",
                        requires_human_escalation=True, attempts=0,
                        original_prediction=None, final_prediction=None,
                        routing_department=None)
        department = "general" if self.category == "other" else self.category
        return dict(operational_priority=self.priority,
                    requires_human_escalation=self.escalate == "1",
                    routing_department=department + "_support",
                    final_prediction=self.text_target().model_dump(mode="json"))

    @model_validator(mode="after")
    def check(self):
        if self.id.startswith("P") != (self.split == "routine"):
            raise ValueError("ID and split disagree")
        if (self.action == "defer") != (self.security == "1" or self.users > 100):
            raise ValueError("Review the expected deferral against policy")
        if self.priority == "high" and self.escalate != "1":
            raise ValueError("High priority requires escalation")
        self.inputs()
        self.text_target()
        return self


def load_cases(path=Path(__file__).with_name("pilot.csv")):
    cases = []
    seen = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if sorted(fields) != sorted(Case.model_fields):
            raise ValueError("Unexpected or duplicate CSV columns")
        for row in reader:
            try:
                case = Case.model_validate(row)
                if case.id in seen:
                    raise ValueError("Duplicate ID")
            except ValueError as exc:
                raise ValueError(f"Line {reader.line_num}: {exc}") from exc
            seen.add(case.id)
            cases.append(case)
    if Counter(c.split for c in cases) != {"routine": 24, "challenge": 16}:
        raise ValueError("Expected 24 routine and 16 challenge cases")
    return cases


if __name__ == "__main__":
    cases = load_cases()
    for split in ("routine", "challenge"):
        rows = [c for c in cases if c.split == split]
        print(split, len(rows), dict(Counter(c.category for c in rows)))
        print(dict(Counter(c.action for c in rows)))
    for case in cases:
        if case.group == "boundary":
            print(case.id, case.users, case.operational_target())
