import unittest
from unittest.mock import Mock

from ticket_triage.hybrid import HybridClassifier
from ticket_triage.schemas import (
    TicketInput, TicketContext, ModelPrediction, TriageResult, TriageStatus,
)


class TestHybrid(unittest.TestCase):
    def setUp(self):
        self.ticket = TicketInput(ticket_id="T001", description="Please help.")
        self.context = TicketContext(customer_id=1, affected_users=1, security_flag=False)
        self.base, self.rules = Mock(), Mock()
        self.hybrid = HybridClassifier(self.base, self.rules)

    def test_votes_and_audit(self):
        for model in (False, True):
            for rule in (False, True):
                with self.subTest(model=model, rule=rule):
                    p = ModelPrediction(category="account", priority="medium",
                                        requires_human_escalation=model)
                    result = TriageResult(
                        ticket_id="T001", original_prediction=p, final_prediction=p,
                        attempts=2, latency_seconds=0.0, errors=["first attempt failed"],
                        status=TriageStatus.RECOVERED_BY_RETRY,
                        requires_human_escalation=model, routing_department="account_support")
                    self.base.classify.return_value = result
                    self.rules.predict.return_value = ModelPrediction(
                        category="billing", priority="low", requires_human_escalation=rule)
                    out = self.hybrid.classify(self.ticket, self.context)
                    self.assertEqual(out.original_prediction, p)
                    self.assertEqual(out.final_prediction.category, "account")
                    self.assertEqual(out.routing_department, "account_support")
                    self.assertEqual(out.requires_human_escalation, model or rule)
                    self.assertEqual(out.final_prediction.requires_human_escalation, model or rule)
                    self.assertEqual(out.errors, result.errors)
                    self.assertEqual(out.attempts, 2)
                    self.assertEqual(bool(out.corrections), rule and not model)
                    self.assertEqual(result.final_prediction.requires_human_escalation, model)
                    self.assertFalse(result.corrections)

    def test_review_preserved(self):
        for attempts in (0, 3):
            result = TriageResult(ticket_id="T001", status=TriageStatus.HUMAN_REVIEW,
                                  attempts=attempts, latency_seconds=0.0,
                                  requires_human_escalation=True, errors=["Review"])
            self.base.classify.return_value = result
            self.assertIs(self.hybrid.classify(self.ticket, self.context), result)
        self.rules.predict.assert_not_called()
