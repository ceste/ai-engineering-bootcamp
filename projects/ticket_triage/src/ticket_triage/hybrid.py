"""Independent rule and model decisions, one-way escalation."""
from time import perf_counter

from ticket_triage.schemas import TriageResult, TriageStatus


class HybridClassifier:
    def __init__(self, classifier, rules):
        self.classifier = classifier
        self.rules = rules

    def classify(self, ticket, context):
        start = perf_counter()
        result = self.classifier.classify(ticket, context)
        return self.combine(ticket, result, start)

    def combine(self, ticket, result, start):
        """Also allow paired evaluation on exactly the same model response."""
        if result.ticket_id != ticket.ticket_id:
            raise ValueError("Ticket mismatch")
        if result.final_prediction is None:
            return result
        vote = self.rules.predict(ticket.description)
        data = result.model_dump()
        if vote.requires_human_escalation and not result.requires_human_escalation:
            data["final_prediction"]["requires_human_escalation"] = True
            data["requires_human_escalation"] = True
            data["status"] = TriageStatus.RECOVERED_BY_OVERRIDE
            data["corrections"].append("Hybrid: rules requested escalation.")
        data["latency_seconds"] = perf_counter() - start
        return TriageResult.model_validate(data)
