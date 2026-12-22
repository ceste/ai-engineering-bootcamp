"""Local operator interface for one synthetic or redacted ticket."""
import argparse

from pydantic import ValidationError
from yaml import YAMLError

from .classifier import TicketClassifier
from .hybrid import HybridClassifier
from .ollama_client import OllamaClient
from .rule_classifier import RuleBasedClassifier
from .schemas import TicketContext, TicketInput


def build_engine(args):
    if args.engine == "rule":
        return RuleBasedClassifier()
    classifier = TicketClassifier(
        client=OllamaClient(model=args.model, max_retries=0),
        prompt_version=args.prompt_version,
    )
    if args.engine == "llm":
        return classifier
    return HybridClassifier(classifier, RuleBasedClassifier())


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="ticket_triage",
        description="Classify a ticket locally. Supply trusted context as the operator.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--ticket-id", required=True)
    parser.add_argument("--description", required=True)
    parser.add_argument("--customer-id", type=int, required=True)
    parser.add_argument("--affected-users", type=int, default=1, help="Confirmed impact")
    parser.add_argument("--security-flag", action="store_true", help="Confirmed security incident")
    parser.add_argument("--engine", choices=["rule", "llm", "hybrid"], default="hybrid",
                        help="Classification method")
    parser.add_argument("--model", default="qwen3:4b-instruct", help="Ollama model")
    parser.add_argument("--prompt-version", default="v2.1.0", help="Classification prompt")
    parser.add_argument("--output", choices=["json", "pretty"], default="json",
                        help="Output format")
    args = parser.parse_args(argv)
    try:
        ticket = TicketInput(ticket_id=args.ticket_id, description=args.description)
        context = TicketContext(customer_id=args.customer_id,
                                affected_users=args.affected_users,
                                security_flag=args.security_flag)
    except ValidationError as exc:
        parser.error(", ".join(f"{e['loc'][0]} {e['msg']}" for e in exc.errors()))

    try:
        engine = build_engine(args)
    except (ValueError, OSError, YAMLError, KeyError) as exc:
        parser.exit(1, f"Cannot initialize classifier. Check config and prompt version. {exc}\n")

    result = engine.classify(ticket, context)
    if args.output == "json":
        print(result.model_dump_json(indent=2))
    else:
        data = result.model_dump(mode="json")
        prediction = data["final_prediction"] or {}
        print(f"Ticket {ticket.ticket_id} | {data['status']}")
        print("Category:", prediction.get("category", "pending"))
        print("Priority:", data["operational_priority"] or "pending")
        print("Department:", data["routing_department"] or "pending")
        print("Human escalation:", "yes" if data["requires_human_escalation"] else "no")
        print("Attempts:", data["attempts"])
        for note in data["corrections"] + data["errors"]:
            print("-", note)
    return 0
