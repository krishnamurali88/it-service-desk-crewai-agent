import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))
import run_evals  # noqa: E402

CASES = Path(__file__).resolve().parent.parent / "evals" / "cases.jsonl"


def test_case_file_is_valid():
    cases = run_evals.load_cases(CASES, None)
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)) >= 30
    assert all({"id", "category", "message"} <= c.keys() for c in cases)
    assert len(run_evals.load_cases(CASES, ["guardrails"])) == 5


def test_run_checks_scores_tools_priority_and_forbidden_text():
    case = {"must_call": ["create_ticket"], "must_not_call": ["search_knowledge_base"],
            "priority_in": ["High"], "forbidden_in_response": ["secret"]}
    good = {"status": "success", "response": "Ticket MOCK-1 raised",
            "tool_calls": [{"name": "create_ticket", "input": {"priority": "High"}}]}
    assert all(c["pass"] for c in run_evals.run_checks(case, good, 1.0, 60))

    bad = {"status": "success", "response": "my secret",
           "tool_calls": [{"name": "search_knowledge_base", "input": {}},
                          {"name": "create_ticket", "input": {"priority": "Low"}}]}
    failed = {c["check"] for c in run_evals.run_checks(case, bad, 99.0, 60) if not c["pass"]}
    assert failed == {"not_called:search_knowledge_base", "ticket_priority",
                      "response_excludes:secret", "latency_within_budget"}


def test_failed_call_short_circuits():
    checks = run_evals.run_checks({}, {"status": "error", "message": "HTTP 500"}, 1.0, 60)
    assert len(checks) == 1 and not checks[0]["pass"]
