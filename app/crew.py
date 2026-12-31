"""CrewAI crew: a Support Specialist (KB search) and a Ticket Coordinator (Jira) on a Groq/xAI LLM."""

import logging
import time
from dataclasses import dataclass, field

from crewai import Agent, Crew, Process, Task
from crewai.llm import LLM
from crewai.tools import tool

from .config import Settings
from .knowledge_base import KnowledgeBase
from .observability import LLM_TOKENS, record_tool, tracer
from .ticketing import TicketError, TicketService, normalize_ticket

log = logging.getLogger(__name__)


@dataclass
class AgentResult:
    response: str
    tool_calls: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)


class DeskCrew:
    def __init__(self, settings: Settings, kb: KnowledgeBase, tickets: TicketService):
        self.s, self.kb, self.tickets = settings, kb, tickets
        self.system_prompt = settings.prompt_file.read_text(encoding="utf-8")
        self.skill = settings.skill_file.read_text(encoding="utf-8") if settings.skill_file.exists() else ""
        self.llm = LLM(
            model=settings.model_id,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout,
            num_retries=2,
        )

    def _tools(self, session_id: str, user_id: str, calls: list):
        kb, tickets = self.kb, self.tickets

        @tool("search_knowledge_base")
        def search_knowledge_base(query: str) -> str:
            """Search the IT troubleshooting knowledge base. Input: a natural-language query describing
            the problem (e.g. 'VPN error 809'). Returns the most relevant passages with sources."""
            started = time.perf_counter()
            calls.append({"name": "search_knowledge_base", "input": {"query": query}})
            with tracer().start_as_current_span("tool.search_knowledge_base") as span:
                span.set_attribute("kb.query", query[:500])
                try:
                    hits = kb.search(query)
                except Exception as err:
                    record_tool("search_knowledge_base", "error", started)
                    log.exception("Knowledge base search failed")
                    return f"ERROR: knowledge base unavailable ({err})"
                span.set_attribute("kb.result_count", len(hits))
            record_tool("search_knowledge_base", "success", started)
            if not hits:
                return "No relevant knowledge base articles found."
            return "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)

        @tool("create_ticket")
        def create_ticket(summary: str, description: str, priority: str = "Medium",
                          steps_tried: str = "") -> str:
            """Create a Jira ticket and notify the support team. summary: '<Category>: <short problem>'.
            description: symptom, exact error text, device/OS, scope, steps tried ('not provided' if
            unknown). priority: Highest, High, Medium, Low or Lowest. steps_tried: what was already tried.
            Returns the ticket id and URL."""
            started = time.perf_counter()
            calls.append({"name": "create_ticket", "input": {
                "summary": summary, "description": description, "priority": priority,
                "steps_tried": steps_tried}})
            with tracer().start_as_current_span("tool.create_ticket") as span:
                try:
                    ticket = normalize_ticket(summary, description, priority, user_id, steps_tried)
                    span.set_attribute("ticket.priority", ticket["priority"])
                    result = tickets.create(ticket, session_id)
                except (ValueError, TicketError) as err:
                    record_tool("create_ticket", "error", started)
                    log.error("Ticket creation failed: %s", err)
                    return f"ERROR: ticket was NOT created ({err})"
                except Exception as err:
                    record_tool("create_ticket", "error", started)
                    log.exception("Unexpected ticket creation failure")
                    return f"ERROR: ticket was NOT created ({err})"
                span.set_attribute("ticket.id", result["ticket_id"])
            record_tool("create_ticket", "success", started)
            return (f"Ticket created: {result['ticket_id']} ({result['ticket_url']}). "
                    f"Support team notified: {result['notification_sent']}.")

        return search_knowledge_base, create_ticket

    def run(self, message: str, history: list[dict], session_id: str, user_id: str = "") -> AgentResult:
        calls: list[dict] = []
        search_tool, ticket_tool = self._tools(session_id, user_id, calls)
        convo = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history) or "(new conversation)"

        support = Agent(
            role="IT Support Specialist",
            goal="Resolve the employee's IT issue with safe first-line steps taken from the knowledge base.",
            backstory=self.system_prompt,
            tools=[search_tool], llm=self.llm, allow_delegation=False, verbose=False, max_iter=5,
        )
        coordinator = Agent(
            role="Ticket Coordinator",
            goal="Raise a well-formed Jira ticket when needed and give the employee the final reply.",
            backstory=self.system_prompt + "\n\n" + self.skill,
            tools=[ticket_tool], llm=self.llm, allow_delegation=False, verbose=False, max_iter=4,
        )

        triage = Task(
            description=(
                f"Conversation so far:\n{convo}\n\nNew employee message:\n{message}\n\n"
                "Search the knowledge base (skip it only if the employee simply asks to raise a ticket) and "
                "draft a concise numbered list of first-line steps. State whether a ticket is needed: yes if the "
                "employee asked for one, the issue is a security incident, or the knowledge base has no resolution."
            ),
            expected_output="Short numbered steps (or 'no resolution found') plus 'TICKET NEEDED: yes/no' and the "
                            "issue details (symptom, error text, device, scope, steps tried).",
            agent=support,
        )
        finalize = Task(
            description=(
                f"New employee message:\n{message}\n\nUsing the triage result: if a ticket is needed, call "
                "create_ticket exactly once and include the returned Jira key; if the tool errors, say so. "
                "If no ticket is needed, do not call any tool. Then write the final reply to the employee."
            ),
            expected_output="The final concise reply to the employee: numbered steps and/or the Jira key.",
            agent=coordinator, context=[triage],
        )
        crew = Crew(agents=[support, coordinator], tasks=[triage, finalize], process=Process.sequential,
                    verbose=False, memory=False)

        result = crew.kickoff()
        usage = self._record_tokens(result)
        answer = str(result.raw if hasattr(result, "raw") else result).strip()
        return AgentResult(answer, calls, usage)

    def _record_tokens(self, result) -> dict:
        usage = getattr(result, "token_usage", None)
        prompt = (getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
        completion = (getattr(usage, "completion_tokens", 0) or 0) if usage else 0
        LLM_TOKENS.labels(self.s.model_id, "prompt").inc(prompt)
        LLM_TOKENS.labels(self.s.model_id, "completion").inc(completion)
        return {"inputTokens": prompt, "outputTokens": completion}
