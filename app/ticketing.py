"""Ticketing: Jira Cloud issue creation + SNS notification (ported from the AWS create_ticket Lambda)."""

import base64
import json
import logging
import threading
import uuid

import requests

from .config import Settings
from .observability import TICKETS

log = logging.getLogger(__name__)

VALID_PRIORITIES = {"Highest", "High", "Medium", "Low", "Lowest"}
DEFAULT_PRIORITY = "Medium"


class TicketError(RuntimeError):
    pass


def normalize_ticket(summary: str, description: str, priority: str = "", requester_email: str = "",
                     steps_tried: str = "") -> dict:
    summary, description = (summary or "").strip(), (description or "").strip()
    if not summary or not description:
        raise ValueError("'summary' and 'description' are required")
    priority = (priority or DEFAULT_PRIORITY).strip().capitalize()
    if priority not in VALID_PRIORITIES:
        priority = DEFAULT_PRIORITY
    return {
        "summary": summary[:255],  # Jira limit
        "description": description,
        "priority": priority,
        "requester_email": (requester_email or "").strip(),
        "steps_tried": (steps_tried or "").strip(),
    }


def _adf(text: str) -> dict:
    return {"type": "paragraph", "content": [{"type": "text", "text": text}]}


class TicketService:
    def __init__(self, settings: Settings):
        self.s = settings
        self._sns = None
        # Retried tool calls in the same conversation must not create duplicate tickets.
        self._created: dict[tuple[str, str], dict] = {}
        self._lock = threading.Lock()

    def create(self, ticket: dict, session_id: str = "") -> dict:
        key = (session_id, ticket["summary"].lower())
        with self._lock:
            if session_id and key in self._created:
                return {**self._created[key], "duplicate": True}
            issue_key, url = self._jira(ticket) if self.s.ticket_backend == "jira" else self._mock()
            result = {"status": "success", "ticket_id": issue_key, "ticket_url": url,
                      "notification_sent": True}
            if session_id:
                self._created[key] = result
        TICKETS.labels(ticket["priority"], self.s.ticket_backend).inc()
        log.info("Created ticket %s", issue_key, extra={"ticket_id": issue_key, "session_id": session_id})
        # The ticket exists already; an SNS failure is reported, never retried.
        try:
            self._notify(ticket, issue_key, url)
        except Exception:
            log.exception("Ticket %s created but SNS notification failed", issue_key)
            result["notification_sent"] = False
        return result

    @staticmethod
    def _mock():
        key = f"MOCK-{uuid.uuid4().hex[:6].upper()}"
        return key, f"https://jira.invalid/browse/{key}"

    def _jira(self, ticket: dict) -> tuple[str, str]:
        s = self.s
        missing = [n for n, v in {"JIRA_BASE_URL": s.jira_base_url, "JIRA_PROJECT_KEY": s.jira_project_key,
                                  "JIRA_EMAIL": s.jira_email, "JIRA_API_TOKEN": s.jira_api_token}.items() if not v]
        if missing:
            raise TicketError(f"Jira is not configured (missing {', '.join(missing)})")
        base = s.jira_base_url.rstrip("/")
        paragraphs = [_adf(ticket["description"])]
        if ticket["steps_tried"]:
            paragraphs.append(_adf(f"Steps already tried: {ticket['steps_tried']}"))
        if ticket["requester_email"]:
            paragraphs.append(_adf(f"Requester: {ticket['requester_email']}"))
        payload = {"fields": {
            "project": {"key": s.jira_project_key},
            "issuetype": {"name": s.jira_issue_type},
            "summary": ticket["summary"],
            "priority": {"name": ticket["priority"]},
            "description": {"type": "doc", "version": 1, "content": paragraphs},
        }}
        auth = base64.b64encode(f"{s.jira_email}:{s.jira_api_token}".encode()).decode()
        resp = requests.post(f"{base}/rest/api/3/issue", data=json.dumps(payload), timeout=15, headers={
            "Authorization": f"Basic {auth}", "Content-Type": "application/json", "Accept": "application/json"})
        if resp.status_code >= 300:
            raise TicketError(f"Jira returned HTTP {resp.status_code}: {resp.text[:500]}")
        key = resp.json()["key"]
        return key, f"{base}/browse/{key}"

    def _notify(self, ticket: dict, issue_key: str, url: str) -> None:
        if not self.s.sns_topic_arn:
            return
        import boto3

        if self._sns is None:
            self._sns = boto3.client("sns")
        message = "\n".join([
            "A new IT service desk ticket needs human attention.", "",
            f"Ticket:    {issue_key}", f"Link:      {url}", f"Priority:  {ticket['priority']}",
            f"Summary:   {ticket['summary']}", f"Requester: {ticket['requester_email'] or 'not provided'}", "",
            "Description:", ticket["description"], "",
            f"Steps already tried: {ticket['steps_tried'] or 'none recorded'}",
        ])
        self._sns.publish(TopicArn=self.s.sns_topic_arn,
                          Subject=f"[{issue_key}] {ticket['summary']}".replace("\n", " ")[:100],
                          Message=message)
