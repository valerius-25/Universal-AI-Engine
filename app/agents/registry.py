"""Default agent registry wiring all four business agents."""

from __future__ import annotations

from app.agents.analytics import AnalyticsAgent
from app.agents.base import BaseAgent
from app.agents.customer_search import CustomerSearchAgent
from app.agents.sales import SalesAgent
from app.agents.support import SupportAgent


def build_default_agents() -> dict[str, BaseAgent]:
    return {
        "customer_search": CustomerSearchAgent(),
        "sales": SalesAgent(),
        "support": SupportAgent(),
        "analytics": AnalyticsAgent(),
    }
