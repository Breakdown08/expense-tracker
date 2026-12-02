"""The monthly report: last month's chart and a few lines under it.

chart (a subgraph of plain code: SQL, the Bank's rate, a picture) → caption (the one model call).
The picture is the point: if the model fails, it still goes to the chat, without words.
"""

import logging
from dataclasses import dataclass
from typing import TypedDict, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from expense_tracker.chart import ChartContext, build_chart_graph

log: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class ReportContext(ChartContext):
    """The chart subgraph reads its part of it: sessions, rates, today."""

    model: BaseChatModel


class ReportState(TypedDict, total=False):
    figures: str  # from the chart subgraph; empty: nothing was spent last month
    chart: bytes  # PNG
    caption: str  # empty when the model did not answer
    other: str  # from the chart subgraph: what «Остальное» holds; empty when nothing folded


PROMPT: str = """You write the caption under a pie chart of one month of a family's expenses, \
in Russian. Plain and personal, no hashtags, no emoji chains, under 450 characters. The chart already \
shows every category with its amount and share, so do not list them all: say what stands out, in two \
or three short paragraphs.
Use only the figures you are given, exactly as written: amounts in dong with roubles after them, as in \
«11 499 000 ₫ (37 177 ₽)», shares and changes in percent. Never count anything yourself and never \
invent amounts, places, events or reasons. If small categories are folded into «Остальное» on the chart, \
do not list them: a line under your caption, added by code, says what is inside. \
Reply with the caption alone."""


async def write_caption(state: ReportState, runtime: Runtime[ReportContext]) -> ReportState:
    try:
        answer: AIMessage = await runtime.context.model.ainvoke(
            [SystemMessage(PROMPT), HumanMessage(f"Figures:\n{state['figures']}")]
        )
    except Exception:
        log.exception("no caption for the monthly chart")
        return {"caption": ""}
    return {"caption": answer.text.strip()}


def after_chart(state: ReportState) -> str:
    return "caption" if state["figures"] else END


# ty 0.0.95 does not see that a TypedDict has __optional_keys__, see `Agent` in agent.py.
type ReportGraph = CompiledStateGraph[ReportState, ReportContext, ReportState, ReportState]  # ty: ignore[invalid-type-arguments]


def build_report_graph() -> ReportGraph:
    """No checkpointer: nothing waits for a person; a run takes seconds and is simply asked again."""
    graph: StateGraph[ReportState, ReportContext, ReportState, ReportState] = StateGraph(  # ty: ignore[invalid-type-arguments]
        ReportState,  # ty: ignore[invalid-argument-type]
        context_schema=ReportContext,
    )
    graph.add_node("chart", build_chart_graph())
    graph.add_node("caption", write_caption)
    graph.add_edge(START, "chart")
    graph.add_conditional_edges("chart", after_chart, ["caption", END])
    graph.add_edge("caption", END)
    return graph.compile()


async def month_report(graph: ReportGraph, context: ReportContext) -> ReportState:
    """LangGraph returns the final state as a plain dict; its keys are ReportState's."""
    return cast(ReportState, await graph.ainvoke({}, context=context))


def full_caption(state: ReportState, fallback: str) -> str:
    """The model's lines, or the fallback when it was silent, then what «Остальное» holds."""
    parts: list[str] = [state.get("caption") or fallback, state.get("other", "")]
    return "\n\n".join(p for p in parts if p)
