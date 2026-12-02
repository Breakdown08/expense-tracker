"""The month's chart: a LangGraph subgraph of plain code, no model in it.

last month's totals (SQL) → dong and roubles at the Bank's rate → a donut picture (matplotlib, PNG).
The monthly report runs it as a node; the model only writes the words under the picture afterwards.
"""

import io
import math
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Wedge
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from expense_tracker import expenses
from expense_tracker.expenses import CategoryTotal, Period
from expense_tracker.rates import Rates, RateSource
from expense_tracker.reports import CATEGORY_NAMES, ONE, money

MONTHS: tuple[str, ...] = (
    "Январь",
    "Февраль",
    "Март",
    "Апрель",
    "Май",
    "Июнь",
    "Июль",
    "Август",
    "Сентябрь",
    "Октябрь",
    "Ноябрь",
    "Декабрь",
)

KEEP: int = 7  # slices with their own colour; the rest fold into one gray «Остальное»
OTHER: str = "Остальное"
LABELLED: Decimal = Decimal("0.04")  # a share under 4% gets no percent on the ring: no room
WIDTH: int = 1080
HEIGHT: int = 1350  # 4:5, the tallest a feed shows uncropped
DPI: int = 100


def last_month(today: date) -> Period:
    """The whole calendar month before today's: on any day of December, all of November."""
    first: date = today.replace(day=1)
    return Period(start=(first - timedelta(days=1)).replace(day=1), end=first)


def month_name(period: Period) -> str:
    return f"{MONTHS[period.start.month - 1]} {period.start.year}"


class Slice(BaseModel):
    name: str
    vnd: Decimal
    rub: Decimal
    previous_vnd: Decimal  # the month before, in dong at today's rate; 0 when nothing was spent


class Month(BaseModel):
    """Every category of the month in both currencies, largest first."""

    period: Period
    slices: list[Slice]
    rates_on: date
    rub_per_10000_vnd: Decimal
    unconverted: dict[str, Decimal]  # currencies the Bank has no rate for: left out of the chart

    @property
    def vnd(self) -> Decimal:
        return sum((s.vnd for s in self.slices), Decimal(0))

    @property
    def rub(self) -> Decimal:
        return sum((s.rub for s in self.slices), Decimal(0))

    @property
    def previous_vnd(self) -> Decimal:
        return sum((s.previous_vnd for s in self.slices), Decimal(0))


def tally(totals: list[CategoryTotal], rates: Rates, period: Period) -> Month:
    """All currencies into dong and roubles at the latest rate, as past expenses always convert."""
    now: dict[str, Decimal] = {}
    before: dict[str, Decimal] = {}
    unconverted: dict[str, Decimal] = {}
    t: CategoryTotal
    for t in totals:
        if t.currency not in rates.rub:
            if t.total:
                unconverted[t.currency] = unconverted.get(t.currency, Decimal(0)) + t.total
            continue
        name: str = CATEGORY_NAMES[t.category]
        now[name] = now.get(name, Decimal(0)) + rates.convert(t.total, t.currency, "VND")
        before[name] = before.get(name, Decimal(0)) + rates.convert(t.previous_total, t.currency, "VND")
    slices: list[Slice] = [
        Slice(
            name=name,
            vnd=vnd.quantize(ONE),
            rub=rates.convert(vnd, "VND", "RUB").quantize(ONE),
            previous_vnd=before[name].quantize(ONE),
        )
        for name, vnd in now.items()
        if vnd > 0
    ]
    slices.sort(key=lambda s: (-s.vnd, s.name))
    return Month(
        period=period,
        slices=slices,
        rates_on=rates.on,
        rub_per_10000_vnd=rates.convert(Decimal(10000), "VND", "RUB").quantize(Decimal("0.01")),
        unconverted=unconverted,
    )


def folded(slices: list[Slice], keep: int = KEEP) -> list[Slice]:
    """At most keep + 1 slices: past ~8 colours a pie stops telling them apart."""
    if len(slices) <= keep + 1:
        return slices
    rest: list[Slice] = slices[keep:]
    other: Slice = Slice(
        name=OTHER,
        vnd=sum((s.vnd for s in rest), Decimal(0)),
        rub=sum((s.rub for s in rest), Decimal(0)),
        previous_vnd=sum((s.previous_vnd for s in rest), Decimal(0)),
    )
    return [*slices[:keep], other]


def inside_other(slices: list[Slice], keep: int = KEEP) -> str:
    """What the gray slice is made of, for the caption: written by code, the model never lists it."""
    if len(slices) <= keep + 1:
        return ""
    parts: list[str] = [
        f"{s.name[0].lower()}{s.name[1:]} — {money(s.vnd)} ₫ ({money(s.rub)} ₽)" for s in slices[keep:]
    ]
    return f"В «{OTHER}» вошли: {', '.join(parts)}."


def share(part: Decimal, whole: Decimal) -> str:
    value: Decimal = part * 100 / whole
    return "<1%" if value < 1 else f"{value.quantize(ONE)}%"


def change(now: Decimal, before: Decimal) -> str:
    return f", {(now - before) * 100 / before:+.0f}% к прошлому месяцу" if before else ""


def subtitle(place: str) -> str:
    return f"Траты семьи {place}" if place else "Траты семьи"


def describe(month: Month, place: str = "") -> str:
    """The figures the model writes from: everything it may say is here, already counted."""
    lines: list[str] = [
        f"Месяц: {month_name(month.period)}",
        *([f"Где живёт семья: {place}"] if place else []),
        f"Всего: {money(month.vnd)} ₫ = {money(month.rub)} ₽{change(month.vnd, month.previous_vnd)}",
    ]
    if not month.previous_vnd:
        lines.append("За прошлый месяц трат в книге нет: сравнивать не с чем.")
    s: Slice
    for s in month.slices:
        lines.append(
            f"{s.name}: {money(s.vnd)} ₫ = {money(s.rub)} ₽, {share(s.vnd, month.vnd)} трат"
            f"{change(s.vnd, s.previous_vnd)}"
        )
    return "\n".join(lines)


@dataclass(frozen=True)
class Theme:
    surface: str
    ink: str
    muted: str
    rule: str
    series: tuple[
        str, ...
    ]  # the validated categorical order: adjacent wedges stay apart for colour-blind eyes
    other: str


LIGHT: Theme = Theme(
    surface="#fcfcfb",
    ink="#0b0b0b",
    muted="#52514e",
    rule="#e4e3df",
    series=("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"),
    other="#a3a29c",
)
DARK: Theme = Theme(
    surface="#1a1a19",
    ink="#f0efec",
    muted="#c3c2b7",
    rule="#383835",
    series=("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9"),
    other="#6e6d68",
)
THEMES: dict[str, Theme] = {"light": LIGHT, "dark": DARK}
type ThemeName = Literal["light", "dark"]


def colours(slices: list[Slice], theme: Theme) -> list[str]:
    return [theme.other if s.name == OTHER else theme.series[n] for n, s in enumerate(slices)]


def ring(ax: Axes, slices: list[Slice], month: Month, theme: Theme) -> None:
    """Largest first, clockwise from twelve o'clock; percents just outside the ring."""
    paint: list[str] = colours(slices, theme)
    whole: Decimal = month.vnd
    angle: float = 90.0
    n: int
    s: Slice
    for n, s in enumerate(slices):
        sweep: float = float(s.vnd / whole) * 360
        ax.add_patch(
            Wedge(
                (0, 0),
                1.0,
                angle - sweep,
                angle,
                width=0.27,
                facecolor=paint[n],
                edgecolor=theme.surface,
                linewidth=3,
            )
        )
        if s.vnd / whole >= LABELLED:
            middle: float = math.radians(angle - sweep / 2)
            ax.text(
                1.14 * math.cos(middle),
                1.14 * math.sin(middle),
                share(s.vnd, whole),
                ha="center",
                va="center",
                fontsize=20,
                color=theme.ink,
                weight="bold",
            )
        angle -= sweep
    ax.text(0, 0.13, "всего", ha="center", va="center", fontsize=19, color=theme.muted)
    ax.text(
        0,
        -0.02,
        f"{money(month.vnd)} ₫",
        ha="center",
        va="center",
        fontsize=27,
        color=theme.ink,
        weight="bold",
    )
    ax.text(0, -0.18, f"{money(month.rub)} ₽", ha="center", va="center", fontsize=22, color=theme.muted)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")


def legend(fig: Figure, slices: list[Slice], month: Month, theme: Theme, top: float) -> None:
    """A row per slice: the swatch carries the colour, the text stays in ink."""
    paint: list[str] = colours(slices, theme)
    step: float = 0.041
    fig.text(0.62, top, "₫", ha="right", va="center", fontsize=17, color=theme.muted)
    fig.text(0.81, top, "₽", ha="right", va="center", fontsize=17, color=theme.muted)
    fig.text(0.93, top, "%", ha="right", va="center", fontsize=17, color=theme.muted)
    n: int
    s: Slice
    for n, s in enumerate(slices):
        y: float = top - step * (n + 1)
        fig.patches.append(
            FancyBboxPatch(
                (0.07, y - 0.009),
                0.022,
                0.018,
                boxstyle="round,pad=0,rounding_size=0.004",
                transform=fig.transFigure,
                facecolor=paint[n],
                edgecolor="none",
            )
        )
        fig.text(0.11, y, s.name, va="center", fontsize=21, color=theme.ink)
        fig.text(0.62, y, money(s.vnd), ha="right", va="center", fontsize=21, color=theme.ink)
        fig.text(0.81, y, money(s.rub), ha="right", va="center", fontsize=21, color=theme.muted)
        fig.text(0.93, y, share(s.vnd, month.vnd), ha="right", va="center", fontsize=21, color=theme.muted)
        if n < len(slices) - 1:
            fig.lines.append(
                Line2D(
                    [0.07, 0.93], [y - step / 2] * 2, transform=fig.transFigure, color=theme.rule, linewidth=1
                )
            )


def render(month: Month, theme: Theme = DARK, place: str = "") -> bytes:
    """A 1080×1350 PNG. DejaVu Sans ships with matplotlib, so the picture is the same in any container."""
    slices: list[Slice] = folded(month.slices)
    # A bare Figure, not pyplot: no global state, nothing to close, safe beside the bot's event loop.
    fig: Figure = Figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor=theme.surface)
    fig.text(0.07, 0.945, month_name(month.period), fontsize=46, weight="bold", color=theme.ink, va="center")
    fig.text(0.07, 0.905, subtitle(place), fontsize=22, color=theme.muted, va="center")
    ring(fig.add_axes((0.12, 0.43, 0.76, 0.45)), slices, month, theme)
    legend(fig, slices, month, theme, top=0.405)
    footer: str = f"Курс ЦБ РФ на {month.rates_on:%d.%m.%Y}: 10 000 ₫ = {month.rub_per_10000_vnd} ₽"
    fig.text(0.07, 0.035, footer, fontsize=15, color=theme.muted, va="center")
    out: io.BytesIO = io.BytesIO()
    fig.savefig(out, format="png", dpi=DPI, facecolor=theme.surface)
    return out.getvalue()


@dataclass(frozen=True)
class ChartContext:
    sessions: async_sessionmaker[AsyncSession]
    rates: RateSource
    today: date
    theme: ThemeName = "dark"
    place: str = ""  # REPORT_PLACE, already in the form that follows «Траты семьи»: «во Вьетнаме (Нячанг)»


class ChartState(TypedDict, total=False):
    month: str  # Month as JSON: checkpoints keep plain values; empty when nothing was spent
    figures: str  # for the model; empty: nothing to post
    chart: bytes  # PNG
    other: str  # what «Остальное» holds, a line for under the caption; empty when nothing folded


async def collect(state: ChartState, runtime: Runtime[ChartContext]) -> ChartState:
    ctx: ChartContext = runtime.context
    period: Period = last_month(ctx.today)
    before: Period = last_month(period.start)
    session: AsyncSession
    async with ctx.sessions() as session:
        totals: list[CategoryTotal] = await expenses.summary(session, period, before)
    rates: Rates = await ctx.rates.latest(ctx.today)  # no rate, no roubles: the flow stops and says so
    month: Month = tally(totals, rates, period)
    if not month.slices:
        return {"month": "", "figures": "", "chart": b"", "other": ""}
    return {
        "month": month.model_dump_json(),
        "figures": describe(month, ctx.place),
        "other": inside_other(month.slices),
    }


def draw(state: ChartState, runtime: Runtime[ChartContext]) -> ChartState:
    month: Month = Month.model_validate_json(state["month"])
    return {"chart": render(month, THEMES[runtime.context.theme], runtime.context.place)}


def after_collect(state: ChartState) -> str:
    return "draw" if state["month"] else END


# ty 0.0.95 does not see that a TypedDict has __optional_keys__, see `Agent` in agent.py.
type ChartGraph = CompiledStateGraph[ChartState, ChartContext, ChartState, ChartState]  # ty: ignore[invalid-type-arguments]


def build_chart_graph() -> ChartGraph:
    """No checkpointer of its own: as a node of the post flow it is checkpointed with it."""
    graph: StateGraph[ChartState, ChartContext, ChartState, ChartState] = StateGraph(  # ty: ignore[invalid-type-arguments]
        ChartState,  # ty: ignore[invalid-argument-type]
        context_schema=ChartContext,
    )
    graph.add_node("collect", collect)
    graph.add_node("draw", draw)
    graph.add_edge(START, "collect")
    graph.add_conditional_edges("collect", after_collect, ["draw", END])
    graph.add_edge("draw", END)
    return graph.compile()
