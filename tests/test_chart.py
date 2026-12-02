"""The chart subgraph: last calendar month, dong and roubles, at most eight slices, a feed-sized PNG."""

import struct
from datetime import date
from decimal import Decimal

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from expense_tracker.chart import (
    HEIGHT,
    LIGHT,
    OTHER,
    WIDTH,
    Month,
    Slice,
    describe,
    folded,
    inside_other,
    last_month,
    render,
    subtitle,
    tally,
)
from expense_tracker.expenses import Category, CategoryTotal, NewExpense, Period, add_expenses, summary
from expense_tracker.monthly import ReportContext, ReportState, build_report_graph, full_caption, month_report
from expense_tracker.rates import Rates
from tests.conftest import RATES, FixedRates, requires_db
from tests.scripted import scripted

NOVEMBER: Period = Period(start=date(2026, 11, 1), end=date(2026, 12, 1))
# Round rates keep the expected figures easy to check by hand: 10 000 ₫ = 30 ₽, 1 $ = 90 ₽.
ROUND: Rates = Rates(
    on=date(2026, 12, 1), rub={"RUB": Decimal(1), "VND": Decimal("0.003"), "USD": Decimal(90)}
)


@pytest.mark.parametrize(
    ("today", "start", "end"),
    [
        (date(2026, 12, 2), date(2026, 11, 1), date(2026, 12, 1)),
        (date(2026, 12, 1), date(2026, 11, 1), date(2026, 12, 1)),  # the first day still means last month
        (date(2027, 1, 31), date(2026, 12, 1), date(2027, 1, 1)),  # across the new year
        (date(2028, 3, 15), date(2028, 2, 1), date(2028, 3, 1)),  # a leap February
    ],
)
def test_last_month_is_the_whole_calendar_month_before(today: date, start: date, end: date) -> None:
    assert last_month(today) == Period(start=start, end=end)


def total(category: Category, now: int, before: int = 0, currency: str = "VND") -> CategoryTotal:
    return CategoryTotal(
        category=category, currency=currency, total=Decimal(now), count=1, previous_total=Decimal(before)
    )


def test_every_currency_goes_into_dong_and_roubles() -> None:
    month: Month = tally(
        [
            total(Category.GROCERIES, 1_000_000, 500_000),
            total(Category.GROCERIES, 30, 0, "USD"),  # 2 700 ₽ = 900 000 ₫, same category
            total(Category.TAXI, 200_000),
            total(Category.CAFE, 50, 0, "XYZ"),  # no rate: kept out, and said so
            total(Category.COFFEE, 0, 300_000),  # spent only the month before: not a slice
        ],
        ROUND,
        NOVEMBER,
    )
    assert [(s.name, s.vnd, s.rub, s.previous_vnd) for s in month.slices] == [
        ("Продукты", Decimal(1_900_000), Decimal(5700), Decimal(500_000)),
        ("Такси", Decimal(200_000), Decimal(600), Decimal(0)),
    ]
    assert (month.vnd, month.rub, month.previous_vnd) == (
        Decimal(2_100_000),
        Decimal(6300),
        Decimal(500_000),
    )
    assert month.unconverted == {"XYZ": Decimal(50)}
    assert month.rub_per_10000_vnd == Decimal("30.00")


def slices(*amounts: int) -> list[Slice]:
    return [
        Slice(name=f"c{n}", vnd=Decimal(a), rub=Decimal(a) / 1000, previous_vnd=Decimal(0))
        for n, a in enumerate(amounts)
    ]


def test_a_tail_past_seven_folds_into_one_gray_slice() -> None:
    eight: list[Slice] = slices(9, 8, 7, 6, 5, 4, 3, 2)
    assert folded(eight) == eight  # an eighth slice of its own beats an «Остальное» of one
    ten: list[Slice] = folded(slices(9000, 8000, 7000, 6000, 5000, 4000, 3000, 2000, 1000, 500))
    assert [s.name for s in ten] == ["c0", "c1", "c2", "c3", "c4", "c5", "c6", OTHER]
    assert (ten[-1].vnd, ten[-1].rub) == (Decimal(3500), Decimal("3.5"))


def test_the_caption_says_what_the_gray_slice_holds() -> None:
    eleven: Month = tally(
        [total(c, 1_000_000 * (12 - n)) for n, c in enumerate(list(Category)[:11])], ROUND, NOVEMBER
    )
    assert inside_other(eleven.slices) == (
        "В «Остальное» вошли: такси — 5 000 000 ₫ (15 000 ₽), "
        "подписки на сервисы — 4 000 000 ₫ (12 000 ₽), аптека — 3 000 000 ₫ (9 000 ₽), "
        "путешествия — 2 000 000 ₫ (6 000 ₽)."
    )
    assert inside_other(slices(9, 8, 7, 6, 5, 4, 3, 2)) == ""  # nothing folded, nothing to explain


def test_full_caption_keeps_the_gray_slice_line_when_the_model_is_silent() -> None:
    other: str = "В «Остальное» вошли: аптека — 1 ₫ (0 ₽)."
    assert full_caption({"caption": "Ноябрь.", "other": other}, "нет слов") == f"Ноябрь.\n\n{other}"
    assert full_caption({"caption": "", "other": other}, "нет слов") == f"нет слов\n\n{other}"
    assert full_caption({"caption": "Ноябрь.", "other": ""}, "нет слов") == "Ноябрь."


def test_the_model_gets_both_currencies_shares_and_changes() -> None:
    month: Month = tally(
        [total(Category.RENT, 900_000, 600_000), total(Category.COFFEE, 100_000)], ROUND, NOVEMBER
    )
    assert describe(month).splitlines() == [
        "Месяц: Ноябрь 2026",
        "Всего: 1 000 000 ₫ = 3 000 ₽, +67% к прошлому месяцу",
        "Оплата за квартиру: 900 000 ₫ = 2 700 ₽, 90% трат, +50% к прошлому месяцу",
        "Кофе: 100 000 ₫ = 300 ₽, 10% трат",
    ]
    first: Month = tally([total(Category.RENT, 900_000)], ROUND, NOVEMBER)
    assert "сравнивать не с чем" in describe(first)
    assert describe(first, "во Вьетнаме (Нячанг)").splitlines()[1] == "Где живёт семья: во Вьетнаме (Нячанг)"


def test_the_place_goes_after_the_subtitle_when_set() -> None:
    assert subtitle("во Вьетнаме (Нячанг)") == "Траты семьи во Вьетнаме (Нячанг)"
    assert subtitle("") == "Траты семьи"


def png_size(image: bytes) -> tuple[int, int]:
    assert image.startswith(b"\x89PNG\r\n\x1a\n")
    width: int
    height: int
    width, height = struct.unpack(">II", image[16:24])  # IHDR comes first
    return width, height


def test_the_picture_is_feed_sized_in_both_themes() -> None:
    month: Month = tally(
        [total(c, 100_000 * (n + 1)) for n, c in enumerate(Category)],  # all twelve: the tail folds
        RATES,
        NOVEMBER,
    )
    assert png_size(render(month)) == (WIDTH, HEIGHT) == (1080, 1350)
    assert png_size(render(month, LIGHT)) == (1080, 1350)


@requires_db
async def test_a_month_is_compared_with_the_calendar_month_before(session: AsyncSession) -> None:
    """October has 31 days, November 30: the same-length default would drop 1 October."""
    await add_expenses(
        session,
        1,
        [
            NewExpense(amount=Decimal(100), category=Category.CAFE, spent_on=date(2026, 10, 1)),
            NewExpense(amount=Decimal(300), category=Category.CAFE, spent_on=date(2026, 11, 30)),
            NewExpense(amount=Decimal(999), category=Category.CAFE, spent_on=date(2026, 12, 1)),
        ],
    )
    october: Period = Period(start=date(2026, 10, 1), end=date(2026, 11, 1))
    cafe: CategoryTotal = (await summary(session, NOVEMBER, october))[0]
    assert (cafe.total, cafe.previous_total) == (Decimal(300), Decimal(100))
    with pytest.raises(ValueError, match="does not end"):
        await summary(session, NOVEMBER, Period(start=date(2026, 9, 1), end=date(2026, 10, 1)))


async def spend(sessions: async_sessionmaker[AsyncSession], *items: NewExpense) -> None:
    session: AsyncSession
    async with sessions() as session:
        await add_expenses(session, 1, list(items))


GROCERIES: NewExpense = NewExpense(
    amount=Decimal(60000), category=Category.GROCERIES, spent_on=date(2026, 11, 5)
)


def context(sessions: async_sessionmaker[AsyncSession], *answers: AIMessage | Exception) -> ReportContext:
    return ReportContext(
        sessions=sessions, rates=FixedRates(), today=date(2026, 12, 8), model=scripted(*answers)
    )


@requires_db
async def test_the_report_is_about_last_month_only(sessions: async_sessionmaker[AsyncSession]) -> None:
    taxi: NewExpense = NewExpense(amount=Decimal(777000), category=Category.TAXI, spent_on=date(2026, 12, 2))
    await spend(sessions, GROCERIES, taxi)
    result: ReportState = await month_report(build_report_graph(), context(sessions, AIMessage(" Ноябрь. ")))
    assert result["figures"].startswith("Месяц: Ноябрь 2026\nВсего: 60 000 ₫ = ")
    assert "Такси" not in result["figures"]  # December is not in November's report
    assert png_size(result["chart"]) == (1080, 1350)
    assert result["caption"] == "Ноябрь."


@requires_db
async def test_nothing_spent_no_picture_and_no_model(sessions: async_sessionmaker[AsyncSession]) -> None:
    result: ReportState = await month_report(build_report_graph(), context(sessions))  # empty script
    assert result["figures"] == ""
    assert "caption" not in result


@requires_db
async def test_the_picture_survives_a_silent_model(sessions: async_sessionmaker[AsyncSession]) -> None:
    await spend(sessions, GROCERIES)
    result: ReportState = await month_report(
        build_report_graph(), context(sessions, ConnectionError("provider down"))
    )
    assert png_size(result["chart"]) == (1080, 1350)
    assert result["caption"] == ""


@requires_db
async def test_no_rate_no_chart(sessions: async_sessionmaker[AsyncSession]) -> None:
    """Without the Bank's rate the roubles cannot be counted: the run fails instead of half a chart."""
    await spend(sessions, GROCERIES)
    ctx: ReportContext = ReportContext(
        sessions=sessions, rates=FixedRates(None), today=date(2026, 12, 8), model=scripted()
    )
    with pytest.raises(ConnectionError):
        await month_report(build_report_graph(), ctx)
