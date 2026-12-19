import asyncio
import os

import pytest
from test_agent import WEATHER, calls, result
from test_city_rules import ambiguous, blocks, current, places
from test_clarification_integration import live as live
from test_integration import database as database
from test_jobs import event, inbox, sent

from app.llm import Completion, LLMError, ToolCall
from app.tool_contracts import ToolDataError

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get("RUN_INTEGRATION") != "1", reason="PostgreSQL Docker"),
]


def configure(s, *items):
    reads = (WEATHER, ToolCall("other", "get_weather", {"city": "Омск"}))[: len(items)]
    s.llm.side_effect = [calls(*reads), Completion('{"order":"original"}', {}, "stop")]
    s.mcp.read.return_value = items


async def test_two_cards_restart_copy_retry_and_double_click(live):
    s, q = live, inbox(live)
    configure(s, ambiguous(), ambiguous("Омск"))
    await q.ingest([event(1, "Погода в Казани и Омске")])
    await q.process(41)
    answer = sent(s)
    choices = blocks(answer)
    assert len(choices) == 4
    first = next(x for x in choices if "Казань" in x)
    button = answer[-1].reply_markup.inline_keyboard[-1][0].callback_data
    await s.repo.initialize()
    q = inbox(s)
    before = s.llm.await_count
    await q.ingest([event(2, first, 42), event(3, first), event(4, first), event(5, first)])
    await q.process(42)
    assert "недоступен" in sent(s)[-1].text
    s.mcp.read.side_effect = [
        ToolDataError("weather_timeout"),
        (current(places()[0]),),
        (current(places("Омск")[1]),),
    ]
    await q.process(41)
    assert "вовремя" in sent(s)[-1].text
    await q.process(41)
    assert "Казань" in sent(s)[-1].text and "°C" in sent(s)[-1].text
    await q.process(41)
    assert "недоступен" in sent(s)[-1].text
    await asyncio.gather(
        q.ingest([event(6, button, callback=True)]), q.ingest([event(7, button, callback=True)])
    )
    await q.process(41)
    assert "Омск" in sent(s)[-1].text
    await q.process(41)
    assert "недоступен" in sent(s)[-1].text
    assert s.mcp.read.await_count == 4 and s.llm.await_count == before
    assert s.mcp.read.await_args.args[0][0].selected_place == 2
    assert await s.pool.fetchval("SELECT count(*) FROM weather_choices") == 0


async def test_pages_all_options_reachable_exact_selection_and_expiry(live):
    s, q = live, inbox(live)
    configure(s, ambiguous(count=11))
    await q.ingest([event(1, "Погода в Казани")])
    await q.process(41)
    options = blocks(sent(s))
    assert len(options) == 8
    first = sent(s)[-1]
    assert "11" in first.text and "ещё 3" in first.text.lower()
    more = first.reply_markup.inline_keyboard[-1][-1].callback_data
    assert len(more.encode()) <= 64
    await q.ingest([event(2, more, callback=True)])
    old = len(sent(s))
    await q.process(41)
    last = blocks(sent(s)[old:])
    assert len(last) == 3 and len(set(last + options)) == 11
    await q.ingest([event(3, last[-1] + "!"), event(4, last[-1]), event(5, more, callback=True)])
    await q.process(41)
    assert "недоступен" in sent(s)[-1].text
    await s.pool.execute("UPDATE weather_choices SET expires_at=now()")
    await q.process(41)
    await q.process(41)
    assert all("недоступен" in m.text for m in sent(s)[-2:])
    assert s.mcp.read.await_count == 1


async def test_why_pending_expiry_reset_bad_syntax_and_quota(live):
    s = live
    await s.send("/timezone UTC", 1)
    await s.send("/remind 2090-10-10T12:00 | тайная задача", 2)
    assert "ожидает подтверждения" in (await s.send("/why", 3)).text
    await s.pool.execute("UPDATE pending_reminders SET expires_at=now()")
    why = (await s.send("/why", 4)).text.lower()
    assert "истёк" in why and "тайная задача" not in why and "ожидает подтверждения" not in why
    await s.send("/remind 2090-10-11T12:00 | тайная задача", 5)
    await s.send("/reset", 6)
    assert "отменен" in (await s.send("/why", 7)).text.lower().replace("ё", "е")
    await s.send("/remind тайная задача", 8)
    why = (await s.send("/why", 9)).text
    assert "формат" in why.lower() and "тайная задача" not in why
    s.llm.side_effect = LLMError("quota")
    await s.send("Что такое хеш?", 10)
    assert "лимит" in (await s.send("/why", 11)).text.lower()
    assert "пока нет" in (await s.send("/why", 12, 42)).text


async def test_why_weather_no_results_and_untrusted_query(live):
    s = live
    configure(s, current(places()[0]))
    await s.send("Погода в Казани", 1)
    why = (await s.send("/why", 2)).text
    assert "Казань" in why and "Татарстан" in why and "56.11" not in why
    s.llm.side_effect = [calls(ToolCall("other", "get_weather", {"city": "private-input-8371"}))]
    s.mcp.read.return_value = (result({"source": "Open-Meteo", "status": "not_found"}),)
    await s.send("Погода в private-input-8371", 3)
    why = (await s.send("/why", 4)).text
    assert "не найден" in why and "private-input" not in why and "успешно" not in why


async def test_selection_race_button_and_copy_one_mcp_read(live):
    s, q = live, inbox(live)
    configure(s, ambiguous())
    await q.ingest([event(1, "Погода в Казани")])
    await q.process(41)
    pick = blocks(sent(s))[0]
    button = sent(s)[-1].reply_markup.inline_keyboard[0][0].callback_data
    await q.ingest([event(2, pick), event(3, button, callback=True)])
    entered, release = asyncio.Event(), asyncio.Event()

    async def delayed(*args):
        entered.set()
        await release.wait()
        return (current(places()[0]),)

    s.mcp.read.side_effect = delayed
    task = asyncio.create_task(q.process(41))
    from app.storage import BusyError

    try:
        await asyncio.wait_for(entered.wait(), 5)
        with pytest.raises(BusyError):
            await inbox(s).process(41)
    finally:
        release.set()
        await task
    await q.process(41)
    assert s.mcp.read.await_count == 2
    assert "недоступен" in sent(s)[-1].text


async def test_auto_then_copy_compound_and_why(live):
    s, q = live, inbox(live)
    original, other = places("Славянск")
    original.update(country="Украина", country_code="UA", region="Донецкая область")
    other.update(name="Славянск-на-Кубани", population=100000, region="Краснодарский край")
    configure(s, current(original, [other]))
    s.llm.side_effect = [
        calls(ToolCall("call", "get_weather", {"city": "Славянск"})),
        Completion('{"order":"original"}', {}, "stop"),
    ]
    await q.ingest([event(1, "Погода в Славянске")])
    await q.process(41)
    assert "Украина" in sent(s)[0].text and "°C" in sent(s)[0].text
    block = next(x for x in blocks(sent(s)) if "Славянск-на-Кубани" in x)
    s.mcp.read.return_value = (current(other),)
    await q.ingest([event(2, block), event(3, "/why")])
    await q.process(41)
    await q.process(41)
    assert "Славянск-на-Кубани" in sent(s)[-2].text and "°C" in sent(s)[-2].text
    assert "Славянск-на-Кубани" in sent(s)[-1].text
    assert s.llm.await_count == 2 and s.mcp.read.await_count == 2
