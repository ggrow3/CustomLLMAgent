"""The Graph tab: nodes that can be dragged, the run traced on them, a replay of the path, and
the published research behind each metacognition feature."""

from __future__ import annotations

import re
from urllib.parse import urlparse

from playwright.async_api import expect

from app import metacognition as meta
from tests.conftest import Script, call, text
from tests.phase13.support import local
from tests.ui.kit import ui

SURE = "\nConfidence: 0.9\nAssumptions: none\nUnknowns: none"
NODE = '[data-testid="graph-node"]'
ACTIVE = re.compile(r"\bactive\b")
HOSTS = {"arxiv.org", "doi.org"}


def two_writes() -> Script:
    return Script(call("write_file", path="a.txt", content="x\n"), call("write_file", path="b.txt", content="y\n"),
                  text("done" + SURE))


def shown_time(ms: float) -> str:
    """As the page writes a duration (ui/src/api.ts formatTook)."""
    if ms < 1000:
        return f"{round(ms)} ms"
    if ms < 60000:
        return f"{int(ms / 1000 * 10 + 0.5) / 10:.1f} s"
    return f"{int(ms // 60000)} min {round((ms % 60000) / 1000)} s"


async def box_of(page, name: str) -> dict[str, float]:
    return await page.locator(f'{NODE}[data-node="{name}"]').bounding_box()


def test_every_feature_lists_checked_research_or_says_there_is_none():
    assert set(meta.RESEARCH) == set(meta.FEATURES)
    assert meta.RESEARCH["sources"] == ()  # bookkeeping: nothing to cite
    for name, papers in meta.RESEARCH.items():
        if name != "sources":
            assert papers, name
        for paper in papers:
            assert set(paper) == {"title", "authors", "year", "url"}
            assert paper["title"].strip() and paper["authors"].strip()
            assert 1970 <= paper["year"] <= 2025
            link = urlparse(paper["url"])
            assert link.scheme == "https" and link.netloc in HOSTS and len(link.path) > 1, paper["url"]
    listed = {f["id"]: f["research"] for f in meta.feature_list("light")}
    assert listed == {name: [dict(p) for p in papers] for name, papers in meta.RESEARCH.items()}
    # The same paper is one entry wherever it is listed.
    by_url: dict[str, dict] = {}
    for papers in meta.RESEARCH.values():
        for paper in papers:
            assert by_url.setdefault(paper["url"], paper) == paper


async def test_graph_endpoint_returns_the_compiled_edges(tmp_path):
    async with local(tmp_path, Script(text("done")), safety="sandboxed") as (box, me):
        for mode in ("coding", "research", "writing"):
            shown = (await me.get(f"/graph?mode={mode}")).json()
            drawn = box.h.graph.get_graph(mode)
            assert [(e["source"], e["target"], e["conditional"]) for e in shown["edges"]] == [
                (e.source, e.target, bool(e.conditional)) for e in drawn.edges], mode
            ends = {name for e in shown["edges"] for name in (e["source"], e["target"])}
            assert set(shown["nodes"]) <= ends and {"__start__", "__end__"} <= ends
        plain = (await me.get("/graph?metacognition=off")).json()
        assert all("Monitor" not in (e["source"], e["target"]) for e in plain["edges"]) and plain["edges"]
        parts = {p["id"]: p for p in shown["metacognition"]["features"]}
        assert parts["critic"]["research"][0]["url"] == "https://arxiv.org/abs/2303.17651"
        assert parts["sources"]["research"] == []


async def test_ui_nodes_can_be_dragged_and_the_layout_is_remembered(tmp_path):
    async with ui(tmp_path, Script(call("write_file", path="a.txt", content="x\n"), text("done" + SURE))) as view:
        page = view.page
        thread_id = await view.start_run()
        await view.wait_status(thread_id, "done")
        await page.goto(f"{view.base}/threads/{thread_id}?tab=graph")
        await expect(page.locator(NODE).first).to_be_visible()
        await expect(page.get_by_test_id("graph-reset")).to_be_disabled()
        # The layout spreads the nodes: no two sit on the same spot.
        spots = await page.locator(NODE).evaluate_all(
            "els => els.map(e => { const r = e.getBoundingClientRect(); return Math.round(r.x) + ':' + Math.round(r.y) })")
        assert len(set(spots)) == len(spots) > 5

        before = await box_of(page, "Plan")
        other = await box_of(page, "Execute")
        await page.mouse.move(before["x"] + before["width"] / 2, before["y"] + before["height"] / 2)
        await page.mouse.down()
        await page.mouse.move(before["x"] + before["width"] / 2 + 90, before["y"] + before["height"] / 2 + 40, steps=8)
        await page.mouse.up()
        after = await box_of(page, "Plan")
        assert after["x"] - before["x"] > 40 and after["y"] - before["y"] > 15
        assert await box_of(page, "Execute") == other  # only the dragged node moved
        # A drag is not a click: the graph is still shown, the timeline is not filtered.
        await expect(page.get_by_test_id("graph")).to_be_visible()
        assert "node=" not in page.url
        await expect(page.get_by_test_id("graph-reset")).to_be_enabled()
        # Zoom makes the nodes larger and smaller; Fit brings the whole graph back into view.
        size = (await box_of(page, "Execute"))["width"]
        await page.get_by_test_id("graph-zoom-in").click()
        await page.wait_for_timeout(400)
        assert (await box_of(page, "Execute"))["width"] > size
        await page.get_by_test_id("graph-zoom-out").click()
        await page.get_by_test_id("graph-zoom-out").click()
        await page.wait_for_timeout(400)
        assert (await box_of(page, "Execute"))["width"] < size
        await page.get_by_test_id("graph-fit").click()
        await page.wait_for_timeout(400)
        await page.get_by_test_id("graph-svg").evaluate("e => e.scrollIntoView({block: 'end'})")
        await view.shot("extras", "graph-dragged")

        # It is remembered across a reload, for this drawing only.
        await page.reload()
        await expect(page.locator(NODE).first).to_be_visible()
        await expect(page.get_by_test_id("graph-reset")).to_be_enabled()
        stored = await page.evaluate("() => JSON.parse(localStorage.getItem('graph-layout:coding:on'))")
        assert list(stored) == ["Plan"]
        assert await page.evaluate("() => localStorage.getItem('graph-layout:coding:off')") is None

        moved = await box_of(page, "Plan")
        await page.get_by_test_id("graph-reset").click()
        await expect(page.get_by_test_id("graph-reset")).to_be_disabled()
        await expect(page.locator(NODE).first).to_be_visible()
        assert await page.evaluate("() => localStorage.getItem('graph-layout:coding:on')") is None
        assert await box_of(page, "Plan") != moved
        assert await page.evaluate("() => window.__graphRenders") == 1  # placed again, not laid out again

        # A click still shows that node's events; Enter does too.
        await page.locator(f'{NODE}[data-node="Plan"]').click()
        await expect(page.get_by_test_id("timeline")).to_be_visible()
        assert "node=Plan" in page.url
        await page.goto(f"{view.base}/threads/{thread_id}?tab=graph")
        await page.locator(f'{NODE}[data-node="Execute"]').focus()
        await page.keyboard.press("Enter")
        await expect(page.get_by_test_id("timeline")).to_be_visible()
        assert "node=Execute" in page.url


async def test_ui_graph_traces_the_run_and_replays_it(tmp_path):
    async with ui(tmp_path, two_writes(), safety="safe") as view:
        page = view.page
        thread_id = await view.start_run(safety="safe")
        for _ in range(2):  # each write waits for a yes, and the run comes back to Execute
            await view.wait_status(thread_id, "awaiting_approval")
            await page.goto(f"{view.base}/threads/{thread_id}")
            await page.get_by_test_id("approve").click()
            await expect(page.get_by_test_id("approval-panel")).to_be_hidden()
        await view.wait_status(thread_id, "done")
        events = [e for e in await view.h.events(thread_id) if e.type == "node"]
        order = [e.data["name"] for e in events]
        assert len(order) > len(set(order))  # the run came back to a node

        await page.goto(f"{view.base}/threads/{thread_id}?tab=graph")
        graph = page.get_by_test_id("graph-svg")
        await expect(page.locator(NODE).first).to_be_visible()
        # The strip is the path, in order.
        steps = page.get_by_test_id("trace-step")
        names = page.get_by_test_id("trace-name")
        await expect(names).to_have_text(order)
        # Each node reached carries the order it was first reached in, and how often it ran.
        first = list(dict.fromkeys(order))
        for name in first:
            node = page.locator(f'{NODE}[data-node="{name}"]')
            await expect(node.get_by_test_id("graph-node-order")).to_have_text(str(first.index(name) + 1))
            times = node.get_by_test_id("graph-node-times")
            if order.count(name) > 1:
                await expect(times).to_have_text(f"ran {order.count(name)} times")
            else:
                await expect(times).to_have_count(0)
        drawn = await page.locator(NODE).evaluate_all("els => els.map(e => e.dataset.node)")
        for name in set(drawn) - set(order):
            await expect(page.locator(f'{NODE}[data-node="{name}"]')).not_to_have_class(re.compile(r"\bvisited\b"))
        # Each step says how long it ran; a node shows all its visits together; the strip has the total.
        took = {e.id: None for e in events}
        every = await view.h.events(thread_id)
        for at, e in enumerate(every):
            if e.type == "node":
                end = next(x for x in every[at + 1:] if x.type in ("node", "run_end", "turn"))
                took[e.id] = max(0, round((end.ts - e.ts) * 1000))
        # The times are the ones the server recorded, not when the page received each event.
        await expect(page.get_by_test_id("trace-time")).to_have_text([shown_time(took[e.id]) for e in events])
        for name in first:
            spent = sum(took[e.id] for e in events if e.data["name"] == name)
            await expect(page.locator(f'{NODE}[data-node="{name}"]').get_by_test_id("graph-node-time")).to_have_text(
                shown_time(spent))
        await expect(page.get_by_test_id("trace-total")).to_have_text(
            f"{len(order)} steps · {shown_time(sum(took.values()))}")
        await expect(page.locator(f'{NODE}:not(.visited)').get_by_test_id("graph-node-time")).to_have_count(0)
        # The run is over: nothing is running, nothing is animated.
        await expect(graph.locator(f"{NODE}.active")).to_have_count(0)
        await expect(page.get_by_test_id("graph-node-running")).to_have_count(0)
        await expect(graph.locator(".vue-flow__edge.animated")).to_have_count(0)
        # The edges taken are the consecutive pairs of the path, from the start.
        pairs = {f"{a}->{b}" for a, b in zip(["__start__", *order], order)}
        taken = set(await graph.locator(".vue-flow__edge.taken").evaluate_all("els => els.map(e => e.dataset.id)"))
        all_edges = set(await graph.locator(".vue-flow__edge").evaluate_all("els => els.map(e => e.dataset.id)"))
        assert taken == pairs & all_edges and taken
        assert all_edges - taken  # some path was not taken, and is drawn as such
        await graph.evaluate("e => e.scrollIntoView({block: 'end'})")
        await view.shot("extras", "graph-trace")

        # Replay walks the path one step at a time and comes back to the live view.
        await page.evaluate(
            """() => {
                const host = document.querySelector('[data-testid="graph-svg"]')
                window.__lit = []
                new MutationObserver(() => {
                    const active = host.querySelector('[data-testid="graph-node"].active')
                    const name = active ? active.dataset.node : null
                    if (name !== window.__lit[window.__lit.length - 1]) window.__lit.push(name)
                }).observe(host, {subtree: true, attributes: true, attributeFilter: ['class']})
            }"""
        )
        await page.get_by_test_id("replay").click()
        await expect(graph).to_have_attribute("data-replaying", "true")
        await expect(page.get_by_test_id("replay-step")).to_contain_text(f"of {len(order)}")
        await page.get_by_test_id("replay-pause").click()  # paused: it stays on one step
        held = await page.get_by_test_id("replay-step").inner_text()
        await expect(graph.locator(f"{NODE}.active")).to_have_count(1)
        await expect(graph.locator(".vue-flow__edge.animated")).to_have_count(1)
        await expect(page.get_by_test_id("graph-node-running")).to_have_text("here")
        await view.shot("extras", "graph-replay")
        await page.wait_for_timeout(900)
        assert await page.get_by_test_id("replay-step").inner_text() == held
        await page.get_by_test_id("replay-pause").click()
        await expect(graph).to_have_attribute("data-replaying", "false", timeout=len(order) * 700 + 3000)
        await expect(graph.locator(f"{NODE}.active")).to_have_count(0)
        lit = [name for name in await page.evaluate("() => window.__lit") if name]
        collapsed = [name for i, name in enumerate(order) if i == 0 or order[i - 1] != name]
        assert lit == collapsed, (lit, order)
        await expect(names).to_have_text(order)

        # Stop ends a replay at once.
        await page.get_by_test_id("replay").click()
        await page.get_by_test_id("replay-stop").click()
        await expect(graph).to_have_attribute("data-replaying", "false")
        await expect(page.get_by_test_id("replay")).to_be_visible()

        # A step of the strip opens its event in the timeline.
        await steps.nth(2).click()
        await expect(page.get_by_test_id("timeline")).to_be_visible()
        assert f"event={events[2].id}" in page.url
        await expect(page.locator(f'[data-testid="event"][data-id="{events[2].id}"]')).to_have_class(
            re.compile(r"\bselected\b"))


async def test_ui_graph_marks_the_running_node_and_respects_reduced_motion(tmp_path):
    script = Script(call("write_file", path="a.txt", content="x\n"), text("done" + SURE))
    async with ui(tmp_path, script, safety="safe") as view:
        page = view.page
        thread_id = await view.start_run(safety="safe")
        await view.wait_status(thread_id, "awaiting_approval")
        await page.goto(f"{view.base}/threads/{thread_id}?tab=graph")
        graph = page.get_by_test_id("graph-svg")
        running = graph.locator(f"{NODE}.active")
        await expect(running).to_have_count(1)
        name = await running.get_attribute("data-node")
        order = [e.data["name"] for e in await view.h.events(thread_id) if e.type == "node"]
        assert name == order[-1]
        await expect(running.get_by_test_id("graph-node-running")).to_have_text("running")
        await expect(running).to_have_attribute("aria-label", re.compile("running now"))
        await expect(page.get_by_test_id("trace-step").last).to_have_class(re.compile(r"\brunning\b"))
        # The edge it came in by moves.
        animated = graph.locator(".vue-flow__edge.animated")
        await expect(animated).to_have_count(1)
        assert await animated.get_attribute("data-id") == f"{order[-2]}->{order[-1]}"
        assert await running.evaluate("e => getComputedStyle(e).animationName") == "gnode-pulse"
        await view.shot("extras", "graph-running")

        # With reduced motion nothing moves, and the running node is still marked.
        await page.emulate_media(reduced_motion="reduce")
        assert await running.evaluate("e => getComputedStyle(e).animationName") == "none"
        assert await animated.locator("path.vue-flow__edge-path").evaluate(
            "e => getComputedStyle(e).animationName") == "none"
        await expect(running.get_by_test_id("graph-node-running")).to_have_text("running")
        await expect(running).to_have_class(ACTIVE)


async def test_ui_research_links_are_shown_in_the_graph_and_on_the_new_run_form(tmp_path):
    async with ui(tmp_path, Script(text("done" + SURE))) as view:
        page = view.page
        thread_id = await view.start_run()
        await view.wait_status(thread_id, "done")
        await page.goto(f"{view.base}/threads/{thread_id}?tab=graph")
        for name, papers in meta.RESEARCH.items():
            cell = page.locator(f'[data-testid="graph-meta-feature"][data-value="{name}"]').get_by_test_id(
                "graph-meta-research")
            links = cell.get_by_test_id("paper-link")
            await expect(links).to_have_text([p["title"] for p in papers])
            for index, paper in enumerate(papers):
                link = links.nth(index)
                await expect(link).to_have_attribute("href", paper["url"])
                await expect(link).to_have_attribute("target", "_blank")
                await expect(link).to_have_attribute("rel", "noopener noreferrer")
                await expect(cell).to_contain_text(f"{paper['authors']}, {paper['year']}")
            if not papers:
                await expect(cell).to_contain_text("None: this one is bookkeeping")
        await page.locator('[data-testid="graph-meta-feature"][data-value="monitor"]').evaluate(
            "e => e.scrollIntoView({block: 'start'})")
        await view.shot("extras", "graph-research")

        await page.goto(view.base + "/new")
        shown = page.get_by_test_id("meta-research")
        await expect(shown).to_have_count(sum(1 for papers in meta.RESEARCH.values() if papers))
        first = shown.first.locator("a").first
        await expect(first).to_have_attribute("href", meta.RESEARCH["assess"][0]["url"])
        await expect(first).to_have_attribute("rel", "noopener noreferrer")
        await shown.last.evaluate("e => e.scrollIntoView({block: 'end'})")
        await view.shot("extras", "new-run-research")
