"""The planner and executor are told what the sandbox can do, and the Result tab shows saved pictures."""

from __future__ import annotations

import base64
import re
from pathlib import Path

from playwright.async_api import expect

from app.metacognition import ASSESSMENT_INSTRUCTIONS
from app.policy import ROLE_INSTRUCTIONS, SANDBOX_NOTE, system_prompt
from app.sandbox import docker_args
from tests.conftest import Script, call, harness, make_settings, text
from tests.ui.kit import ui

ROOT = Path(__file__).resolve().parents[2]
# A 2x2 red PNG.
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEElEQVR4nGP4z8AARAwQCgAf7gP9i18U1AAAAABJRU5ErkJggg==")
SVG = ('<svg xmlns="http://www.w3.org/2000/svg" width="120" height="120" viewBox="0 0 120 120">'
       '<polygon points="60,8 73,45 112,45 81,68 92,106 60,84 28,106 39,68 8,45 47,45" fill="gold" stroke="black"/>'
       '</svg>')


def test_the_planner_and_executor_prompts_say_what_the_sandbox_can_do():
    for role in ("planner", "executor"):
        assert SANDBOX_NOTE in ROLE_INSTRUCTIONS[role] and system_prompt(role) == ROLE_INSTRUCTIONS[role]
    assert [role for role, said in ROLE_INSTRUCTIONS.items() if SANDBOX_NOTE in said] == ["planner", "executor"]
    for said in ("no screen", "turtle", "save it to a file in the workspace", "network=true", "no apt, no sudo",
                 "instead of trying to install it"):
        assert said in SANDBOX_NOTE
    # The planner's format sentence is still last, so self-assessment is appended as before.
    assert ROLE_INSTRUCTIONS["planner"].endswith("one step per line, and nothing else.")
    assessed = system_prompt("planner", assess=True)
    assert SANDBOX_NOTE in assessed and assessed.endswith(ASSESSMENT_INSTRUCTIONS)
    assert SANDBOX_NOTE in system_prompt("executor", assess=True)
    # It states facts about the environment. It restricts nothing the model may say.
    assert "must not" not in SANDBOX_NOTE.lower() and "refuse" not in SANDBOX_NOTE.lower()


def test_the_note_matches_the_image_and_the_container():
    dockerfile = (ROOT / "sandbox" / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^FROM python:3\.12", dockerfile, re.M) and "Python 3.12" in SANDBOX_NOTE
    installed = re.search(r"^RUN pip install .*$", dockerfile, re.M).group(0).lower()
    named = re.search(r"installed with (.+?)\.", SANDBOX_NOTE).group(1)
    libraries = [name.strip().lower() for name in re.split(r",| and ", named) if name.strip()]
    assert libraries == ["pytest", "pillow", "matplotlib"]
    for library in libraries:
        assert f"{library}==" in installed, f"{library} is in the note but not in the image"
    assert "SANDBOX_NOTE" in dockerfile  # whoever edits the image is pointed at the note
    assert "MPLBACKEND=Agg" in dockerfile  # matplotlib draws to files: there is no screen

    args = docker_args("agent-sandbox:latest", ROOT, "true", network=False, name="n")
    assert args[args.index("--network") + 1] == "none" and "--read-only" in args
    assert args[args.index("--cap-drop") + 1] == "ALL" and any(a.startswith("/tmp:rw") for a in args)
    assert not any("DISPLAY" in a for a in args)
    asked = docker_args("agent-sandbox:latest", ROOT, "true", network=True, name="n")
    assert asked[asked.index("--network") + 1] == "bridge"


async def test_a_run_sends_the_note_at_index_0_to_both_roles(tmp_path):
    script = Script(text("done"))
    async with harness(make_settings(tmp_path, safety="sandboxed"), script) as h:
        assert (await h.run())["status"] == "done"
    for role, messages in script.requests:
        assert role in ("planner", "executor")
        assert SANDBOX_NOTE in str(messages[0].parts[0].content)


async def test_ui_result_tab_shows_the_pictures_a_run_saved(tmp_path):
    script = Script(call("write_file", path="star.py", content="print('saved star.svg')\n"), text("done"),
                    text("nothing to do"))
    async with ui(tmp_path, script) as view:
        page = view.page
        thread_id = await view.start_run("draw a star")
        await view.wait_status(thread_id, "done")
        workspace = view.h.workspace(thread_id)
        (workspace / "star.svg").write_text(SVG, encoding="utf-8")
        (workspace / "out").mkdir()
        (workspace / "out" / "dot.png").write_bytes(PNG)
        (workspace / "notes.txt").write_text("not a picture\n", encoding="utf-8")
        (workspace / "huge.png").write_bytes(PNG + b"\0" * (5 * 1024 * 1024))

        await page.goto(f"{view.base}/threads/{thread_id}?tab=result")
        shown = page.get_by_test_id("result-picture")
        await expect(shown).to_have_count(2)
        assert sorted([await shown.nth(i).get_attribute("data-path") for i in range(2)]) == ["out/dot.png", "star.svg"]
        for i in range(2):
            image = shown.nth(i).locator("img")
            await expect(image).to_have_js_property("complete", True)
            assert await image.evaluate("node => node.naturalWidth") > 0
            assert (await image.get_attribute("src")).startswith("data:image/")
            assert await image.get_attribute("alt")
        await expect(page.get_by_test_id("pictures-skipped")).to_contain_text("1 more not shown")
        star = page.locator('[data-testid="result-picture"][data-path="star.svg"]')
        await expect(star.locator("a")).to_have_attribute(
            "href", f"/api/v1/threads/{thread_id}/artifacts/workspace/star.svg")
        # The diff is still there, below the pictures.
        await expect(page.get_by_test_id("result-file")).to_contain_text(["star.py"])
        await view.shot("extras", "result-pictures")

        # A run that saved no picture has no such section.
        other = await view.start_run("say done")
        await view.wait_status(other, "done")
        await page.goto(f"{view.base}/threads/{other}?tab=result")
        await expect(page.get_by_test_id("result-empty")).to_be_visible()
        await expect(page.get_by_test_id("result-pictures")).to_have_count(0)
