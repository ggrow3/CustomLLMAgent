# Python client

`agent_client.py` is one file. It needs Python 3.12 and `httpx2` (the version pinned in the
repository's `pyproject.toml`). Copy it next to your program, or add this folder to `PYTHONPATH`.

```python
import asyncio
from agent_client import AgentClient

async def main():
    async with AgentClient("http://127.0.0.1:8787", "agk_...") as agent:
        thread_id = await agent.start_run("add a function that reverses a string, with a test")
        approved = set()
        async for event in agent.stream(thread_id):
            if event.type == "approval_request" and event.data["tool_call_id"] not in approved:
                approved |= {call["tool_call_id"] for call in await agent.approve_all(thread_id)}
        print(await agent.cost(thread_id))
        for file in await agent.artifacts(thread_id):
            await agent.download(thread_id, file["kind"], file["path"], to=file["path"].split("/")[-1])

asyncio.run(main())
```

The key is made on the API keys page of the UI. Its scopes decide what the client may do:
`read` to look, `run` to start and steer runs, `approve` to answer approvals, `admin` to change
model configuration. A call the key may not make raises `ApiError` with `status` 403 and the
missing scope in `detail["scope"]`.

`start_run` takes the same choices as the New run form. For example,
`metacognition={"critic": True}` adds the critic to that run alone;
`await agent.metacognition()` lists the features, the server's defaults and
where each comes from in the repository. For a run started with
`metacognition={"sources": True}`, `await agent.files_used(thread_id)` lists
the workspace files it read, searched or changed.

`await agent.follow_up(thread_id, "now add a multiply function")` sends a new
prompt to a run that has ended. It continues in the same thread, with the
files and the conversation it has; `thread(thread_id)["turn"]` counts the
prompts.

The full list of routes is the OpenAPI schema: `await agent.openapi()`, or
`GET /api/v1/openapi.json`.
