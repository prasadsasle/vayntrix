"""Connect to a running VAYNTRIX MCP endpoint exactly like an AI assistant would and exercise every tool.
Usage:  python scripts/mcp_smoke_test.py http://127.0.0.1:8000/mcp"""
import asyncio
import json
import sys

from mcp import ClientSession
try:                                    # newer SDK name first, older name as fallback
    from mcp.client.streamable_http import streamable_http_client as streamablehttp_client
except ImportError:
    from mcp.client.streamable_http import streamablehttp_client

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/mcp"
Q = "Review the monthly expenses, compare against trend and tell me where I'm overspending and any anomalies"


async def call(s, name, **args):
    r = await s.call_tool(name, args)
    if r.isError:
        raise RuntimeError(f"{name} returned an MCP error: {r.content}")
    return r.structuredContent if getattr(r, "structuredContent", None) else json.loads(r.content[0].text)


async def main():
    async with streamablehttp_client(URL) as (rd, wr, _):
        async with ClientSession(rd, wr) as s:
            await s.initialize()
            tools = [t.name for t in (await s.list_tools()).tools]
            print("tools:", tools)
            print("reset ->", (await call(s, "reset_demo_data"))["ok"])
            ds = await call(s, "list_datasets")
            print("datasets:", [d["dataset"] for d in ds["datasets"]])
            bad = await call(s, "run_task", question="x", dataset="nope")
            print("bad dataset ->", bad)
            t = await call(s, "run_task", question=Q, dataset="budget_planted")
            sg = await call(s, "run_single_agent", question=Q, dataset="budget_planted")
            print("started:", t["job_id"], sg["job_id"])
            for _ in range(120):
                a = await call(s, "get_task_status", job_id=t["job_id"])
                b = await call(s, "get_task_status", job_id=sg["job_id"])
                if a["status"] in ("done", "failed") and b["status"] in ("done", "failed"):
                    break
                await asyncio.sleep(1)
            print("status:", a["status"], b["status"])
            res = await call(s, "get_task_result", job_id=t["job_id"])
            print("TEAM ANSWER:", res["result"]["answer"][:600])
            print("single:", (await call(s, "get_task_result", job_id=sg["job_id"]))["result"]["answer"][:300])
            tr = await call(s, "get_task_trace", job_id=t["job_id"])
            print("trace events:", tr["n_events"], sorted({e["agent"] for e in tr["trace"]}))
            cmp_ = await call(s, "compare_results", team_job_id=t["job_id"], single_job_id=sg["job_id"])
            print("compare:", json.dumps(cmp_["summary"]))
            pend = await call(s, "list_pending_actions")
            print("pending:", len(pend["pending"]))
            if pend["pending"]:
                print("decide:", await call(s, "decide_action", action_id=pend["pending"][0]["id"], decision="rejected"))
            print("status of unknown id ->", await call(s, "get_task_status", job_id="job_nope"))
            print("info:", (await call(s, "get_system_info"))["tasks_by_status"])
    print("SMOKE TEST PASSED")

asyncio.run(main())
