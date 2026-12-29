"""Comprehensive unit and MCP integration tests for Agent3D v2.1:
- Section 6: Self-description, JSON Schemas, Discovery API, dry-run validation,
  structured errors, API versioning, MCP discover/restore/mesh_op, long run_code & stdout.
- Section 28: Universal transactions, nested transactions, savepoints, dry-run,
  draft undo/redo, disk persistence & restart recovery, branching, diffing,
  3-way object-level merge & conflicts, partial operation revert, validated atomic commit.
- Section 06.22: Async Job Manager (submit, status, progress, pause, resume, cancel, result, logs).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent3d import API_VERSION, Agent3DError, MergeConflictError, Scene, TransactionError, __version__
from agent3d.api_registry import generate_mcp_schemas
from agent3d.errors import classify_error
from agent3d.sdk import run_code_snippet


def _base_doc() -> dict:
    return {
        "mode": "solid",
        "params": {"w": 0.4, "h": 0.2},
        "objects": {
            "base": {
                "shape": ["box", "$w", 0.4, "$h"],
                "at": [0.0, 0.0, 0.1],
                "material": {"preset": "obsidian"},
            },
            "orb": {
                "shape": ["sphere", 0.08],
                "at": [0.0, 0.0, 0.28],
                "material": {"preset": "gold"},
            },
        },
    }


class TestV21DiscoveryAndSchemas(unittest.TestCase):
    def test_version_schemas_help_capabilities_search_validate(self):
        self.assertEqual(__version__, API_VERSION)
        self.assertTrue(int(API_VERSION.split(".", 1)[0]) >= 2)

        with tempfile.TemporaryDirectory() as td:
            with Scene(Path(td) / "disc_proj") as s:
                self.assertEqual(s.api_version, API_VERSION)
                cat = s.catalog()
                self.assertEqual(cat["api_version"], API_VERSION)

                # 06.01 - 06.06: JSON Schema, help, units, ranges, defaults, examples, compatibility
                schema = s.schema("scene.render_photo")
                self.assertEqual(schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
                self.assertEqual(schema["properties"]["size"]["x-unit"], "px")
                self.assertEqual(schema["properties"]["spp"]["default"], 32)
                self.assertEqual(schema["properties"]["spp"]["minimum"], 1)

                all_schemas = s.schema()
                self.assertIn("scene.apply", all_schemas["operations"])
                self.assertIn("scene.restore", all_schemas["operations"])
                self.assertIn("scene.mesh_op", all_schemas["operations"])

                info = s.help("scene.modifier")
                self.assertEqual(info["sdk_method"], "Scene.modifier")
                self.assertEqual(info["requires_mode"], "solid")
                self.assertTrue(info["examples"])
                self.assertIn("E_OBJECT_NOT_FOUND", info["error_codes"])

                # 06.07 - 06.08: Capabilities & backend limits
                caps = s.capabilities()
                self.assertGreaterEqual(caps["platform"]["cpu_count"], 1)
                self.assertIn("cpu_path_tracer", caps["backends"])
                self.assertIn("vulkan_path_tracer", caps["backends"])
                self.assertIn("geo_nodes", caps["backends"])
                self.assertEqual(caps["backends"]["code_mode"]["limits"]["max_code_chars"], 200000)

                # 06.10: Semantic search (English + Russian)
                hits = s.search("create a twisted metal cable")
                self.assertTrue(hits)
                hit_names = [h["name"] for h in hits]
                self.assertTrue(any(n in hit_names for n in ("scene.geo_nodes", "scene.modifier", "scene.set_material")))

                ru_hits = s.search("фаска и материал")
                self.assertTrue(ru_hits)

                # 06.09: Validate call without executing
                # Empty project -> render_photo requires revision >= 1
                bad_empty = s.validate_call("scene.render_photo", {"size": "800x600", "spp": 16})
                self.assertFalse(bad_empty["valid"])
                self.assertEqual(bad_empty["errors"][0]["code"], "E_NO_PROJECT")
                self.assertEqual(s.revision, 0)

                s.apply(_base_doc())
                ok_call = s.validate_call("scene.render_photo", {"size": "800x600", "spp": 16})
                self.assertTrue(ok_call["valid"])

                bad_call = s.validate_call("scene.render_photo", {"size": "invalid", "spp": -5})
                self.assertFalse(bad_call["valid"])
                self.assertGreaterEqual(len(bad_call["errors"]), 2)
                self.assertEqual(s.revision, 1)  # no side effects

                # 06.11: Structured errors compatible with ValueError
                with self.assertRaises(Agent3DError) as ctx:
                    s.help("does.not.exist")
                self.assertIsInstance(ctx.exception, ValueError)
                self.assertEqual(ctx.exception.code, "E_UNKNOWN_OPERATION")
                err_dict = ctx.exception.to_dict()
                self.assertTrue(err_dict["hint"])
                self.assertEqual(classify_error(ValueError("Stale revision"))["code"], "E_STALE_REVISION")

                # 06.14: Generated MCP schemas
                mcp_schemas = generate_mcp_schemas()
                self.assertIn("assembly", mcp_schemas["tools"])
                self.assertIn("discover", mcp_schemas["tools"])
                self.assertIn("restore", mcp_schemas["tools"]["assembly"]["actions"])
                self.assertIn("mesh_op", mcp_schemas["tools"]["assembly"]["actions"])

    def test_long_code_and_paginated_stdout(self):
        # 06.20 & 06.21
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "long_code"
            padding = "# " + ("x" * 20000) + "\n"
            code = padding + """
for i in range(400):
    print(f"line_{i:04d}_" + "a" * 25)
result = {"lines": 400}
"""
            self.assertGreater(len(code), 16000)
            out = run_code_snippet(proj, code)
            self.assertTrue(out["stdout_truncated"])
            self.assertGreater(out["stdout_total_chars"], 8000)
            self.assertEqual(len(out["stdout"]), 8000)
            self.assertIn("stdout_id", out)

            with Scene(proj) as s:
                page2 = s.read_stdout(out["stdout_id"], offset=8000, limit=8000)
                self.assertGreater(len(page2["text"]), 0)
                self.assertIn("line_0399_", out["stdout"] + page2["text"])

                # Saved script execution
                s.save_script("big_gen", code)
                out2 = s.run_script("big_gen")
                self.assertEqual(out2["result"]["lines"], 400)


class TestV21TransactionsDraftsAndBranching(unittest.TestCase):
    def test_universal_transaction_nested_savepoints_undo_redo_revert_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            with Scene(Path(td) / "tx_proj") as s:
                # 28.01 + 28.02 + 28.03 + 28.05 + 28.12 + 28.13
                with s.transaction() as tx:
                    op1 = tx.apply(_base_doc())
                    op2 = tx.set_params(w=0.6)
                    op3 = tx.add_asset("crate_beveled", id="crate", at=[0.4, 0.0, 0.1])
                    op4 = tx.set_material("orb", preset="chrome")
                    tx.set_lighting("studio")
                    tx.annotate("base", role="plinth", tags=["support"])
                    tx.move("orb", delta=[0.0, 0.0, 0.05])
                    tx.camera(at=[1.5, -1.5, 1.0], look=[0.0, 0.0, 0.2])

                    # Savepoint & rollback_to (28.03)
                    sp = tx.savepoint("before_extra")
                    orig_color = tx.doc["objects"]["orb"].get("color")
                    tx.patch({"orb": {"color": "#ff0000"}})
                    self.assertIn("before_extra", tx.savepoints())
                    tx.rollback_to(sp)
                    self.assertEqual(tx.doc["objects"]["orb"].get("color"), orig_color)

                    # Nested transaction rollback on exception (28.02)
                    try:
                        with tx.transaction("nested_fail") as sub:
                            sub.patch({"base": {"color": "#00ff00"}})
                            raise RuntimeError("abort nested")
                    except RuntimeError:
                        pass
                    self.assertNotIn("color", tx.doc["objects"]["base"])

                    # Nested transaction success (28.02)
                    with tx.transaction("nested_ok") as sub:
                        sub.modifier("base", "bev", type="bevel", width=0.01, segments=2)
                    self.assertIn("base", tx.doc.get("modifiers", {}))

                    # Undo & Redo (28.05)
                    prev_ops = tx.status()["operations"]
                    tx.undo()
                    self.assertEqual(tx.status()["operations"], prev_ops - 1)
                    self.assertNotIn("base", tx.doc.get("modifiers", {}))
                    tx.redo()
                    self.assertIn("base", tx.doc.get("modifiers", {}))

                    # Selective partial revert of op3 (add_asset crate) (28.12)
                    tx.revert_operation(op3["op_id"])
                    self.assertNotIn("crate", tx.doc["objects"])
                    self.assertEqual(tx.doc["params"]["w"], 0.6)

                    # Validate & Atomic commit (28.13)
                    rep = tx.validate()
                    self.assertTrue(rep["ok"])
                    res = tx.commit(validate=True)
                    self.assertTrue(res["committed"])
                    self.assertEqual(res["revision"], 1)

                self.assertEqual(s.revision, 1)
                self.assertEqual(s.summary()["params"]["w"], 0.6)

                # Dry-run transaction must not create any revision (28.04)
                with s.transaction(dry_run=True) as dry:
                    dry.set_params(w=0.9)
                    dry_res = dry.commit()
                    self.assertTrue(dry_res["dry_run"])
                    self.assertFalse(dry_res["committed"])
                self.assertEqual(s.revision, 1)
                self.assertEqual(s.summary()["params"]["w"], 0.6)

    def test_draft_persistence_and_restart_recovery(self):
        # 28.06 & 28.07
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "draft_proj"
            with Scene(proj) as s1:
                s1.apply(_base_doc())
                with s1.transaction(name="wip_layout") as tx:
                    tx.set_params(w=0.75)
                    tx.patch({"orb": {"color": "#2288ff"}})
                    saved = tx.save_draft()
                    self.assertEqual(saved["draft"], "wip_layout")
                self.assertEqual(s1.revision, 1)  # uncommitted

            # Simulate full MCP/process restart with a brand new Scene & Engine
            with Scene(proj) as s2:
                drafts = s2.list_drafts()
                self.assertEqual([d["name"] for d in drafts], ["wip_layout"])
                resumed = s2.load_draft("wip_layout")
                self.assertEqual(resumed.doc["params"]["w"], 0.75)
                self.assertEqual(resumed.doc["objects"]["orb"]["color"], "#2288ff")
                resumed.undo()
                self.assertNotIn("color", resumed.doc["objects"]["orb"])
                resumed.redo()
                commit_res = resumed.commit()
                self.assertEqual(commit_res["revision"], 2)
                s2.delete_draft("wip_layout")
                self.assertEqual(s2.list_drafts(), [])

    def test_branching_diffing_and_three_way_merge_conflicts(self):
        # 28.08, 28.09, 28.10, 28.11
        with tempfile.TemporaryDirectory() as td:
            with Scene(Path(td) / "branch_proj") as s:
                s.apply(_base_doc())  # rev 1
                s.branch("feat_a")
                s.branch("feat_b")

                # Work on feat_a: add object 'pillar' and change param h
                s.checkout("feat_a")
                s.patch({"pillar": {"shape": ["cylinder", 0.04, 0.3], "at": [0.2, 0.0, 0.15]}})
                s.set_params(h=0.35)

                # Work on main: change param w (non-conflicting with feat_a)
                s.checkout("main")
                s.set_params(w=0.55)

                cmp = s.compare_branches("main", "feat_a")
                self.assertIn("pillar", cmp["diff"]["objects"]["added"])
                self.assertIn("w", cmp["diff"]["params"]["modified"])

                # Clean 3-way merge of feat_a into main
                merged = s.merge("feat_a")
                self.assertTrue(merged["merged"])
                summ = s.summary()
                self.assertIn("pillar", summ["objects"])
                self.assertEqual(summ["params"]["w"], 0.55)
                self.assertEqual(summ["params"]["h"], 0.35)

                # Now create a real object-level conflict on 'orb' between main and feat_b
                s.checkout("feat_b")
                s.patch({"orb": {"color": "#11aa22"}})
                s.checkout("main")
                s.patch({"orb": {"color": "#ff3344"}})

                with self.assertRaises(MergeConflictError) as ctx:
                    s.merge("feat_b", strategy="fail")
                self.assertEqual(ctx.exception.code, "E_MERGE_CONFLICT")
                self.assertEqual(ctx.exception.details["conflicts"][0]["key"], "objects.orb")

                # Resolve conflict explicitly with 'theirs'
                resolved = s.merge("feat_b", resolutions={"objects.orb": "theirs"})
                self.assertTrue(resolved["merged"])
                q = s.query({"id": "orb"})
                self.assertIn("orb", q["objects"])

    def test_session_undo_redo_draft_and_assembly_parity(self):
        # 06.17, 06.18, 28.05, 28.06
        with tempfile.TemporaryDirectory() as td:
            with Scene(Path(td) / "sess_proj") as s:
                s.apply(_base_doc())
                draft = s.session(name="edit1")
                draft.patch({"orb": {"color": "#336699"}})
                draft.set_lighting("studio")
                self.assertEqual(draft.status()["undo_available"], 2)
                draft.undo()
                self.assertEqual(draft.status()["redo_available"], 1)
                draft.redo()
                draft.save_draft("edit1")
                draft.discard()
                self.assertFalse(draft.status()["dirty"])
                draft.load_draft("edit1")
                self.assertTrue(draft.status()["dirty"])
                res = draft.commit()
                self.assertEqual(res["revision"], 2)


class TestV21JobsAndMCP(unittest.TestCase):
    def test_job_manager_lifecycle(self):
        # 06.22
        with tempfile.TemporaryDirectory() as td:
            with Scene(Path(td) / "job_proj") as s:
                s.apply(_base_doc())
                handle = s.jobs.submit("verify")
                res = handle.result(timeout=15.0)
                self.assertEqual(res["revision"], 1)
                self.assertEqual(handle.status()["status"], "completed")
                self.assertEqual(handle.progress()["progress"], 1.0)
                self.assertTrue(handle.logs())

                # Pause / resume / cancel
                gate = threading.Event()
                started = threading.Event()

                def _slow(rec):
                    started.set()
                    rec.progress = 0.5
                    gate.wait(timeout=5.0)
                    return {"ok": True}

                h1 = s.jobs.submit("custom_slow", fn=_slow)
                started.wait(timeout=5.0)
                h2 = s.jobs.submit("verify")
                h2.pause()
                self.assertEqual(h2.status()["status"], "paused")
                h2.resume()
                h2.cancel()
                self.assertEqual(h2.status()["status"], "cancelled")
                gate.set()
                self.assertEqual(h1.result(timeout=5.0), {"ok": True})

    def test_mcp_discover_restore_mesh_op_and_jobs(self):
        async def run():
            with tempfile.TemporaryDirectory() as td:
                proj = Path(td) / "mcp_v21"
                params = StdioServerParameters(
                    command=sys.executable,
                    args=["-m", "agent3d.server", str(proj)],
                    env={k: os.environ[k] for k in ("PATH", "PYTHONPATH") if k in os.environ},
                )
                async with stdio_client(params) as streams, ClientSession(*streams) as client:
                    await client.initialize()
                    tools = await client.list_tools()
                    tool_names = {t.name for t in tools.tools}
                    self.assertTrue({"assembly", "run_code", "agent_session", "discover", "job"} <= tool_names)

                    # discover tool (06.13, 06.14)
                    r_ver = await client.call_tool("discover", {"operation": "version"})
                    self.assertFalse(r_ver.is_error, r_ver.content)
                    self.assertEqual(json.loads(r_ver.content[0].text)["api_version"], API_VERSION)

                    r_desc = await client.call_tool("discover", {"operation": "describe", "name": "scene.restore"})
                    self.assertFalse(r_desc.is_error, r_desc.content)
                    self.assertEqual(json.loads(r_desc.content[0].text)["mcp_action"], "restore")

                    r_search = await client.call_tool("discover", {"operation": "search", "query": "bevel edges"})
                    self.assertFalse(r_search.is_error, r_search.content)
                    self.assertTrue(json.loads(r_search.content[0].text)["results"])

                    # assembly apply, set, mesh_op, restore (06.15, 06.19)
                    r1 = await client.call_tool("assembly", {"action": "apply", "data": _base_doc(), "expected": 0})
                    self.assertFalse(r1.is_error, r1.content)
                    r2 = await client.call_tool("assembly", {"action": "set", "data": {"w": 0.7}, "expected": 1})
                    self.assertFalse(r2.is_error, r2.content)
                    r3 = await client.call_tool(
                        "assembly",
                        {"action": "mesh_op", "data": {"op": "edit", "id": "base", "kind": "subdivide", "cuts": 1}, "expected": 2},
                    )
                    self.assertFalse(r3.is_error, r3.content)
                    r4 = await client.call_tool("assembly", {"action": "restore", "data": {"revision": 1}, "expected": 3})
                    self.assertFalse(r4.is_error, r4.content)
                    restored = json.loads(r4.content[0].text)
                    self.assertEqual(restored["revision"], 4)
                    self.assertEqual(restored["restored_from"], 1)

                    # Structured MCP error check (06.11)
                    r_err = await client.call_tool("assembly", {"action": "set", "data": {"w": 0.9}, "expected": 1})
                    self.assertTrue(r_err.is_error)
                    err_text = r_err.content[0].text
                    err_json = err_text[err_text.index("{") :]
                    err_payload = json.loads(err_json)
                    self.assertEqual(err_payload["code"], "E_STALE_REVISION")
                    self.assertTrue(err_payload["hint"])

                    # MCP job tool (06.22)
                    r_job = await client.call_tool("job", {"operation": "submit", "action": "verify"})
                    self.assertFalse(r_job.is_error, r_job.content)
                    jid = json.loads(r_job.content[0].text)["job_id"]
                    r_res = await client.call_tool("job", {"operation": "result", "job_id": jid, "timeout": 15.0})
                    self.assertFalse(r_res.is_error, r_res.content)
                    self.assertEqual(json.loads(r_res.content[0].text)["result"]["revision"], 4)

                    # MCP run_code overflow stdout + discover read_stdout (06.21)
                    r_code = await client.call_tool(
                        "run_code",
                        {"code": "for i in range(350): print(f'row_{i:03d}_' + 'z' * 25)\nresult = {'ok': True}"},
                    )
                    self.assertFalse(r_code.is_error, r_code.content)
                    code_out = json.loads(r_code.content[0].text)
                    self.assertTrue(code_out["stdout_truncated"])
                    sid = code_out["stdout_id"]
                    r_tail = await client.call_tool(
                        "discover",
                        {"operation": "read_stdout", "stdout_id": sid, "offset": 8000, "limit": 8000},
                    )
                    self.assertFalse(r_tail.is_error, r_tail.content)
                    self.assertIn("row_349_", json.loads(r_tail.content[0].text)["text"])

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
