"""Benchmark harness for Agent3D LLM/VLM planning providers.

Usage:
    .venv/bin/python tests/benchmark_llm.py --provider local
    .venv/bin/python tests/benchmark_llm.py --provider mock --out bench_mock.json
    OPENAI_MODEL=gpt-4.1 OPENAI_API_KEY=... .venv/bin/python tests/benchmark_llm.py --provider openai
    .venv/bin/python tests/benchmark_llm.py --provider all-configured
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from agent3d import EXAMPLES
from agent3d.assembly import Engine, execute_scene, solve
from agent3d.planner import propose, providers

ALL_PROVIDERS = ("local", "mock", "openai", "anthropic", "gemini", "ollama", "compatible", "codex")


def _load_example(name: str) -> dict[str, Any]:
    return json.loads((EXAMPLES / f"{name}.json").read_text())


TASKS: list[dict[str, Any]] = [
    {
        "id": "joint_color_param",
        "category": "param+color",
        "example": "joint",
        "selected": "shade",
        "prompt": "Сделай плафон бирюзовым, локоть 80",
        "mock_answer": {
            "plan": "Сделать плафон бирюзовым и выставить локоть 80 градусов",
            "params": {"elbow": 80},
            "patch": {"shade": {"color": "#18a69b"}},
        },
        "check": lambda doc: (
            doc["params"]["elbow"] == 80
            and doc["objects"]["shade"]["color"].lower() == "#18a69b"
        ),
    },
    {
        "id": "flange_resize",
        "category": "param",
        "example": "flange",
        "selected": "flange",
        "prompt": "радиус 190 мм",
        "mock_answer": {
            "plan": "Увеличить внешний радиус фланца до 0.19 м",
            "params": {"radius": 0.19},
            "patch": {},
        },
        "check": lambda doc: abs(doc["params"]["radius"] - 0.19) < 1e-6,
    },
    {
        "id": "joint_tilt_param",
        "category": "param",
        "example": "joint",
        "selected": "shade",
        "prompt": "наклон -84",
        "mock_answer": {
            "plan": "Установить наклон плафона на -84 градуса",
            "params": {"tilt": -84},
            "patch": {},
        },
        "check": lambda doc: doc["params"]["tilt"] == -84,
    },
    {
        "id": "showcase_gold_material",
        "category": "material",
        "example": "showcase",
        "selected": "orb",
        "prompt": "Назначь шару золотой материал (preset gold)",
        "mock_answer": {
            "plan": "Назначить пресет материала gold для orb",
            "params": {},
            "patch": {"orb": {"material": {"preset": "gold"}}},
        },
        "check": lambda doc: (doc["objects"]["orb"].get("material") or {}).get("preset") == "gold",
    },
    {
        "id": "showcase_glass_material",
        "category": "material",
        "example": "showcase",
        "selected": "orb",
        "prompt": "Сделай шар стеклянным с шероховатостью 0.05",
        "mock_answer": {
            "plan": "Назначить стекло для orb",
            "params": {},
            "patch": {"orb": {"material": {"preset": "glass", "roughness": 0.05}}},
        },
        "check": lambda doc: (doc["objects"]["orb"].get("material") or {}).get("preset") == "glass",
    },
    {
        "id": "enclosure_vent_slot",
        "category": "param",
        "example": "enclosure",
        "selected": "shell",
        "prompt": "Измени ширину вентиляционной прорези slot на 0.012",
        "mock_answer": {
            "plan": "Обновить параметр slot до 0.012 м",
            "params": {"slot": 0.012},
            "patch": {},
        },
        "check": lambda doc: abs(doc["params"]["slot"] - 0.012) < 1e-6,
    },
    {
        "id": "joint_color_hex",
        "category": "color",
        "example": "joint",
        "selected": "foot",
        "prompt": "покрась основание в #336699",
        "mock_answer": {
            "plan": "Перекрасить основание в #336699",
            "params": {},
            "patch": {"foot": {"color": "#336699"}},
        },
        "check": lambda doc: doc["objects"]["foot"]["color"].lower() == "#336699",
    },
    {
        "id": "physics_pedestal_metallic",
        "category": "material",
        "example": "physics",
        "selected": "pedestal",
        "prompt": "Сделай пьедестал из матовой стали brushed_steel",
        "mock_answer": {
            "plan": "Назначить brushed_steel для pedestal",
            "params": {},
            "patch": {"pedestal": {"material": {"preset": "brushed_steel"}}},
        },
        "check": lambda doc: (doc["objects"]["pedestal"].get("material") or {}).get("preset")
        == "brushed_steel",
    },
]


class _MockServer:
    """Loopback OpenAI-compatible HTTP server for end-to-end benchmark testing."""

    def __init__(self, answers_by_prompt: dict[str, dict[str, Any]]):
        self.answers_by_prompt = answers_by_prompt
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.url = ""

    def __enter__(self) -> "_MockServer":
        answers = self.answers_by_prompt

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                user_msg = body["messages"][-1]["content"]
                if isinstance(user_msg, list):
                    user_text = next(p["text"] for p in user_msg if p.get("type") == "text")
                else:
                    user_text = user_msg
                payload = json.loads(user_text[user_text.rindex('{"request":') :])
                req_text = payload["request"]
                plan = answers.get(req_text, {"plan": "no-op", "params": {}, "patch": {}})
                resp = {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(plan, ensure_ascii=False),
                            }
                        }
                    ]
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self._server.server_port
        self.url = f"http://127.0.0.1:{port}/v1/chat/completions"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        if self._server:
            self._server.shutdown()
            self._server.server_close()


def run_benchmark(
    provider: str,
    tasks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run all benchmark tasks against a single provider and return structured results."""
    tasks = tasks if tasks is not None else TASKS
    results: list[dict[str, Any]] = []
    engine = Engine()
    try:
        if provider == "mock":
            answers = {t["prompt"]: t["mock_answer"] for t in tasks}
            with _MockServer(answers) as srv:
                saved = {
                    k: os.environ.get(k)
                    for k in ("COMPATIBLE_MODEL", "COMPATIBLE_URL", "COMPATIBLE_API_KEY")
                }
                os.environ["COMPATIBLE_MODEL"] = "mock-agent3d-v1"
                os.environ["COMPATIBLE_URL"] = srv.url
                os.environ["COMPATIBLE_API_KEY"] = "mock-key"
                try:
                    results = _run_tasks("compatible", "mock", tasks, engine)
                finally:
                    for k, v in saved.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v
        else:
            results = _run_tasks(provider, provider, tasks, engine)
    finally:
        engine.close()

    latencies = [r["latency_ms"] for r in results]
    first_try = sum(1 for r in results if r["first_try_pass"])
    json_ok = sum(1 for r in results if r["json_valid"])
    schema_ok = sum(1 for r in results if r["schema_valid"])
    geo_ok = sum(1 for r in results if r["geometry_verified"])
    total = len(results)
    return {
        "provider": provider,
        "total": total,
        "json_valid": json_ok,
        "schema_valid": schema_ok,
        "geometry_verified": geo_ok,
        "first_try_pass": first_try,
        "pass_rate": round(first_try / total, 4) if total else 0.0,
        "median_latency_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        "tasks": results,
    }


def _run_tasks(
    kind: str,
    label: str,
    tasks: list[dict[str, Any]],
    engine: Engine,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task in tasks:
        spec = _load_example(task["example"])
        t0 = time.perf_counter()
        row = {
            "task_id": task["id"],
            "category": task["category"],
            "provider": label,
            "json_valid": False,
            "schema_valid": False,
            "geometry_verified": False,
            "first_try_pass": False,
            "latency_ms": 0.0,
            "error": "",
        }
        try:
            doc, _summary, _diff = propose(
                kind,
                task["prompt"],
                spec,
                task["selected"],
            )
            row["json_valid"] = True
            solve(doc)
            row["schema_valid"] = True
            with tempfile.TemporaryDirectory() as td:
                execute_scene(Path(td), "apply", doc, 0, engine)
            row["geometry_verified"] = True
            check_ok = bool(task["check"](doc))
            row["first_try_pass"] = check_ok
            if not check_ok:
                row["error"] = "Semantic task check returned False"
        except Exception as exc:  # noqa: BLE001
            row["error"] = str(exc)[:240]
        finally:
            row["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        rows.append(row)
    return rows


def format_report(report: dict[str, Any]) -> str:
    lines = [
        f"Provider: {report['provider']} | "
        f"Pass: {report['first_try_pass']}/{report['total']} ({report['pass_rate']*100:.1f}%) | "
        f"JSON: {report['json_valid']}/{report['total']} | "
        f"Schema: {report['schema_valid']}/{report['total']} | "
        f"Geometry: {report['geometry_verified']}/{report['total']} | "
        f"Median: {report['median_latency_ms']:.1f} ms",
        "",
        "| Task | Category | JSON | Schema | Geometry | Pass | Latency (ms) | Error |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in report["tasks"]:
        lines.append(
            f"| {r['task_id']} | {r['category']} | "
            f"{'OK' if r['json_valid'] else 'NO'} | "
            f"{'OK' if r['schema_valid'] else 'NO'} | "
            f"{'OK' if r['geometry_verified'] else 'NO'} | "
            f"{'PASS' if r['first_try_pass'] else 'FAIL'} | "
            f"{r['latency_ms']:.1f} | {r['error'].replace('|', '/')} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Agent3D LLM/VLM providers.")
    parser.add_argument(
        "--provider",
        choices=(*ALL_PROVIDERS, "all-configured"),
        default="mock",
    )
    parser.add_argument("--out", type=Path, help="Optional path to write JSON report.")
    args = parser.parse_args(argv)

    if args.provider == "all-configured":
        selected = list(providers().keys())
    else:
        selected = [args.provider]

    reports = []
    for p in selected:
        if p not in ("local", "mock") and p not in providers():
            print(
                f"Provider '{p}' is not configured in environment. "
                f"Configured: {', '.join(providers().keys())}",
                file=sys.stderr,
            )
            return 2
        rep = run_benchmark(p)
        reports.append(rep)
        print(format_report(rep))
        print()

    if args.out:
        args.out.write_text(json.dumps(reports if len(reports) > 1 else reports[0], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
