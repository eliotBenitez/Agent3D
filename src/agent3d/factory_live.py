"""Bounded live MuJoCo session manager for the robot factory demo."""

import json
import threading
import uuid
from dataclasses import dataclass, field

from agent3d.desk import require

MAX_SESSIONS = 8
factory_sessions = {}
factory_lock = threading.Lock()


@dataclass
class _Session:
    root: object
    expected: int
    run: object
    lock: threading.Lock = field(default_factory=threading.Lock)


def _load_history(root):
    return json.loads((root / "assembly.json").read_text())


def _put_session(token, session):
    """Caller must hold factory_lock."""
    while len(factory_sessions) >= MAX_SESSIONS:
        old_key = next(iter(factory_sessions))
        factory_sessions.pop(old_key)
    factory_sessions[token] = session


def factory_live(root, expected, data, history_fn=None):
    """Advance a private, bounded simulation. No writes to the project."""
    try:
        from agent3d.factory_drives import STOPS
        from agent3d.factory_physics import FactorySimulation, body_name
    except ImportError as exc:
        raise ValueError("Для живой физики установите uv pip install -e '.[contacts]'") from exc

    require(isinstance(data, dict), "Invalid simulation command")
    op = data.get("op")
    token = data.get("token")
    read_history = history_fn or _load_history

    if op == "start":
        entries = read_history(root)
        require(1 <= expected <= len(entries), "Unknown revision")
        doc = entries[expected - 1]["spec"]
        require(
            "line_pallet" in doc.get("objects", {})
            and "contacts" in (entries[expected - 1].get("animation") or {}).get("clips", []),
            "Выберите версию фабрики с клипом contacts",
        )
        run = FactorySimulation(doc)
        token = uuid.uuid4().hex
        session = _Session(root=root, expected=expected, run=run)
        with factory_lock:
            _put_session(token, session)
        return {
            "token": token,
            "step": run.step,
            "poses": {k: [p.tolist(), q.tolist()] for k, (p, q) in run.poses().items()},
            "forces": {},
            "drives": run.drive_state(),
            "obstacle": STOPS.get(run.obstacle),
            "stall": run.stall,
            "events": dict(run.events),
            "fell": any("floor" in pair for pair in run.hits),
            "penetration": float(run.max_pen) * 1000,
            "hz": run.hz,
            "total": run.total,
            "mechanisms": run.drive_parts,
            "parts": {
                name: body_name(name)
                for name, obj in doc["objects"].items()
                if obj.get("group") == "bot"
            },
        }

    require(isinstance(token, str), "Missing simulation token")
    with factory_lock:
        session = factory_sessions.get(token)
        require(session and (session.root, session.expected) == (root, expected), "Сеанс физики завершён")
        if op == "stop":
            del factory_sessions[token]
            return {}
        require(op in ("advance", "reset"), "Invalid simulation command")

    with session.lock:
        run = session.run
        loads = {}
        if op == "reset":
            run.reset(data.get("obstacle"))
        elif op == "advance":
            count = data.get("steps")
            require(type(count) is int and 1 <= count <= 96, "Invalid step count")
            run.configure(data.get("grip"), data.get("traction"), data.get("gravity"), data.get("drag", 0))
            loads = run.advance(count, data.get("impulse", 0))
        result = {
            "step": run.step,
            "poses": {k: [p.tolist(), q.tolist()] for k, (p, q) in run.poses().items()},
            "forces": loads,
            "drives": run.drive_state(),
            "obstacle": STOPS.get(run.obstacle),
            "stall": run.stall,
            "events": dict(run.events),
            "fell": any("floor" in pair for pair in run.hits),
            "penetration": float(run.max_pen) * 1000,
        }
        if run.stall or run.step == run.total:
            result["passed"] = run.report()["passed"]
        return result
