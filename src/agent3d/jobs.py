"""Asynchronous background job manager for Agent3D SDK & MCP.

Covers 06.22 and full Section 29 (29.01 - 29.15):
- job.submit, job.status, job.progress, job.cancel, job.pause, job.resume, job.result, job.logs
- Priority queue with worker thread
- 29.11 ResourceLimits (CPU threads, GPU VRAM, RAM ceilings)
- 29.12 Disk-persisted job state & automatic restart recovery
- 29.13 Intermediate preview snapshots
- 29.14 Completion notifications & persistent notifications.jsonl log
- 29.15 Remote compute node registry (including Google Colab L4 descriptor)
"""

from __future__ import annotations

import heapq
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from agent3d.assembly import execute_scene
from agent3d.errors import Agent3DError

if TYPE_CHECKING:
    from agent3d.assembly import Engine


def _jobs_dir(root: Path) -> Path:
    d = root / ".agent3d" / "jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _atomic_write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def _system_ram_mb() -> float | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return float((pages * page_size) / (1024.0 * 1024.0))
    except Exception:
        return None


@dataclass
class ResourceLimits:
    """29.11: CPU, GPU VRAM, and RAM ceilings for async jobs."""

    max_cpu_threads: int | None = None
    max_gpu_memory_mb: int | None = None
    max_ram_mb: int | None = None

    def __post_init__(self) -> None:
        if self.max_cpu_threads is not None and int(self.max_cpu_threads) < 1:
            raise Agent3DError("E_INVALID_ARGUMENT", "max_cpu_threads must be >= 1")
        if self.max_gpu_memory_mb is not None and int(self.max_gpu_memory_mb) < 64:
            raise Agent3DError("E_INVALID_ARGUMENT", "max_gpu_memory_mb must be >= 64")
        if self.max_ram_mb is not None and int(self.max_ram_mb) < 64:
            raise Agent3DError("E_INVALID_ARGUMENT", "max_ram_mb must be >= 64")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_cpu_threads": self.max_cpu_threads,
            "max_gpu_memory_mb": self.max_gpu_memory_mb,
            "max_ram_mb": self.max_ram_mb,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ResourceLimits | None":
        if not data:
            return None
        return cls(
            max_cpu_threads=data.get("max_cpu_threads"),
            max_gpu_memory_mb=data.get("max_gpu_memory_mb"),
            max_ram_mb=data.get("max_ram_mb"),
        )


@dataclass
class RemoteNode:
    """29.15: Remote compute worker descriptor (e.g. Google Colab L4, HTTP render farm)."""

    name: str
    transport: str = "colab-mcp"  # colab-mcp | http | local
    endpoint: str | None = None
    gpu: str | None = None
    vram_gb: float | None = None
    status: str = "offline"  # online | offline
    executor: Callable[["_JobRecord", dict[str, Any]], Any] | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "transport": self.transport,
            "endpoint": self.endpoint,
            "gpu": self.gpu,
            "vram_gb": self.vram_gb,
            "status": self.status,
            "has_executor": self.executor is not None,
        }


class RemoteNodeRegistry:
    """Registry of remote compute nodes including the default Colab L4 descriptor."""

    def __init__(self) -> None:
        self._nodes: dict[str, RemoteNode] = {
            "colab-l4": RemoteNode(
                name="colab-l4",
                transport="colab-mcp",
                endpoint=None,
                gpu="NVIDIA L4",
                vram_gb=24.0,
                status="offline",
            )
        }

    def register(self, node: RemoteNode) -> RemoteNode:
        self._nodes[node.name] = node
        return node

    def get(self, name: str) -> RemoteNode:
        if name not in self._nodes:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Remote node not registered: {name!r}")
        return self._nodes[name]

    def list(self) -> list[dict[str, Any]]:
        return [n.to_dict() for n in self._nodes.values()]


@dataclass
class _JobRecord:
    job_id: str
    action: str
    data: dict[str, Any]
    priority: int
    status: str = "queued"  # queued | running | paused | completed | failed | cancelled | interrupted
    progress: float = 0.0
    message: str = "Queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    result: Any = None
    error: str | None = None
    logs: list[str] = field(default_factory=list)
    limits: ResourceLimits | None = None
    node: str | None = None
    preview_path: str | None = None
    checkpoint: dict[str, Any] | None = None
    resumed_from_restart: bool = False
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    pause_event: threading.Event = field(default_factory=threading.Event, repr=False)
    done_event: threading.Event = field(default_factory=threading.Event, repr=False)
    fn: Callable[["_JobRecord"], Any] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.pause_event.set()  # set = not paused

    def log(self, text: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.logs.append(f"[{ts}] {text}")

    def to_dict(self, *, include_result: bool = False, include_logs: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "job_id": self.job_id,
            "action": self.action,
            "priority": self.priority,
            "status": self.status,
            "progress": round(float(self.progress), 4),
            "message": self.message,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "limits": self.limits.to_dict() if self.limits else None,
            "node": self.node,
            "preview_path": self.preview_path,
            "checkpoint": self.checkpoint,
            "resumed_from_restart": self.resumed_from_restart,
        }
        if include_result:
            out["result"] = self.result
        if include_logs:
            out["logs"] = list(self.logs)
        return out


class JobHandle:
    """Typed handle returned by ``scene.jobs.submit(...)``."""

    def __init__(self, manager: "JobManager", job_id: str) -> None:
        self.manager = manager
        self.job_id = job_id

    def status(self) -> dict[str, Any]:
        return self.manager.status(self.job_id)

    def progress(self) -> dict[str, Any]:
        return self.manager.progress(self.job_id)

    def cancel(self) -> dict[str, Any]:
        return self.manager.cancel(self.job_id)

    def pause(self) -> dict[str, Any]:
        return self.manager.pause(self.job_id)

    def resume(self) -> dict[str, Any]:
        return self.manager.resume(self.job_id)

    def result(self, timeout: float | None = 30.0) -> Any:
        return self.manager.result(self.job_id, timeout=timeout)

    def logs(self) -> list[str]:
        return self.manager.logs(self.job_id)

    def preview(self) -> dict[str, Any]:
        return self.manager.preview(self.job_id)

    def on_complete(self, callback: Callable[[dict[str, Any]], Any]) -> None:
        self.manager.on_complete(callback, job_id=self.job_id)

    def wait_and_notify(self, callback: Callable[[dict[str, Any]], Any] | None = None, timeout: float | None = 30.0) -> Any:
        if callback is not None:
            self.on_complete(callback)
        return self.result(timeout=timeout)


class JobManager:
    """Project-scoped priority job queue with pause/resume/cancel, resource limits, restart recovery, previews, notifications, and remote nodes."""

    def __init__(self, root: Path, engine: "Engine | None" = None, actor: str = "SDK", *, auto_resume: bool = True) -> None:
        self.root = Path(root).resolve()
        self.engine = engine
        self.actor = actor
        self.auto_resume = bool(auto_resume)
        self.remote_nodes = RemoteNodeRegistry()
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._jobs: dict[str, _JobRecord] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._seq = 0
        self._closed = False
        self._worker: threading.Thread | None = None
        self._global_callbacks: list[Callable[[dict[str, Any]], Any]] = []
        self._job_callbacks: dict[str, list[Callable[[dict[str, Any]], Any]]] = {}
        self._load_persisted()

    def _load_persisted(self) -> None:
        jdir = self.root / ".agent3d" / "jobs"
        if not jdir.is_dir():
            return
        resumed: list[str] = []
        for p in sorted(jdir.glob("*.json")):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                rec = _JobRecord(
                    job_id=raw["job_id"],
                    action=raw.get("action", "unknown"),
                    data=raw.get("data") or {},
                    priority=int(raw.get("priority", 0)),
                    status=raw.get("status", "failed"),
                    progress=float(raw.get("progress", 0.0)),
                    message=raw.get("message", ""),
                    created_at=float(raw.get("created_at", 0.0)),
                    started_at=raw.get("started_at"),
                    finished_at=raw.get("finished_at"),
                    result=raw.get("result"),
                    error=raw.get("error"),
                    logs=list(raw.get("logs") or []),
                    limits=ResourceLimits.from_dict(raw.get("limits")),
                    node=raw.get("node"),
                    preview_path=raw.get("preview_path"),
                    checkpoint=raw.get("checkpoint"),
                    resumed_from_restart=bool(raw.get("resumed_from_restart", False)),
                )
                if rec.status in ("queued", "running", "paused"):
                    if self.auto_resume and rec.action and rec.action != "custom_fn":
                        rec.status = "queued"
                        rec.resumed_from_restart = True
                        rec.message = "Resumed after restart"
                        rec.log("Resumed automatically after restart")
                        self._seq += 1
                        heapq.heappush(self._heap, (-rec.priority, self._seq, rec.job_id))
                        resumed.append(rec.job_id)
                    else:
                        rec.status = "interrupted"
                        rec.message = "Interrupted by previous process shutdown"
                        rec.done_event.set()
                else:
                    rec.done_event.set()
                self._jobs[rec.job_id] = rec
            except Exception:
                continue
        if resumed:
            self._ensure_worker()

    def _persist(self, rec: _JobRecord) -> None:
        payload = rec.to_dict(include_result=True, include_logs=True)
        payload["data"] = rec.data
        _atomic_write(_jobs_dir(self.root) / f"{rec.job_id}.json", payload)

    def _ensure_worker(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._loop, name="agent3d-jobs", daemon=True)
            self._worker.start()

    def _get(self, job_id: str) -> _JobRecord:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                raise Agent3DError("E_JOB_NOT_FOUND", f"Job not found: {job_id!r}")
            return rec

    def _notify_complete(self, rec: _JobRecord) -> None:
        event = {
            "job_id": rec.job_id,
            "action": rec.action,
            "status": rec.status,
            "finished_at": rec.finished_at,
            "error": rec.error,
            "node": rec.node,
            "preview_path": rec.preview_path,
        }
        npath = _jobs_dir(self.root) / "notifications.jsonl"
        with npath.open("a", encoding="utf-8") as nf:
            nf.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        cbs = list(self._global_callbacks) + list(self._job_callbacks.pop(rec.job_id, ()))
        for cb in cbs:
            try:
                cb(event)
            except Exception:
                pass

    def _run_job_body(self, rec: _JobRecord) -> Any:
        # 29.11: Apply resource limit hints & validate host RAM ceiling if specified
        env_hints: dict[str, str] = {}
        if rec.limits is not None:
            if rec.limits.max_cpu_threads is not None:
                env_hints["OMP_NUM_THREADS"] = str(rec.limits.max_cpu_threads)
                os.environ["OMP_NUM_THREADS"] = str(rec.limits.max_cpu_threads)
            if rec.limits.max_gpu_memory_mb is not None:
                env_hints["AGENT3D_MAX_GPU_MEM_MB"] = str(rec.limits.max_gpu_memory_mb)
            if rec.limits.max_ram_mb is not None:
                sys_ram = _system_ram_mb()
                if sys_ram is not None and rec.limits.max_ram_mb > sys_ram * 1.05:
                    rec.log(f"Warning: requested max_ram_mb={rec.limits.max_ram_mb} exceeds detected host RAM {sys_ram:.0f} MB")

        # 29.15: Remote node routing
        if rec.node is not None:
            rnode = self.remote_nodes.get(rec.node)
            if rnode.executor is not None:
                return rnode.executor(rec, env_hints)
            if rnode.status != "online":
                raise Agent3DError(
                    "E_BACKEND_UNAVAILABLE",
                    f"Remote compute node {rec.node!r} ({rnode.transport}, gpu={rnode.gpu}) is offline.",
                )
            raise Agent3DError(
                "E_BACKEND_UNAVAILABLE",
                f"Remote node {rec.node!r} has no active transport executor configured.",
            )

        if rec.fn is not None:
            return rec.fn(rec)
        return execute_scene(
            self.root,
            rec.action,
            rec.data or None,
            rec.data.get("expected") if isinstance(rec.data, dict) else None,
            engine=self.engine,
            actor=self.actor,
        )

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._heap and not self._closed:
                    self._cond.wait(timeout=0.5)
                if self._closed and not self._heap:
                    return
                if not self._heap:
                    continue
                _neg_prio, _seq, job_id = heapq.heappop(self._heap)
                rec = self._jobs.get(job_id)
                if rec is None or rec.cancel_event.is_set() or rec.status == "cancelled":
                    if rec is not None:
                        rec.done_event.set()
                    continue
                rec.status = "running"
                rec.started_at = time.time()
                rec.progress = 0.05
                rec.message = f"Running {rec.action}"
                rec.log(f"Started {rec.action}")
                self._persist(rec)

            # Respect pause before execution
            rec.pause_event.wait()
            if rec.cancel_event.is_set():
                with self._lock:
                    rec.status = "cancelled"
                    rec.finished_at = time.time()
                    rec.message = "Cancelled"
                    rec.log("Cancelled before execution")
                    self._persist(rec)
                self._notify_complete(rec)
                rec.done_event.set()
                continue

            try:
                res = self._run_job_body(rec)
                with self._lock:
                    if rec.cancel_event.is_set():
                        rec.status = "cancelled"
                        rec.message = "Cancelled"
                        rec.log("Cancelled during execution")
                    else:
                        rec.status = "completed"
                        rec.progress = 1.0
                        rec.result = res
                        rec.message = "Completed"
                        rec.log("Completed successfully")
                        if isinstance(res, dict) and isinstance(res.get("file"), str) and Path(res["file"]).is_file():
                            rec.preview_path = res["file"]
                    rec.finished_at = time.time()
                    self._persist(rec)
                self._notify_complete(rec)
                rec.done_event.set()
            except Exception as exc:
                with self._lock:
                    rec.status = "failed"
                    rec.error = str(exc)
                    rec.message = f"Failed: {exc}"
                    rec.log(f"Error: {exc}")
                    rec.finished_at = time.time()
                    self._persist(rec)
                self._notify_complete(rec)
                rec.done_event.set()

    def submit(
        self,
        action: str,
        data: dict[str, Any] | None = None,
        *,
        priority: int = 0,
        fn: Callable[[_JobRecord], Any] | None = None,
        limits: ResourceLimits | dict[str, Any] | None = None,
        node: str | None = None,
        on_complete: Callable[[dict[str, Any]], Any] | None = None,
    ) -> JobHandle:
        if not isinstance(action, str) or not action.strip():
            raise Agent3DError("E_INVALID_ARGUMENT", "Job action must be a non-empty string")
        lim = ResourceLimits.from_dict(limits) if isinstance(limits, dict) else limits
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        rec = _JobRecord(
            job_id=job_id,
            action=action,
            data=dict(data or {}),
            priority=int(priority),
            fn=fn,
            limits=lim,
            node=node,
        )
        rec.log(f"Submitted action={action} priority={rec.priority}" + (f" node={node}" if node else ""))
        with self._cond:
            if on_complete is not None:
                self._job_callbacks.setdefault(job_id, []).append(on_complete)
            self._jobs[job_id] = rec
            self._seq += 1
            heapq.heappush(self._heap, (-rec.priority, self._seq, job_id))
            self._persist(rec)
            self._ensure_worker()
            self._cond.notify()
        return JobHandle(self, job_id)

    def update_preview(self, job_id: str, image_or_path: Any) -> dict[str, Any]:
        """29.13: Save or attach an intermediate preview PNG for a running job."""
        rec = self._get(job_id)
        pdir = _jobs_dir(self.root) / "previews"
        pdir.mkdir(parents=True, exist_ok=True)
        if isinstance(image_or_path, (str, Path)):
            dest = Path(image_or_path).resolve()
        else:
            import numpy as np
            from PIL import Image

            arr = np.asarray(image_or_path)
            if arr.dtype != np.uint8:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            dest = pdir / f"{job_id}.png"
            Image.fromarray(arr).save(dest)
        with self._lock:
            rec.preview_path = str(dest)
            self._persist(rec)
        return self.preview(job_id)

    def preview(self, job_id: str) -> dict[str, Any]:
        rec = self._get(job_id)
        p = rec.preview_path
        return {"job_id": rec.job_id, "preview_path": p, "exists": bool(p and Path(p).is_file())}

    def on_complete(self, callback: Callable[[dict[str, Any]], Any], *, job_id: str | None = None) -> None:
        """29.14: Register a completion notification callback (global or per-job)."""
        with self._lock:
            if job_id is None:
                self._global_callbacks.append(callback)
            else:
                rec = self._get(job_id)
                if rec.done_event.is_set():
                    callback({"job_id": rec.job_id, "action": rec.action, "status": rec.status, "finished_at": rec.finished_at, "error": rec.error})
                else:
                    self._job_callbacks.setdefault(job_id, []).append(callback)

    def notifications(self) -> list[dict[str, Any]]:
        npath = _jobs_dir(self.root) / "notifications.jsonl"
        if not npath.is_file():
            return []
        return [json.loads(ln) for ln in npath.read_text(encoding="utf-8").splitlines() if ln.strip()]

    def register_remote_node(self, node: RemoteNode) -> dict[str, Any]:
        return self.remote_nodes.register(node).to_dict()

    def list_remote_nodes(self) -> list[dict[str, Any]]:
        return self.remote_nodes.list()

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [r.to_dict() for r in sorted(self._jobs.values(), key=lambda x: x.created_at)]

    def status(self, job_id: str) -> dict[str, Any]:
        return self._get(job_id).to_dict()

    def progress(self, job_id: str) -> dict[str, Any]:
        rec = self._get(job_id)
        return {
            "job_id": rec.job_id,
            "status": rec.status,
            "progress": round(float(rec.progress), 4),
            "message": rec.message,
        }

    def cancel(self, job_id: str) -> dict[str, Any]:
        rec = self._get(job_id)
        with self._lock:
            if rec.status in ("completed", "failed", "cancelled"):
                return rec.to_dict()
            rec.cancel_event.set()
            rec.pause_event.set()
            if rec.status in ("queued", "paused"):
                rec.status = "cancelled"
                rec.finished_at = time.time()
                rec.message = "Cancelled"
                rec.log("Cancelled")
                rec.done_event.set()
            self._persist(rec)
            return rec.to_dict()

    def pause(self, job_id: str) -> dict[str, Any]:
        rec = self._get(job_id)
        with self._lock:
            if rec.status not in ("queued", "running"):
                raise Agent3DError("E_JOB_STATE", f"Cannot pause job in state {rec.status!r}")
            rec.pause_event.clear()
            rec.status = "paused"
            rec.message = "Paused"
            rec.log("Paused")
            self._persist(rec)
            return rec.to_dict()

    def resume(self, job_id: str) -> dict[str, Any]:
        rec = self._get(job_id)
        with self._lock:
            if rec.status != "paused":
                raise Agent3DError("E_JOB_STATE", f"Cannot resume job in state {rec.status!r}")
            rec.status = "running" if rec.started_at is not None else "queued"
            rec.message = "Resumed"
            rec.log("Resumed")
            rec.pause_event.set()
            self._persist(rec)
            return rec.to_dict()

    def result(self, job_id: str, timeout: float | None = 30.0) -> Any:
        rec = self._get(job_id)
        finished = rec.done_event.wait(timeout=timeout)
        if not finished:
            raise Agent3DError("E_JOB_STATE", f"Job {job_id} did not finish within {timeout}s")
        if rec.status == "failed":
            raise Agent3DError("E_INTERNAL", rec.error or "Job failed", details={"job_id": job_id})
        if rec.status == "cancelled":
            raise Agent3DError("E_JOB_STATE", f"Job {job_id} was cancelled", details={"job_id": job_id})
        return rec.result

    def logs(self, job_id: str) -> list[str]:
        return list(self._get(job_id).logs)

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.0)
