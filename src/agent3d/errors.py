"""Structured error hierarchy and machine-readable diagnostics for Agent3D SDK & MCP.

All domain errors inherit from ``ValueError`` (or ``RuntimeError`` where appropriate)
so existing callers catching ``ValueError`` remain 100% compatible while AI agents
and MCP clients receive stable error codes, actionable recovery hints, and details.
"""

from __future__ import annotations

import json
from typing import Any


ERROR_CATALOG: dict[str, dict[str, str]] = {
    "E_INVALID_ARGUMENT": {
        "category": "validation",
        "summary": "One or more arguments failed type, range, or schema validation.",
        "hint": "Call scene.schema(op) or discover(operation='schema', name=op) to inspect valid parameters.",
    },
    "E_UNKNOWN_OPERATION": {
        "category": "discovery",
        "summary": "Requested operation or method name is not registered.",
        "hint": "Use scene.search(query) or discover(operation='list') to find valid operation names.",
    },
    "E_STALE_REVISION": {
        "category": "concurrency",
        "summary": "The expected revision does not match the current project head revision.",
        "hint": "Reload scene.revision (or session.reload()) and retry with the latest expected revision.",
    },
    "E_STALE_GENERATION": {
        "category": "concurrency",
        "summary": "Draft generation mismatch due to concurrent draft modification.",
        "hint": "Check session.status()['generation'] and retry with the current generation.",
    },
    "E_NO_PROJECT": {
        "category": "state",
        "summary": "Project has no revisions yet.",
        "hint": "Initialize the project first with scene.apply(doc, expected=0).",
    },
    "E_OBJECT_NOT_FOUND": {
        "category": "lookup",
        "summary": "Referenced object, import, or material was not found in the scene.",
        "hint": "Call scene.query() or scene.summary() to inspect existing object and import IDs.",
    },
    "E_DAMAGED_REVISION": {
        "category": "integrity",
        "summary": "Stored revision file failed SHA-256 integrity verification.",
        "hint": "Inspect assembly.json or restore a known-good earlier revision via scene.restore(rev).",
    },
    "E_MODE_UNSUPPORTED": {
        "category": "compatibility",
        "summary": "Operation is not supported in the current scene mode.",
        "hint": "Switch to mode='solid' for procedural modeling, imports, materials, and path-traced rendering.",
    },
    "E_TRANSACTION_STATE": {
        "category": "transaction",
        "summary": "Invalid transaction lifecycle operation (already committed, rolled back, or dry-run).",
        "hint": "Open a new transaction via scene.transaction() or check tx.status().",
    },
    "E_SAVEPOINT_NOT_FOUND": {
        "category": "transaction",
        "summary": "Specified savepoint name or index does not exist in the current transaction.",
        "hint": "Inspect active savepoints via tx.savepoints().",
    },
    "E_NOTHING_TO_UNDO": {
        "category": "transaction",
        "summary": "No operations available to undo or redo in the current draft/transaction.",
        "hint": "Check tx.status() or session.status() before invoking undo/redo.",
    },
    "E_BRANCH_NOT_FOUND": {
        "category": "versioning",
        "summary": "Requested revision branch does not exist.",
        "hint": "Call scene.branches() to list existing branches or create one with scene.branch(name).",
    },
    "E_BRANCH_EXISTS": {
        "category": "versioning",
        "summary": "A revision branch with this name already exists.",
        "hint": "Choose another branch name or pass overwrite=True if intentional.",
    },
    "E_MERGE_CONFLICT": {
        "category": "versioning",
        "summary": "Object-level or parameter-level conflict detected while merging branches.",
        "hint": "Inspect conflicts in error.details['conflicts'] and re-run merge with strategy='ours', 'theirs', or explicit resolutions.",
    },
    "E_DRAFT_NOT_FOUND": {
        "category": "draft",
        "summary": "Saved draft was not found on disk.",
        "hint": "Call scene.list_drafts() to inspect persisted drafts.",
    },
    "E_VALIDATION_FAILED": {
        "category": "validation",
        "summary": "Scene validation failed before atomic commit.",
        "hint": "Inspect error.details['report'] and resolve blocking issues before committing.",
    },
    "E_BACKEND_UNAVAILABLE": {
        "category": "runtime",
        "summary": "Requested compute or rendering backend is unavailable in this environment.",
        "hint": "Call scene.capabilities() to inspect available CPU/GPU backends and optional dependencies.",
    },
    "E_JOB_NOT_FOUND": {
        "category": "jobs",
        "summary": "Async job identifier was not found.",
        "hint": "Call scene.jobs.list() or job(operation='list') to inspect active and completed jobs.",
    },
    "E_JOB_STATE": {
        "category": "jobs",
        "summary": "Requested job transition is not valid for its current state.",
        "hint": "Check job status before pausing, resuming, cancelling, or reading results.",
    },
    "E_CODE_SANDBOX": {
        "category": "codemode",
        "summary": "Code Mode script failed safety, syntax, or size validation.",
        "hint": "Avoid imports and file I/O in run_code; use scene.* methods and split huge payloads if needed.",
    },
    "E_CYCLE_DETECTED": {
        "category": "graph",
        "summary": "Cyclic dependency detected in bone hierarchy or dependency graph.",
        "hint": "Break the parent/constraint/dependency cycle so evaluation order is a DAG.",
    },
    "E_LIMIT_EXCEEDED": {
        "category": "validation",
        "summary": "Operation exceeded an engine safety limit.",
        "hint": "Reduce count or frame range within documented API limits.",
    },
    "E_INTERNAL": {
        "category": "internal",
        "summary": "Unexpected engine error.",
        "hint": "Inspect error message and logs; report if reproducible.",
    },
}


class Agent3DError(ValueError):
    """Structured Agent3D error compatible with standard ``ValueError`` handlers."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        hint: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        meta = ERROR_CATALOG.get(code, ERROR_CATALOG["E_INTERNAL"])
        self.code = code if code in ERROR_CATALOG else "E_INTERNAL"
        self.message = str(message)
        self.hint = hint or meta["hint"]
        self.category = meta["category"]
        self.details = dict(details) if details else {}
        super().__init__(self.message)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error": True,
            "code": self.code,
            "category": self.category,
            "message": self.message,
            "hint": self.hint,
        }
        if self.details:
            payload["details"] = self.details
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


class ValidationError(Agent3DError):
    def __init__(self, message: str, *, hint: str | None = None, details: dict[str, Any] | None = None):
        super().__init__("E_INVALID_ARGUMENT", message, hint=hint, details=details)


class StaleRevisionError(Agent3DError):
    def __init__(self, message: str = "Stale revision", *, details: dict[str, Any] | None = None):
        super().__init__("E_STALE_REVISION", message, details=details)


class MergeConflictError(Agent3DError):
    def __init__(self, message: str, *, conflicts: list[dict[str, Any]]):
        super().__init__("E_MERGE_CONFLICT", message, details={"conflicts": conflicts})


class TransactionError(Agent3DError):
    def __init__(self, message: str, *, code: str = "E_TRANSACTION_STATE", details: dict[str, Any] | None = None):
        super().__init__(code, message, details=details)


def classify_error(exc: BaseException) -> dict[str, Any]:
    """Convert any exception into a structured Agent3D error dictionary."""
    if isinstance(exc, Agent3DError):
        return exc.to_dict()
    msg = str(exc) or exc.__class__.__name__
    lower = msg.lower()
    if "stale revision" in lower or "provide current revision" in lower or "provide expected revision" in lower:
        code = "E_STALE_REVISION"
    elif "stale draft generation" in lower:
        code = "E_STALE_GENERATION"
    elif "no project" in lower:
        code = "E_NO_PROJECT"
    elif "damaged revision" in lower:
        code = "E_DAMAGED_REVISION"
    elif "missing node" in lower or "not found" in lower or "unknown object" in lower or "unknown light" in lower:
        code = "E_OBJECT_NOT_FOUND"
    elif "solid" in lower and ("только" in lower or "mode" in lower):
        code = "E_MODE_UNSUPPORTED"
    elif isinstance(exc, (SyntaxError, NameError, ImportError)):
        code = "E_CODE_SANDBOX"
    elif isinstance(exc, (ValueError, TypeError, KeyError)):
        code = "E_INVALID_ARGUMENT"
    elif isinstance(exc, (RuntimeError, OSError)):
        code = "E_BACKEND_UNAVAILABLE" if ("vulkan" in lower or "gpu" in lower or "install" in lower) else "E_INTERNAL"
    else:
        code = "E_INTERNAL"
    meta = ERROR_CATALOG[code]
    return {
        "error": True,
        "code": code,
        "category": meta["category"],
        "message": msg,
        "hint": meta["hint"],
        "exception_type": exc.__class__.__name__,
    }


def list_error_codes() -> dict[str, dict[str, str]]:
    """Return the full catalog of structured error codes."""
    return {k: dict(v) for k, v in ERROR_CATALOG.items()}
