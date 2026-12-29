"""Agent3D Plugin API (Section 26: 26.01 - 26.14).

Provides a clean, decorator-based extension system supporting:
- 26.01 Custom operations
- 26.02 Geometry generators
- 26.03 Custom modifiers (dispatched by modifier_stack)
- 26.04 Custom Geometry Nodes
- 26.05 Custom Shader Nodes
- 26.06 Custom importers & exporters (dispatched by io_exchange)
- 26.07 Custom physics solvers
- 26.08 Custom validators
- 26.09 Custom render passes
- 26.10 Event handlers
- 26.11 Pre/post scene evaluation hooks
- 26.12 Pre/post render hooks
- 26.13 Automatic MCP registration of allowed extensions
- 26.14 Extension dependency & semver version management
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from agent3d.errors import Agent3DError

_SEMVER_RE = re.compile(r"^\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:[-+].*)?\s*$")
_CLAUSE_RE = re.compile(r"^\s*(==|!=|>=|<=|>|<|\^|~)?\s*([0-9]+(?:\.[0-9]+){0,2})\s*$")


def _parse_version(ver: str) -> tuple[int, int, int]:
    m = _SEMVER_RE.match(str(ver).strip())
    if not m:
        raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid semver version: {ver!r}")
    return (int(m.group(1)), int(m.group(2) or 0), int(m.group(3) or 0))


def check_version_constraint(installed: str, constraint: str) -> bool:
    """Return True if ``installed`` semver satisfies ``constraint`` (supports *, ==, !=, >=, <=, >, <, ^, ~, comma-AND)."""
    cs = str(constraint).strip()
    if not cs or cs == "*":
        return True
    iv = _parse_version(installed)
    for part in cs.split(","):
        p = part.strip()
        if not p or p == "*":
            continue
        m = _CLAUSE_RE.match(p)
        if not m:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Invalid version constraint clause: {p!r}")
        op = m.group(1) or "=="
        cv = _parse_version(m.group(2))
        if op == "==" and iv != cv:
            return False
        elif op == "!=" and iv == cv:
            return False
        elif op == ">=" and iv < cv:
            return False
        elif op == "<=" and iv > cv:
            return False
        elif op == ">" and iv <= cv:
            return False
        elif op == "<" and iv >= cv:
            return False
        elif op == "^":
            if iv < cv:
                return False
            if cv[0] > 0:
                if iv[0] != cv[0]:
                    return False
            elif cv[1] > 0:
                if iv[0] != 0 or iv[1] != cv[1]:
                    return False
            else:
                if iv != cv:
                    return False
        elif op == "~":
            if iv < cv or iv[0] != cv[0] or iv[1] != cv[1]:
                return False
    return True


@dataclass
class PluginManifest:
    """Metadata, version, and dependency specification for an Agent3D plugin."""

    name: str
    version: str = "1.0.0"
    description: str = ""
    author: str = ""
    dependencies: dict[str, str] = field(default_factory=dict)
    permissions: tuple[str, ...] = ("scene",)
    enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise Agent3DError("E_INVALID_ARGUMENT", "Plugin name must be a non-empty string.")
        _parse_version(self.version)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "author": self.author,
            "dependencies": dict(self.dependencies),
            "permissions": list(self.permissions),
            "enabled": self.enabled,
        }


@dataclass
class RegisteredExtension:
    kind: str
    name: str
    fn: Callable[..., Any]
    plugin: str | None = None
    description: str = ""
    expose_mcp: bool = False
    mcp_name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "plugin": self.plugin,
            "description": self.description,
            "expose_mcp": self.expose_mcp,
            "mcp_name": self.mcp_name,
            "metadata": dict(self.metadata),
        }


class PluginRegistry:
    """Central registry for all Agent3D plugin extension points and lifecycle hooks."""

    def __init__(self) -> None:
        self.manifests: dict[str, PluginManifest] = {}
        self.operations: dict[str, RegisteredExtension] = {}
        self.geometry_generators: dict[str, RegisteredExtension] = {}
        self.modifiers: dict[str, RegisteredExtension] = {}
        self.geo_nodes: dict[str, RegisteredExtension] = {}
        self.shader_nodes: dict[str, RegisteredExtension] = {}
        self.importers: dict[str, RegisteredExtension] = {}
        self.exporters: dict[str, RegisteredExtension] = {}
        self.physics_solvers: dict[str, RegisteredExtension] = {}
        self.validators: dict[str, RegisteredExtension] = {}
        self.render_passes: dict[str, RegisteredExtension] = {}
        self.event_handlers: dict[str, list[RegisteredExtension]] = {}
        self.hooks: dict[str, list[RegisteredExtension]] = {
            "before_eval": [],
            "after_eval": [],
            "before_render": [],
            "after_render": [],
        }
        self._registered_mcp_ops: dict[str, str] = {}

    def _bucket(self, kind: str) -> dict[str, RegisteredExtension]:
        mapping = {
            "operation": self.operations,
            "geometry_generator": self.geometry_generators,
            "modifier": self.modifiers,
            "geo_node": self.geo_nodes,
            "shader_node": self.shader_nodes,
            "importer": self.importers,
            "exporter": self.exporters,
            "physics_solver": self.physics_solvers,
            "validator": self.validators,
            "render_pass": self.render_passes,
        }
        if kind not in mapping:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown extension kind: {kind!r}")
        return mapping[kind]

    def _is_enabled(self, plugin: str | None) -> bool:
        if plugin is None or plugin not in self.manifests:
            return True
        return self.manifests[plugin].enabled

    # --- 26.14 Plugin Lifecycle, Versions & Dependencies ---

    def register_plugin(self, manifest: PluginManifest) -> PluginManifest:
        """Register a plugin manifest and validate declared dependency versions."""
        for dep, constraint in manifest.dependencies.items():
            if dep in self.manifests:
                dep_ver = self.manifests[dep].version
                if not check_version_constraint(dep_ver, constraint):
                    raise Agent3DError(
                        "E_INVALID_ARGUMENT",
                        f"Plugin {manifest.name!r} requires {dep} {constraint}, but {dep_ver} is installed.",
                    )
        self.manifests[manifest.name] = manifest
        return manifest

    def validate_dependencies(self) -> list[str]:
        """Validate all installed plugins and return topological load order (detecting missing deps & cycles)."""
        for name, m in self.manifests.items():
            for dep, constraint in m.dependencies.items():
                if dep not in self.manifests:
                    raise Agent3DError(
                        "E_OBJECT_NOT_FOUND",
                        f"Plugin {name!r} depends on missing plugin {dep!r} ({constraint}).",
                    )
                dep_ver = self.manifests[dep].version
                if not check_version_constraint(dep_ver, constraint):
                    raise Agent3DError(
                        "E_INVALID_ARGUMENT",
                        f"Plugin {name!r} requires {dep} {constraint}, found {dep_ver}.",
                    )

        # Topological sort with cycle detection (0=unvisited, 1=visiting, 2=done)
        state: dict[str, int] = {}
        order: list[str] = []

        def _visit(n: str, stack: list[str]) -> None:
            st = state.get(n, 0)
            if st == 2:
                return
            if st == 1:
                cycle = " -> ".join(stack[stack.index(n) :] + [n])
                raise Agent3DError("E_CYCLE_DETECTED", f"Cyclic plugin dependency detected: {cycle}")
            state[n] = 1
            for dep in self.manifests[n].dependencies:
                _visit(dep, stack + [n])
            state[n] = 2
            order.append(n)

        for name in sorted(self.manifests):
            _visit(name, [])
        return order

    def enable_plugin(self, name: str) -> None:
        if name not in self.manifests:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Plugin not found: {name!r}")
        self.manifests[name].enabled = True

    def disable_plugin(self, name: str) -> None:
        if name not in self.manifests:
            raise Agent3DError("E_OBJECT_NOT_FOUND", f"Plugin not found: {name!r}")
        self.manifests[name].enabled = False

    def unregister_plugin(self, name: str) -> dict[str, Any]:
        """Remove a plugin manifest, all of its extensions, hooks, events, and auto-registered MCP ops."""
        removed = 0
        for kind in (
            "operation",
            "geometry_generator",
            "modifier",
            "geo_node",
            "shader_node",
            "importer",
            "exporter",
            "physics_solver",
            "validator",
            "render_pass",
        ):
            bucket = self._bucket(kind)
            drop = [k for k, v in bucket.items() if v.plugin == name]
            for k in drop:
                ext = bucket.pop(k)
                removed += 1
                if ext.mcp_name:
                    self._unregister_mcp_op(ext.mcp_name)
        for ev, lst in list(self.event_handlers.items()):
            kept = [h for h in lst if h.plugin != name]
            removed += len(lst) - len(kept)
            self.event_handlers[ev] = kept
        for hk, lst in list(self.hooks.items()):
            kept = [h for h in lst if h.plugin != name]
            removed += len(lst) - len(kept)
            self.hooks[hk] = kept
        self.manifests.pop(name, None)
        return {"unregistered": name, "extensions_removed": removed}

    def unregister(self, kind: str, name: str) -> bool:
        """Remove a single named extension and its MCP registration if present."""
        key = name.lower() if kind in ("importer", "exporter") else name
        if kind in ("importer", "exporter") and not key.startswith("."):
            key = "." + key
        bucket = self._bucket(kind)
        ext = bucket.pop(key, None)
        if ext is None:
            return False
        if ext.mcp_name:
            self._unregister_mcp_op(ext.mcp_name)
        return True

    # --- 26.13 Automatic MCP Registration ---

    def _register_mcp_op(
        self,
        op_name: str,
        ext: RegisteredExtension,
        *,
        summary: str = "",
        params: tuple[Any, ...] = (),
        mutates_scene: bool = False,
        tags: tuple[str, ...] = (),
    ) -> str:
        from agent3d import api_registry

        spec = api_registry.OperationSpec(
            name=op_name,
            category=f"plugin:{ext.kind}",
            summary=summary or ext.description or f"Plugin {ext.kind} '{ext.name}'",
            sdk_method=f"plugins.{ext.kind}:{ext.name}",
            mcp_tool="run_code",
            aliases=(ext.name,),
            params=params,
            mutates_scene=mutates_scene,
            requires_revision=False,
            tags=("plugin", ext.kind, ext.name, *tags),
            since="3.0.0",
        )
        api_registry.register_operation(spec)
        self._registered_mcp_ops[op_name] = ext.plugin or ext.name
        return op_name

    def _unregister_mcp_op(self, op_name: str) -> None:
        from agent3d import api_registry

        if op_name in self._registered_mcp_ops:
            api_registry.unregister_operation(op_name)
            self._registered_mcp_ops.pop(op_name, None)

    def register_extension(
        self,
        kind: str,
        name: str,
        fn: Callable[..., Any],
        *,
        plugin: str | None = None,
        description: str = "",
        expose_mcp: bool = False,
        mcp_name: str | None = None,
        mcp_params: tuple[Any, ...] = (),
        mutates_scene: bool = False,
        tags: tuple[str, ...] = (),
        metadata: dict[str, Any] | None = None,
    ) -> RegisteredExtension:
        if not callable(fn):
            raise Agent3DError("E_INVALID_ARGUMENT", f"Extension {name!r} handler must be callable.")
        key = name.lower() if kind in ("importer", "exporter") else name
        if kind in ("importer", "exporter") and not key.startswith("."):
            key = "." + key
        doc = description or (fn.__doc__.strip().splitlines()[0] if fn.__doc__ else "")
        fq_mcp = (mcp_name or f"plugin.{kind}.{key.lstrip('.')}") if expose_mcp else None
        ext = RegisteredExtension(
            kind=kind,
            name=key,
            fn=fn,
            plugin=plugin,
            description=doc,
            expose_mcp=expose_mcp,
            mcp_name=fq_mcp,
            metadata=dict(metadata or {}),
        )
        self._bucket(kind)[key] = ext
        if expose_mcp and fq_mcp:
            self._register_mcp_op(
                fq_mcp,
                ext,
                summary=doc,
                params=mcp_params,
                mutates_scene=mutates_scene,
                tags=tags,
            )
        return ext

    def get(self, kind: str, name: str) -> RegisteredExtension | None:
        key = name.lower() if kind in ("importer", "exporter") else name
        if kind in ("importer", "exporter") and not key.startswith("."):
            key = "." + key
        ext = self._bucket(kind).get(key)
        if ext is None or not self._is_enabled(ext.plugin):
            return None
        return ext

    def call_operation(self, name: str, *args: Any, **kwargs: Any) -> Any:
        ext = self.get("operation", name)
        if ext is None:
            raise Agent3DError("E_UNKNOWN_OPERATION", f"Plugin operation not found or disabled: {name!r}")
        return ext.fn(*args, **kwargs)

    # --- 26.10 Events & 26.11/26.12 Hooks ---

    def add_event_handler(
        self,
        event_name: str,
        fn: Callable[..., Any],
        *,
        plugin: str | None = None,
        description: str = "",
    ) -> RegisteredExtension:
        ext = RegisteredExtension(kind="event_handler", name=event_name, fn=fn, plugin=plugin, description=description)
        self.event_handlers.setdefault(event_name, []).append(ext)
        return ext

    def fire_event(self, event_name: str, payload: Any = None) -> list[Any]:
        results: list[Any] = []
        for ext in self.event_handlers.get(event_name, ()):
            if self._is_enabled(ext.plugin):
                results.append(ext.fn(payload))
        return results

    def add_hook(
        self,
        hook_name: str,
        fn: Callable[..., Any],
        *,
        plugin: str | None = None,
        description: str = "",
    ) -> RegisteredExtension:
        if hook_name not in self.hooks:
            raise Agent3DError(
                "E_INVALID_ARGUMENT",
                f"Unknown hook {hook_name!r}. Valid hooks: {sorted(self.hooks)}",
            )
        ext = RegisteredExtension(kind="hook", name=hook_name, fn=fn, plugin=plugin, description=description)
        self.hooks[hook_name].append(ext)
        return ext

    def fire_hook(self, hook_name: str, context: dict[str, Any] | None = None) -> list[Any]:
        if hook_name not in self.hooks:
            raise Agent3DError("E_INVALID_ARGUMENT", f"Unknown hook {hook_name!r}")
        ctx = {} if context is None else context
        results: list[Any] = []
        for ext in self.hooks[hook_name]:
            if self._is_enabled(ext.plugin):
                results.append(ext.fn(ctx))
        return results

    def list_plugins(self) -> dict[str, Any]:
        return {
            "plugins": [m.to_dict() for m in self.manifests.values()],
            "operations": sorted(self.operations.keys()),
            "geometry_generators": sorted(self.geometry_generators.keys()),
            "modifiers": sorted(self.modifiers.keys()),
            "geo_nodes": sorted(self.geo_nodes.keys()),
            "shader_nodes": sorted(self.shader_nodes.keys()),
            "importers": sorted(self.importers.keys()),
            "exporters": sorted(self.exporters.keys()),
            "physics_solvers": sorted(self.physics_solvers.keys()),
            "validators": sorted(self.validators.keys()),
            "render_passes": sorted(self.render_passes.keys()),
            "events": {k: len(v) for k, v in self.event_handlers.items() if v},
            "hooks": {k: len(v) for k, v in self.hooks.items() if v},
            "mcp_exposed": sorted(self._registered_mcp_ops.keys()),
        }


DEFAULT_REGISTRY = PluginRegistry()


def _make_decorator(kind: str):
    def _decorator(
        name: str,
        *,
        plugin: str | None = None,
        description: str = "",
        expose_mcp: bool = False,
        mcp_name: str | None = None,
        mcp_params: tuple[Any, ...] = (),
        mutates_scene: bool = False,
        tags: tuple[str, ...] = (),
        registry: PluginRegistry | None = None,
        **metadata: Any,
    ):
        reg = DEFAULT_REGISTRY if registry is None else registry

        def _wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
            reg.register_extension(
                kind,
                name,
                fn,
                plugin=plugin,
                description=description,
                expose_mcp=expose_mcp,
                mcp_name=mcp_name,
                mcp_params=mcp_params,
                mutates_scene=mutates_scene,
                tags=tags,
                metadata=metadata,
            )
            return fn

        return _wrap

    return _decorator


operation = _make_decorator("operation")
geometry_generator = _make_decorator("geometry_generator")
modifier = _make_decorator("modifier")
geo_node = _make_decorator("geo_node")
shader_node = _make_decorator("shader_node")
importer = _make_decorator("importer")
exporter = _make_decorator("exporter")
physics_solver = _make_decorator("physics_solver")
validator = _make_decorator("validator")
render_pass = _make_decorator("render_pass")


def event_handler(event_name: str, *, plugin: str | None = None, description: str = "", registry: PluginRegistry | None = None):
    reg = DEFAULT_REGISTRY if registry is None else registry

    def _wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
        reg.add_event_handler(event_name, fn, plugin=plugin, description=description)
        return fn

    return _wrap


def _make_hook_decorator(hook_name: str):
    def _hook(fn: Callable[..., Any] | None = None, *, plugin: str | None = None, description: str = "", registry: PluginRegistry | None = None):
        reg = DEFAULT_REGISTRY if registry is None else registry

        def _wrap(func: Callable[..., Any]) -> Callable[..., Any]:
            reg.add_hook(hook_name, func, plugin=plugin, description=description)
            return func

        if fn is not None:
            return _wrap(fn)
        return _wrap

    return _hook


before_eval = _make_hook_decorator("before_eval")
after_eval = _make_hook_decorator("after_eval")
before_render = _make_hook_decorator("before_render")
after_render = _make_hook_decorator("after_render")


def fire_event(event_name: str, payload: Any = None, *, registry: PluginRegistry | None = None) -> list[Any]:
    return (DEFAULT_REGISTRY if registry is None else registry).fire_event(event_name, payload)


def fire_hook(hook_name: str, context: dict[str, Any] | None = None, *, registry: PluginRegistry | None = None) -> list[Any]:
    return (DEFAULT_REGISTRY if registry is None else registry).fire_hook(hook_name, context)
