"""Backend discovery, registration, and lazy loading."""

import importlib
import importlib.util
import pkgutil
import warnings
from contextlib import contextmanager
from typing import Dict, List, Optional, Any

from denote.base import COMMERCIAL_USE_VALUES

# Module-level registry: backend_name -> {config, adapter (lazy), tasks}
_registry: Dict[str, Dict[str, Any]] = {}

# Tracks whether auto-discovery has run
_discovered = False


def _discover_backends():
    """Scan denote.backends.* for BACKEND_CONFIG dicts. Called once on first access."""
    global _discovered
    if _discovered:
        return
    _discovered = True

    try:
        import denote.backends as backends_pkg
    except ImportError:
        return

    for importer, modname, ispkg in pkgutil.iter_modules(
        backends_pkg.__path__, prefix="denote.backends."
    ):
        if not ispkg:
            continue
        try:
            config_mod = importlib.import_module(f"{modname}.config")
            config = getattr(config_mod, "BACKEND_CONFIG", None)
            if config is None:
                continue
            name = config["name"]
            _registry[name] = {
                "config": config,
                "adapter": None,  # lazy
                "module_path": modname,
            }
        except Exception as e:
            warnings.warn(
                f"Failed to load backend config from {modname}: {e}",
                stacklevel=2,
            )


@contextmanager
def tool_import(name: str, *, pip_install: Optional[str] = None):
    """Around the import of backend ``name``'s tool: a failure says what to install.

    That is ``pip_install``, by default the config's: requirements with spaces between them.

    Adapters import their tool only when they run, so each does it inside this. The error
    keeps its kind (``ModuleNotFoundError`` when the module is not there) and its ``name``.
    """
    try:
        yield
    except ImportError as e:
        kind = (
            ModuleNotFoundError if isinstance(e, ModuleNotFoundError) else ImportError
        )
        what = str(pip_install or get_config(name).get("pip_install") or name)
        if not set(what) & set("\"';"):  # else a plugin wrote it for a shell itself
            # quoted, as a shell reads the > of a version bound as a redirection
            what = " ".join(
                f'"{r}"' if set(r) & set("<>[") else r for r in what.split()
            )
        raise kind(
            f"Backend '{name}' requires: pip install {what}\nOriginal error: {e}",
            name=e.name,
            path=e.path,
        ) from e


def _load_adapter(name: str):
    """Lazily load and instantiate the adapter for a backend."""
    entry = _registry.get(name)
    if entry is None:
        raise KeyError(f"Unknown backend: '{name}'")

    if entry["adapter"] is not None:
        return entry["adapter"]

    module_path = entry["module_path"]
    config = entry["config"]

    with tool_import(name):
        adapter_mod = importlib.import_module(f"{module_path}.adapter")
        adapter_cls = getattr(adapter_mod, "Adapter")
        entry["adapter"] = adapter_cls(config)

    return entry["adapter"]


def register_backend(
    name: str,
    config: dict,
    adapter: Any = None,
):
    """Register a backend (for third-party plugins).

    Args:
        name: Unique backend identifier.
        config: BACKEND_CONFIG dict with at minimum 'name' and 'tasks'. Its
            ``commercial_use`` must be one of ``denote.base.COMMERCIAL_USE_VALUES``;
            a config without one is registered as ``"unclear"`` (the caller's
            dict is not modified).
        adapter: Optional pre-instantiated adapter. If None, will be loaded
            lazily from the module path if available.

    Raises:
        ValueError: If ``commercial_use`` is not a known value.
    """
    commercial_use = config.get("commercial_use", "unclear")
    if commercial_use not in COMMERCIAL_USE_VALUES:
        raise ValueError(
            f"Backend '{name}': commercial_use={commercial_use!r} is not one of "
            f"{COMMERCIAL_USE_VALUES}"
        )
    config = {**config, "commercial_use": commercial_use}
    _registry[name] = {
        "config": config,
        "adapter": adapter,
        "module_path": config.get("module_path", ""),
    }


def get_backend(name: str) -> dict:
    """Get a backend's config and lazily-loaded adapter.

    Returns:
        Dict with 'config' and 'adapter' keys.
    """
    _discover_backends()
    if name not in _registry:
        raise KeyError(
            f"Unknown backend: '{name}'. Available: {sorted(_registry.keys())}"
        )
    adapter = _load_adapter(name)
    return {"config": _registry[name]["config"], "adapter": adapter}


def list_backends(task: Optional[str] = None) -> List[str]:
    """List registered backends, optionally filtered by task.

    Args:
        task: If set, only return backends that support this task
            ('transcribe', 'pitch', 'chords', 'beats', 'separate').

    Returns:
        Sorted list of backend names.
    """
    _discover_backends()
    if task is None:
        return sorted(_registry.keys())
    return sorted(
        name
        for name, entry in _registry.items()
        if task in entry["config"].get("tasks", [])
    )


def _is_installed(name: str) -> bool:
    """Whether backend ``name`` can run as things are, found without importing its tool.

    Looks for the config's ``import_name``; a config without one is taken at its word. A
    loaded adapter proves nothing, as adapters import their tool only when they run. A
    backend registered without a ``module_path`` runs on the adapter it came with.
    A backend with its own environment (``isolated_env``) is never a stand-in for another:
    that environment may have to be built, so it runs when it is asked for by name.
    """
    entry = _registry[name]
    config = entry["config"]
    if not entry["module_path"]:
        return entry["adapter"] is not None
    if "isolated_env" in config:
        return False
    import_name = config.get("import_name")
    if not import_name:
        return True
    try:
        spec = importlib.util.find_spec(import_name)
    except ValueError:  # already imported, without a spec
        return True
    except (
        Exception
    ):  # a dotted name imports its parent, which may be missing or broken
        return False
    # a plain folder of that name on the path has a spec too, with no origin
    return spec is not None and spec.origin is not None


def get_default_backend(task: str) -> str:
    """Return the name of the backend that runs ``task`` when none is named.

    That is the backend whose ``default_for`` holds the task if it is installed, else the
    first installed backend for the task, by name. When none is installed it is still the
    declared default, so that running it says what to install.
    """
    _discover_backends()
    declared = [
        name
        for name, entry in _registry.items()
        if task in entry["config"].get("default_for", [])
    ]
    candidates = [*declared, *list_backends(task)]
    if not candidates:
        raise ValueError(
            f"No backends registered for task '{task}'. "
            f"Install a backend: pip install denote[basic_pitch]"
        )
    return next(filter(_is_installed, candidates), candidates[0])


def get_config(name: str) -> dict:
    """Get a backend's config without loading its adapter."""
    _discover_backends()
    if name not in _registry:
        raise KeyError(f"Unknown backend: '{name}'")
    return _registry[name]["config"]


def clear_registry():
    """Clear all registered backends. Useful for testing."""
    global _discovered
    _registry.clear()
    _discovered = False
