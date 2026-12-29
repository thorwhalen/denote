# denote.registry

Backend discovery, registration, and lazy loading.

### Functions

| [`clear_registry`](#denote.registry.clear_registry)()                          | Clear all registered backends.                                              |
|--------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------|
| [`get_backend`](#denote.registry.get_backend)(name)                         | Get a backend's config and lazily-loaded adapter.                           |
| [`get_config`](#denote.registry.get_config)(name)                          | Get a backend's config without loading its adapter.                         |
| [`get_default_backend`](#denote.registry.get_default_backend)(task)                 | Return the name of the backend that runs `task` when none is named.         |
| [`list_backends`](#denote.registry.list_backends)([task])                     | List registered backends, optionally filtered by task.                      |
| [`register_backend`](#denote.registry.register_backend)(name, config[, adapter]) | Register a backend (for third-party plugins).                               |
| [`tool_import`](#denote.registry.tool_import)(name, \*[, pip_install])      | Around the import of backend `name`'s tool: a failure says what to install. |

### denote.registry.clear_registry()

Clear all registered backends. Useful for testing.

### denote.registry.get_backend(name)

Get a backend’s config and lazily-loaded adapter.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)
* **Returns:**
  Dict with ‘config’ and ‘adapter’ keys.

### denote.registry.get_config(name)

Get a backend’s config without loading its adapter.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### denote.registry.get_default_backend(task)

Return the name of the backend that runs `task` when none is named.

That is the backend whose `default_for` holds the task if it is installed, else the
first installed backend for the task, by name. When none is installed it is still the
declared default, so that running it says what to install.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### denote.registry.list_backends(task=None)

List registered backends, optionally filtered by task.

* **Parameters:**
  **task** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – If set, only return backends that support this task
  (‘transcribe’, ‘pitch’, ‘chords’, ‘beats’, ‘separate’).
* **Return type:**
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]
* **Returns:**
  Sorted list of backend names.

### denote.registry.register_backend(name, config, adapter=None)

Register a backend (for third-party plugins).

* **Parameters:**
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Unique backend identifier.
  * **config** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – BACKEND_CONFIG dict with at minimum ‘name’ and ‘tasks’. Its
    `commercial_use` must be one of `denote.base.COMMERCIAL_USE_VALUES`;
    a config without one is registered as `"unclear"` (the caller’s
    dict is not modified).
  * **adapter** ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)) – Optional pre-instantiated adapter. If None, will be loaded
    lazily from the module path if available.
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If `commercial_use` is not a known value.

### denote.registry.tool_import(name, `*`, pip_install=None)

Around the import of backend `name`’s tool: a failure says what to install.

That is `pip_install`, by default the config’s: requirements with spaces between them.

Adapters import their tool only when they run, so each does it inside this. The error
keeps its kind (`ModuleNotFoundError` when the module is not there) and its `name`.
