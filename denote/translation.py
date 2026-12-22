"""Parameter translation between normalized and native backend interfaces."""

import warnings
from typing import Dict, Callable, Any, Optional


def make_kwargs_translator(
    param_map: Dict[str, Optional[dict]],
    *,
    on_unsupported: Optional[str] = None,
) -> Callable:
    """Create a function that translates normalized kwargs to native kwargs.

    Args:
        param_map: Mapping of normalized_name -> native config dict.
            Each config dict can have:
            - 'native_name': str — the backend's parameter name
            - 'coerce': callable — normalized value -> native value
            - 'default': Any — default value if not provided, given in the
              normalized unit (so it goes through 'coerce' too)
            - None — parameter is not supported by this backend
        on_unsupported: What to do with a parameter the backend cannot take:
            'raise', 'warn' (and drop it) or 'ignore'. By default a name that is not
            in ``param_map`` (a typo, or another backend's option) raises, and a
            name ``param_map`` lists as unsupported (None) is warned about.

    Returns:
        A function that translates kwargs dicts.
    """
    if on_unsupported not in (None, "raise", "warn", "ignore"):
        raise ValueError(
            f"on_unsupported is 'raise', 'warn' or 'ignore', not {on_unsupported!r}"
        )
    on_unknown = on_unsupported or "raise"
    on_listed = on_unsupported or "warn"
    supported_names = {k for k, v in param_map.items() if v is not None}

    def translate(**kwargs) -> dict:
        native_kwargs = {}

        for name, value in kwargs.items():
            if name not in param_map:
                if on_unknown == "raise":
                    raise ValueError(
                        f"Unsupported parameter: '{name}'. "
                        f"Supported: {sorted(supported_names)}"
                    )
                elif on_unknown == "warn":
                    warnings.warn(
                        f"Parameter '{name}' is not supported by this backend "
                        f"and will be ignored.",
                        stacklevel=3,
                    )
                continue

            config = param_map[name]
            if config is None:
                # Explicitly unsupported
                if on_listed == "raise":
                    raise ValueError(
                        f"Unsupported parameter: '{name}'. "
                        f"Supported: {sorted(supported_names)}"
                    )
                elif on_listed == "warn":
                    warnings.warn(
                        f"Parameter '{name}' is not supported by this backend.",
                        stacklevel=3,
                    )
                continue

            native_name = config.get("native_name", name)
            coerce = config.get("coerce")
            if coerce is not None:
                value = coerce(value)
            native_kwargs[native_name] = value

        # Apply defaults for params not provided
        for name, config in param_map.items():
            if config is None:
                continue
            native_name = config.get("native_name", name)
            if native_name not in native_kwargs and "default" in config:
                value = config["default"]
                coerce = config.get("coerce")
                if coerce is not None and value is not None:
                    value = coerce(value)
                native_kwargs[native_name] = value

        return native_kwargs

    return translate


def validate_param(name: str, value: Any, config: dict) -> Any:
    """Validate a single parameter against its config constraints.

    Checks 'min', 'max', and 'choices' constraints.
    """
    if "min" in config and value < config["min"]:
        raise ValueError(
            f"Parameter '{name}' value {value} is below minimum {config['min']}"
        )
    if "max" in config and value > config["max"]:
        raise ValueError(
            f"Parameter '{name}' value {value} is above maximum {config['max']}"
        )
    if "choices" in config and value not in config["choices"]:
        raise ValueError(
            f"Parameter '{name}' value {value!r} not in {config['choices']}"
        )
    return value
