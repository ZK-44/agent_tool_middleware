"""Tier 0 zero-latency JSON Schema argument validator to prevent parameter hallucination."""

from __future__ import annotations

import re
from typing import Any


def _check_type(value: Any, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "null":
        return value is None
    return True


def _validate_value(value: Any, schema: dict[str, Any], path: str) -> list[str]:
    errors: list[str] = []
    expected_type = schema.get("type")

    if isinstance(expected_type, str):
        if not _check_type(value, expected_type):
            errors.append(f"Parameter '{path}' expected type '{expected_type}', got '{type(value).__name__}'.")
            return errors
    elif isinstance(expected_type, list):
        if not any(_check_type(value, t) for t in expected_type if isinstance(t, str)):
            errors.append(f"Parameter '{path}' expected one of types {expected_type}, got '{type(value).__name__}'.")
            return errors

    if "enum" in schema and isinstance(schema["enum"], list):
        if value not in schema["enum"]:
            errors.append(f"Parameter '{path}' value {value!r} is not in allowed enum {schema['enum']}.")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            errors.append(f"Parameter '{path}' length {len(value)} is less than minLength {schema['minLength']}.")
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            errors.append(f"Parameter '{path}' length {len(value)} exceeds maxLength {schema['maxLength']}.")
        if "pattern" in schema and isinstance(schema["pattern"], str):
            if re.search(schema["pattern"], value) is None:
                errors.append(f"Parameter '{path}' does not match required pattern '{schema['pattern']}'.")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"Parameter '{path}' value {value} is less than minimum {schema['minimum']}.")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"Parameter '{path}' value {value} exceeds maximum {schema['maximum']}.")

    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for idx, item in enumerate(value):
            errors.extend(_validate_value(item, schema["items"], f"{path}[{idx}]"))

    if isinstance(value, dict):
        errors.extend(validate_arguments(value, schema, prefix=f"{path}."))

    return errors


def validate_arguments(
    args: dict[str, Any], schema: dict[str, Any], *, prefix: str = ""
) -> list[str]:
    """Validate candidate tool call arguments against a canonical JSON Schema.

    Returns a list of human-readable validation errors (empty list means valid).
    """
    if not isinstance(args, dict):
        return [f"Arguments must be an object/dict, got '{type(args).__name__}'."]

    errors: list[str] = []
    properties = schema.get("properties")
    prop_map = properties if isinstance(properties, dict) else {}

    required = schema.get("required")
    if isinstance(required, list):
        for req_key in required:
            if req_key not in args or args[req_key] is None:
                errors.append(f"Missing required parameter '{prefix}{req_key}'.")

    if schema.get("additionalProperties") is False:
        for key in args:
            if key not in prop_map:
                errors.append(f"Unexpected parameter '{prefix}{key}' is not allowed by schema.")

    for key, value in args.items():
        if key in prop_map and isinstance(prop_map[key], dict):
            errors.extend(_validate_value(value, prop_map[key], f"{prefix}{key}"))

    return errors
