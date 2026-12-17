"""Utilities shared by the GAMES reconstruction stages."""

import re


def object_name(category: str, instance_id: str | int) -> str:
    """Name a public asset using its semantic category and immutable scene instance ID."""
    number = str(instance_id)
    label = re.sub(r"[^a-z0-9]+", "_", category.casefold()).strip("_")
    if not label or not number.isascii() or not number.isdecimal():
        raise ValueError(f"Invalid object identity: {category!r}, {instance_id!r}")
    return f"{label}_{int(number):04d}"
