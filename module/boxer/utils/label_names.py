"""Short display/export names for detector categories."""

import re


def simple_label(label):
    """Drop a detector's parenthetical qualifier and trailing alias names.

    Ordinary multiword categories are preserved; simplification never changes
    instance identity or combines two objects.
    """
    qualified = re.match(r"^(.+?)[_\s]*\([^)]*\)(?:\s.*)?$", label.strip())
    return qualified.group(1).rstrip("_ ") if qualified else label.strip()
