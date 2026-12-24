"""Label checks: a document is only loaded if every label is on the approved lists."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from auditbrain.domain.models import Authority, DocumentLabel


class Level(BaseModel):
    """How one level of heading looks in a family of documents."""

    model_config = ConfigDict(extra="forbid")

    heading: str
    keep_line: bool = False  # the matching line is also body text, e.g. "3.18 Auditors must..."
    authority: dict[str, Authority] = {}

    @field_validator("heading")
    @classmethod
    def _compiles(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as e:
            raise ValueError(f"invalid heading pattern {value!r}: {e}") from e
        return value


class LabelRules(BaseModel):
    """The approved label values and the known document structures."""

    model_config = ConfigDict(extra="forbid")

    labels: dict[str, list[str]]
    structures: dict[str, list[Level]]


def check_label(entry: dict[str, Any], rules: LabelRules) -> tuple[DocumentLabel | None, list[str]]:
    """Validate one catalog entry.

    Returns:
        The label and no problems, or ``None`` and every problem found.
    """
    try:
        label = DocumentLabel.model_validate(entry)
    except ValidationError as e:
        return None, [f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()]

    problems = []
    for name, allowed in rules.labels.items():
        value = getattr(label, name)
        values = value if isinstance(value, list) else [value]
        problems += [
            f"{name}: {v!r} is not on the approved list" for v in values if v not in allowed
        ]
    if not label.access:
        problems.append("access: no group may open this document")
    if label.structure not in rules.structures:
        problems.append(f"structure: {label.structure!r} is not defined")
    if label.rights == "license-needed":
        problems.append("rights: the publisher requires a license to load this into software")
    if label.status == "replaced" and label.effective_to is None:
        problems.append("effective_to: required when status is 'replaced'")
    return (None, problems) if problems else (label, [])
