"""Domain workspace and role definitions (extensible for future authentication)."""

from dataclasses import dataclass
from enum import Enum


class WorkspaceRole(str, Enum):
    """Supported application perspective modes in v1 single-workspace demo."""

    SME_OWNER = "sme_owner"
    CREDIT_ANALYST = "credit_analyst"


@dataclass(frozen=True)
class WorkspaceContext:
    """Execution context carrying workspace identity and active view role."""

    workspace_id: str = "default"
    active_role: WorkspaceRole = WorkspaceRole.SME_OWNER
    user_id: str | None = None
