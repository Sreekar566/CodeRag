"""
Repository registry and incremental indexing package.
"""
from typing import Any

from src.registry.models import (
    RepositoryMetadata,
    ChangeSet,
    IncrementalIndexResult,
)
from src.registry.registry import (
    RepoRegistry,
    get_repo_registry,
    get_default_registry_path,
)
from src.registry.incremental import (
    IncrementalIndexer,
    detect_changes,
    index_repository_incremental,
)

__all__ = [
    "RepositoryMetadata",
    "ChangeSet",
    "IncrementalIndexResult",
    "RepoRegistry",
    "get_repo_registry",
    "get_default_registry_path",
    "DEFAULT_REGISTRY_PATH",
    "IncrementalIndexer",
    "detect_changes",
    "index_repository_incremental",
]


def __getattr__(name: str) -> Any:
    """Lazily expose DEFAULT_REGISTRY_PATH from active Settings."""
    if name == "DEFAULT_REGISTRY_PATH":
        return get_default_registry_path()
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
