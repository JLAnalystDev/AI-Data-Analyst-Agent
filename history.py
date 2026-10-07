from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from persistence.database import Database, get_database
from persistence.repositories import ProjectRepository


def readable_project_name(filename: str) -> str:
    stem = Path(filename).stem.replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", stem).strip().title() or "Untitled Analysis"


class HistoryManager:
    """Persist lightweight analysis projects without storing full datasets.

    Public API is unchanged; storage now runs through SQLAlchemy repositories
    over the shared production database, so projects, datasets, analysis runs,
    and reports coexist in one schema without any loss of behavior.
    """

    def __init__(
        self,
        database_path: str | Path = "data/analysis_history.db",
        database: Database | None = None,
    ) -> None:
        self.database = database or get_database()
        self._repo = ProjectRepository(self.database)
        self.database.create_all()

    def create_analysis(
        self,
        project: Dict[str, Any],
        *,
        owner: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> str:
        return self._repo.create(project, owner=owner, tenant_id=tenant_id)

    def get_analyses(
        self,
        include_archived: bool = False,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        return self._repo.list(include_archived=include_archived, tenant_id=tenant_id, created_by=created_by)

    def set_pinned(
        self,
        project_id: str,
        pinned: bool,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> None:
        self._repo.set_pinned(project_id, pinned, tenant_id=tenant_id, created_by=created_by)

    def set_archived(
        self,
        project_id: str,
        archived: bool,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> None:
        self._repo.set_archived(project_id, archived, tenant_id=tenant_id, created_by=created_by)

    def rename_analysis(
        self,
        project_id: str,
        name: str,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> None:
        self._repo.rename(project_id, name, tenant_id=tenant_id, created_by=created_by)

    def get_analysis(
        self,
        project_id: str,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        return self._repo.get(project_id, tenant_id=tenant_id, created_by=created_by)

    def update_analysis(
        self,
        project_id: str,
        *,
        tenant_id: Optional[str] = None,
        owner: Optional[str] = None,
        **changes: Any,
    ) -> None:
        project = self.get_analysis(project_id, tenant_id=tenant_id, created_by=owner)
        if project is None:
            return
        project.update(changes)
        project["id"] = project_id
        self.create_analysis(project, owner=owner, tenant_id=tenant_id)

    def delete_analysis(
        self,
        project_id: str,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> None:
        self._repo.delete(project_id, tenant_id=tenant_id, created_by=created_by)

    def clear_history(
        self,
        *,
        tenant_id: Optional[str] = None,
        created_by: Optional[str] = None,
    ) -> None:
        self._repo.clear(tenant_id=tenant_id, created_by=created_by)


__all__ = ["HistoryManager", "readable_project_name"]