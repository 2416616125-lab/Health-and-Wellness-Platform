from dataclasses import dataclass


@dataclass(frozen=True)
class CatalogDocument:
    filename: str
    title: str
    category: str = "未分类"
    source: str = ""
    enabled: bool = True
    revision: int = 0


class CatalogUnavailable(RuntimeError):
    pass


class CatalogConflict(RuntimeError):
    pass
