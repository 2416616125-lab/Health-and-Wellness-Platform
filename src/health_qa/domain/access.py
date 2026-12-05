from dataclasses import dataclass
from enum import StrEnum


class Role(StrEnum):
    ADMINISTRATOR = "administrator"
    MAINTAINER = "maintainer"


@dataclass(frozen=True)
class InternalAccount:
    username: str
    role: Role
    demo: bool = False


class AccountsUnavailable(RuntimeError):
    pass
