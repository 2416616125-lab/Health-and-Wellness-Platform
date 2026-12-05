import re
import sqlite3
from contextlib import closing
from hashlib import scrypt
from hmac import compare_digest
from pathlib import Path
from secrets import token_bytes

from health_qa.domain.access import AccountsUnavailable, InternalAccount, Role


USERNAME = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}", re.ASCII)
SCHEMA = """CREATE TABLE IF NOT EXISTS internal_accounts (
    username TEXT PRIMARY KEY, role TEXT NOT NULL, salt BLOB NOT NULL, password_hash BLOB NOT NULL
)"""
DUMMY_SALT = token_bytes(16)
DUMMY_HASH = token_bytes(32)


# 用密码及随机盐生成 scrypt 摘要，返回存储和比较用的字节串。
def _password_hash(password: str, salt: bytes) -> bytes:
    return scrypt(password.encode(), salt=salt, n=2**15, r=8, p=3, maxmem=64 * 1024**2, dklen=32)


class InternalAccountStore:
    # 保存内部账号 SQLite 文件的路径。
    def __init__(self, path: Path):
        self.path = path.resolve()

    def remove_retired_consultants(self) -> None:
        if not self.path.is_file():
            return
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=2)) as connection, connection:
            connection.execute("DELETE FROM internal_accounts WHERE role = ?", ("consultant",))

    # 验证用户名和密码非空并存入加盐摘要及角色，成功无返回值。
    def add(self, username: str, password: str, role: Role) -> None:
        username = username.strip().lower()
        if not USERNAME.fullmatch(username) or not 12 <= len(password) <= 256:
            raise ValueError("账号须为 1 到 64 位英文字母、数字或 ._-，以字母或数字开头。密码须为 12 到 256 个字符。")
        salt = token_bytes(16)
        password_hash = _password_hash(password, salt)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(mode=0o600, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=2)) as connection, connection:
            connection.execute(SCHEMA)
            try:
                connection.execute("INSERT INTO internal_accounts VALUES (?, ?, ?, ?)",
                                   (username, role.value, salt, password_hash))
            except sqlite3.IntegrityError as error:
                raise ValueError("账号已存在。") from error

    # 核对账号记录和密码摘要，成功返回账号及角色，凭据无效返回 None。
    def authenticate(self, username: str, password: str) -> InternalAccount | None:
        username = username.strip().lower()
        try:
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=2)) as connection:
                row = connection.execute("""SELECT role, salt, password_hash FROM internal_accounts
                                         WHERE username = ? AND role IN (?, ?)""",
                                         (username, Role.ADMINISTRATOR, Role.MAINTAINER)).fetchone()
        except sqlite3.Error as error:
            raise AccountsUnavailable from error
        role, salt, expected = row if row is not None else (None, DUMMY_SALT, DUMMY_HASH)
        verified = compare_digest(_password_hash(password, salt), expected)
        if verified and role is not None:
            try:
                return InternalAccount(username, Role(role))
            except ValueError as error:
                raise AccountsUnavailable from error
        return None
