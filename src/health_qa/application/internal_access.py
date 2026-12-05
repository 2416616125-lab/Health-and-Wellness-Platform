from collections.abc import Callable
from dataclasses import dataclass, field
from hmac import compare_digest
from secrets import token_urlsafe
from threading import Lock
from time import monotonic

from health_qa.domain.access import InternalAccount, Role


SESSION_SECONDS = 8 * 60 * 60
LOGIN_WINDOW_SECONDS = 60
LOGIN_ATTEMPTS = 10


class LoginRateLimited(RuntimeError):
    pass


@dataclass(frozen=True)
class DemoAccount:
    account: InternalAccount
    label: str
    password: str = field(repr=False)


class InternalAccess:
    # 保存认证函数，按配置准备演示账号、登录会话和限流所需的状态。
    def __init__(self, authenticate: Callable[[str, str], InternalAccount | None], *, demo_enabled: bool = False):
        self._authenticate = authenticate
        labels = {Role.ADMINISTRATOR: "系统管理人员", Role.MAINTAINER: "系统维护人员"}
        self.demo_accounts = {
            f"demo-{role.value}": DemoAccount(InternalAccount(f"demo-{role.value}", role, demo=True), label, token_urlsafe(24))
            for role, label in labels.items()
        } if demo_enabled else {}
        self._sessions: dict[str, tuple[InternalAccount, float]] = {}
        self._attempts: dict[str, tuple[int, float]] = {}
        self._lock = Lock()

    # 验证账号密码并分配登录令牌，成功返回账号和令牌。认证失败返回 None，超限会抛异常。
    def sign_in(
        self, username: str, password: str, peer: str, previous: str, *, allow_demo: bool = False,
    ) -> tuple[InternalAccount, str] | None:
        with self._lock:
            now = monotonic()
            self._attempts = {key: item for key, item in self._attempts.items() if item[1] > now}
            count, until = self._attempts.get(peer, (0, now + LOGIN_WINDOW_SECONDS))
            if count >= LOGIN_ATTEMPTS:
                raise LoginRateLimited
            self._attempts[peer] = (count + 1, until)
        demo = self.demo_accounts.get(username.strip().lower())
        if demo is not None:
            account = demo.account if allow_demo and compare_digest(demo.password.encode(), password.encode()) else None
        else:
            account = self._authenticate(username, password)
        if account is None:
            return None
        token = token_urlsafe(32)
        with self._lock:
            now = monotonic()
            self._sessions = {key: value for key, value in self._sessions.items() if value[1] > now}
            self._sessions.pop(previous, None)
            self._sessions[token] = (account, now + SESSION_SECONDS)
        return account, token

    # 用会话令牌取账号。令牌未知或过期时返回 None。
    def account_for(self, token: str) -> InternalAccount | None:
        with self._lock:
            session = self._sessions.get(token)
            if session is not None and session[1] > monotonic():
                return session[0]
            self._sessions.pop(token, None)
            return None

    # 使指定令牌失效，无返回值。
    def sign_out(self, token: str) -> None:
        with self._lock:
            self._sessions.pop(token, None)
