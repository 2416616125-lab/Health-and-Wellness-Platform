from collections.abc import Callable
from uuid import UUID

from pydantic import TypeAdapter, ValidationError
from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import RedisError, WatchError
from redis.retry import Retry

from health_qa.application.consultation_memory import IDLE_SECONDS, ConsultationMemoryUnavailable, Session


SESSION_JSON = TypeAdapter(Session)


class RedisConsultationMemoryStore:
    # 根据地址配置 Redis 客户端、业务键前缀和短期记忆空闲期限。
    def __init__(self, url: str, prefix: str, *, idle_seconds: int = IDLE_SECONDS):
        self._client = Redis.from_url(
            url, socket_connect_timeout=0.5, socket_timeout=0.5, retry=Retry(NoBackoff(), 0),
        )
        self._prefix = prefix
        self._idle_seconds = idle_seconds

    # 将会话 UUID 加上项目命名空间及版本，返回实际 Redis 键。
    def _key(self, session_id: UUID) -> str:
        return f"{self._prefix}:consultation:v1:{session_id}"

    # 监视会话键后执行更新回调，返回写入状态或 None；并发写入时重新尝试。
    def update(self, session_id: UUID, change: Callable[[Session | None], Session | None]) -> Session | None:
        key = self._key(session_id)
        for _ in range(8):
            try:
                with self._client.pipeline() as transaction:
                    # WATCH 到提交之间如果其他请求改了这条记忆，事务会冲突，外层会重新读取。
                    transaction.watch(key)
                    raw = transaction.get(key)
                    session = SESSION_JSON.validate_json(raw) if raw is not None else None
                    updated = change(session)
                    if updated is None:
                        return None
                    transaction.multi()
                    # ex 是从本次保存开始计算的空闲期限，影响短期记忆在 Redis 里的保留时间。
                    transaction.set(key, SESSION_JSON.dump_json(updated), ex=self._idle_seconds)
                    transaction.execute()
                    return updated
            except WatchError:
                continue
            except (RedisError, ValidationError) as error:
                raise ConsultationMemoryUnavailable from error
        raise ConsultationMemoryUnavailable

    # 删除指定会话的 Redis 键。连接失败时抛出记忆不可用异常。
    def discard(self, session_id: UUID) -> None:
        try:
            self._client.delete(self._key(session_id))
        except RedisError as error:
            raise ConsultationMemoryUnavailable from error

    # 向 Redis 发送探测，返回 ready 或 unavailable。
    @property
    def health_status(self) -> str:
        try:
            self._client.ping()
        except RedisError:
            return "unavailable"
        return "ready"

    # 释放 Redis 客户端连接，无返回值。
    def close(self) -> None:
        self._client.close()
