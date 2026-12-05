from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    neo4j_uri: str = "bolt://127.0.0.1:7687"
    neo4j_database: str = "test"
    neo4j_username: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("")
    neo4j_admin_username: str = ""
    neo4j_admin_password: SecretStr = SecretStr("")
    neo4j_admin_use_local_account: bool = False
    literature_model_path: Path = Path("models/bge-m3")
    literature_documents_path: Path = Path("data")
    literature_evaluation_path: Path = Path("tests/fixtures/literature_retrieval_eval.json")
    literature_database_path: Path = Path("storage/literature.db")
    literature_lexical_path: Path = Path("storage/literature_lexical.sqlite3")
    literature_reranker_path: Path = Path("models/bge-reranker-base")
    literature_prewarm_enabled: bool = False
    literature_dense_weight: float = Field(default=0.5, gt=0, allow_inf_nan=False)
    literature_lexical_weight: float = Field(default=0.5, gt=0, allow_inf_nan=False)
    literature_candidates_per_route: int = Field(default=20, ge=3, le=100)
    literature_rerank_pool: int = Field(default=12, ge=3, le=50)
    faq_database_path: Path = Path("storage/faq.sqlite3")
    document_catalog_path: Path = Path("storage/document_catalog.sqlite3")
    internal_accounts_path: Path = Path("storage/internal_accounts.sqlite3")
    consultation_database_path: Path = Path("storage/consultations.sqlite3")
    redis_url: SecretStr = SecretStr("redis://127.0.0.1:6379/0")
    redis_memory_prefix: str = Field(default="health-qa", pattern=r"^[a-zA-Z0-9:_-]{1,64}$")
    internal_demo_accounts_enabled: bool = False
    deepseek_api_key: SecretStr = SecretStr("")
    deepseek_api_key_source: Literal["environment", "dotenv"] = "environment"
    deepseek_trust_env: bool = True
    deepseek_model: str = "deepseek-flash"
    qa_agent_enabled: bool = True

    # 返回 Pydantic 的配置读取顺序，优先使用构造参数，再按项目设置选择 DeepSeek 密钥来源。
    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ):
        # 项目配置模式下读取 .env 的密钥。环境显式传空密钥时保留离线行为，返回空字典交给后续配置源。
        def project_deepseek_key():
            file_values = dotenv_settings()
            environment = env_settings()
            source = init_settings().get(
                "deepseek_api_key_source",
                environment.get("deepseek_api_key_source", file_values.get("deepseek_api_key_source")),
            )
            # An explicitly empty environment key still selects offline operation.
            if source == "dotenv" and environment.get("deepseek_api_key") != "":
                return {"deepseek_api_key": file_values.get("deepseek_api_key", "")}
            return {}

        return init_settings, project_deepseek_key, env_settings, dotenv_settings, file_secret_settings
