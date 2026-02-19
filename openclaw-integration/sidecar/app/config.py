from typing import Optional

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    service_name: str = "instinct8-sidecar"
    version: str = "0.1.0"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8765
    anthropic_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    available_strategies: tuple[str, ...] = ("selective-salience", "protected-core")
    available_backends: tuple[str, ...] = ("anthropic", "openai")
    
    # Strategy H configuration
    similarity_threshold: float = 0.85
    keep_recent_turns: int = 3
    strategy_h_timeout: float = 15.0
    anthropic_extraction_model: str = "claude-opus-4-20250514"
    anthropic_compression_model: str = "claude-haiku-3-20250314"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        return value.upper()

    @field_validator("port")
    @classmethod
    def validate_port(cls, value: int) -> int:
        if value < 1 or value > 65535:
            raise ValueError("port must be between 1 and 65535")
        return value

    def backend_status(self) -> dict[str, dict[str, bool]]:
        return {
            "anthropic": {"configured": bool(self.anthropic_api_key)},
            "openai": {"configured": bool(self.openai_api_key)},
        }


settings = Settings()
