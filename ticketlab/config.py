from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Reads ANTHROPIC_API_KEY, LLM_MODEL, ... from the environment, then from .env."""
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: SecretStr          # required: no default, so a missing key fails at startup
    llm_model: str = "claude-haiku-5-5"
    max_concurrency: int = 5
    timeout_s: float = 60.0
    max_retries: int = 3
    llm_fallbacks: bool = False           # Haiku has no fallback model; set LLM_FALLBACKS=true with Opus
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
