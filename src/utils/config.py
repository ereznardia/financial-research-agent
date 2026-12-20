"""Settings, read from environment variables (and .env)."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from utils.chunker import DEFAULT_MAX_TOKENS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = PROJECT_ROOT / "prompts"

# The same document on sec.gov, so a citation link opens for any reader.
FILING_URL = ("https://www.sec.gov/Archives/edgar/data/0000320193/"
              "000032019326000026/aapl-20260926.htm")


class ConfigError(Exception):
    """A setting is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = ""
    tavily_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    fallback_model: str = "gemini-3.5-flash-lite"   # used when the main model is overloaded
    embedding_provider: str = "gemini"       # "gemini" or "local"
    embedding_model: str = "gemini-embedding-2"
    filing_path: Path = PROJECT_ROOT / "data" / "apple_10k_2026.htm"
    index_dir: Path = PROJECT_ROOT / ".index"
    chunk_max_tokens: int = DEFAULT_MAX_TOKENS
    max_steps: int = 8

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(PROJECT_ROOT / ".env")
        env = {k: v.strip() for k, v in os.environ.items() if v.strip()}
        provider = env.get("EMBEDDING_PROVIDER", cls.embedding_provider).lower()
        if provider not in ("gemini", "local"):
            raise ConfigError(f'EMBEDDING_PROVIDER must be "gemini" or "local", not "{provider}"')
        try:
            chunk_max_tokens = int(env.get("CHUNK_MAX_TOKENS", cls.chunk_max_tokens))
            max_steps = int(env.get("MAX_AGENT_STEPS", cls.max_steps))
        except ValueError as error:
            raise ConfigError("CHUNK_MAX_TOKENS and MAX_AGENT_STEPS must be whole numbers") from error
        if chunk_max_tokens < 50 or max_steps < 1:
            raise ConfigError("CHUNK_MAX_TOKENS must be at least 50 and MAX_AGENT_STEPS at least 1")
        return cls(
            gemini_api_key=env.get("GEMINI_API_KEY", ""),
            tavily_api_key=env.get("TAVILY_API_KEY", ""),
            gemini_model=env.get("GEMINI_MODEL", cls.gemini_model),
            fallback_model=env.get("GEMINI_FALLBACK_MODEL", cls.fallback_model),
            embedding_provider=provider,
            embedding_model=env.get("EMBEDDING_MODEL", cls.embedding_model),
            chunk_max_tokens=chunk_max_tokens,
            max_steps=max_steps,
        )
