from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class GateConfig(BaseModel):
    """CI/CD regression gate thresholds."""

    max_regressions: int = 0
    min_pass_rate: float = 0.80
    max_score_drop: float = 0.05
    require_statistical_significance: bool = False
    min_pass_hat_k: float | None = None


class EconomyConfig(BaseModel):
    """Unit-economics parameters for caching, tiered escalation, and off-peak rates."""

    cache_enabled: bool = True
    borderline_low: float = 0.45
    borderline_high: float = 0.75
    confidence_threshold: float = 0.75
    use_logprobs: bool = True
    evidence_first: bool = True
    simulated_annotators_n: int = 0
    enable_poll_jury: bool = False
    symmetric_pairwise: bool = False
    adaptive_trials: bool = False
    target_reliability: float = 0.999
    grounding_backend: str = "auto"
    grounding_model: str = "cross-encoder/nli-deberta-v3-small"
    grounding_low_threshold: float = 0.35
    grounding_high_threshold: float = 0.75
    offpeak_rate_multiplier: float = 0.5
    offpeak_start_utc: str = "16:30"
    offpeak_end_utc: str = "00:30"
    force_offpeak: bool | None = None


class ProviderConfig(BaseModel):
    """Default provider endpoints and HTTP client settings."""

    default_model: str = "mock://support-agent-v1"
    judge_fast_model: str = "mock://judge-fast"
    judge_heavy_model: str = "mock://judge-heavy"
    judge_reasoning_model: str | None = None
    judge_poll_models: list[str] = Field(default_factory=list)
    timeout_seconds: float = 60.0
    max_retries: int = 3
    openai_base_url: str = "https://api.openai.com/v1"
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    ollama_base_url: str = "http://localhost:11434/v1"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"


class ComplianceConfig(BaseModel):
    """Compliance vault, attestation signing, and calibration drift monitoring."""

    signing_algorithm: str = "hmac-sha256"
    key_id: str = "kalpa-org-default"
    max_sensitivity_drop: float = 0.05
    max_specificity_drop: float = 0.05


class KalpaConfig(BaseModel):
    """Top-level configuration resolved from defaults, kalpa.toml, and environment variables."""

    db_path: Path = Path(".kalpa/state.db")
    max_concurrency: int = 8
    default_baseline: str = "main"
    providers: ProviderConfig = Field(default_factory=ProviderConfig)
    economy: EconomyConfig = Field(default_factory=EconomyConfig)
    gate: GateConfig = Field(default_factory=GateConfig)
    compliance: ComplianceConfig = Field(default_factory=ComplianceConfig)


DEFAULT_TOML_TEMPLATE = """# Kalpa configuration (optional — zero-config defaults work out of the box)
db_path = ".kalpa/state.db"
max_concurrency = 8
default_baseline = "main"

[providers]
default_model = "mock://support-agent-v1"
judge_fast_model = "mock://judge-fast"
judge_heavy_model = "mock://judge-heavy"
# judge_reasoning_model = "deepseek/deepseek-reasoner"
# judge_poll_models = ["mock://judge-fast", "mock://judge-alt", "mock://judge-heavy"]
timeout_seconds = 60.0
max_retries = 3

[economy]
cache_enabled = true
borderline_low = 0.45
borderline_high = 0.75
confidence_threshold = 0.75
use_logprobs = true
evidence_first = true
simulated_annotators_n = 0
enable_poll_jury = false
symmetric_pairwise = false
adaptive_trials = false
target_reliability = 0.999
offpeak_rate_multiplier = 0.5
offpeak_start_utc = "16:30"
offpeak_end_utc = "00:30"

[gate]
max_regressions = 0
min_pass_rate = 0.80
max_score_drop = 0.05
require_statistical_significance = false
"""


def _parse_bool_env(val: str | None) -> bool | None:
    if val is None:
        return None
    normalized = val.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return None


def load_dotenv_if_present(
    project_root: Path | None = None,
    dotenv_path: Path | None = None,
) -> Path | None:
    """Load key=value pairs from a local .env file without overriding existing env vars."""
    root = project_root or Path.cwd()
    env_file = dotenv_path or (root / ".env")
    if not env_file.is_file():
        return None

    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        val = raw_val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].strip()
        if not val:
            continue
        os.environ.setdefault(key, val)

    return env_file


def load_config(project_root: Path | None = None, config_path: Path | None = None) -> KalpaConfig:
    """Load kalpa configuration from kalpa.toml (if present) and environment overrides."""
    root = project_root or Path.cwd()
    load_dotenv_if_present(project_root=root)
    toml_file = config_path or (root / "kalpa.toml")

    raw_data: dict[str, Any] = {}
    if toml_file.exists():
        with toml_file.open("rb") as fh:
            raw_data = tomllib.load(fh)

    config = KalpaConfig.model_validate(raw_data)

    # Resolve relative db_path against project_root when explicitly provided
    if not config.db_path.is_absolute():
        config.db_path = root / config.db_path

    # Environment variable overrides
    if env_db := os.getenv("KALPA_DB_PATH"):
        config.db_path = Path(env_db)
    if env_model := os.getenv("KALPA_MODEL"):
        config.providers.default_model = env_model
    if env_fast := os.getenv("KALPA_JUDGE_FAST_MODEL"):
        config.providers.judge_fast_model = env_fast
    if env_heavy := os.getenv("KALPA_JUDGE_HEAVY_MODEL"):
        config.providers.judge_heavy_model = env_heavy
    if (env_offpeak := _parse_bool_env(os.getenv("KALPA_OFFPEAK"))) is not None:
        config.economy.force_offpeak = env_offpeak
    if (env_cache := _parse_bool_env(os.getenv("KALPA_CACHE"))) is not None:
        config.economy.cache_enabled = env_cache

    return config
