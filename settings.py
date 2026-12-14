import os
from typing import Mapping

from pydantic import BaseModel, Field, field_validator, model_validator

DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 120
MIN_CHUNK_SIZE = 100
MAX_CHUNK_SIZE = 4000
MIN_CHUNK_OVERLAP = 0

DEFAULT_MODEL = "openrouter/free"
DEFAULT_DISTANCE_THRESHOLD = 1.80
DEFAULT_CONFIDENCE_THRESHOLD = 70


class ChunkingConfigError(ValueError):
    """Raised when chunk_size or chunk_overlap settings are invalid."""


class ChunkingSettings(BaseModel):
    """Validated chunking configuration with enterprise-safe defaults (900 / 120)."""

    chunk_size: int = Field(default=DEFAULT_CHUNK_SIZE)
    chunk_overlap: int = Field(default=DEFAULT_CHUNK_OVERLAP)

    @field_validator("chunk_size", "chunk_overlap", mode="before")
    @classmethod
    def _parse_strict_int(cls, v):
        if isinstance(v, bool):
            raise ValueError("must be an integer, not a boolean")
        if isinstance(v, float):
            raise ValueError("must be a whole integer, not a float")
        if isinstance(v, str):
            stripped = v.strip()
            if not stripped:
                raise ValueError("must be a non-empty integer")
            try:
                return int(stripped)
            except ValueError as exc:
                raise ValueError("must be a valid integer") from exc
        if not isinstance(v, int):
            raise ValueError("must be a valid integer")
        return v

    @model_validator(mode="after")
    def _validate_bounds(self):
        if self.chunk_size < MIN_CHUNK_SIZE or self.chunk_size > MAX_CHUNK_SIZE:
            raise ValueError(
                f"chunk_size must be between {MIN_CHUNK_SIZE} and {MAX_CHUNK_SIZE} (got {self.chunk_size})."
            )
        if self.chunk_overlap < MIN_CHUNK_OVERLAP:
            raise ValueError(
                f"chunk_overlap must be >= {MIN_CHUNK_OVERLAP} (got {self.chunk_overlap})."
            )
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be strictly less than chunk_size ({self.chunk_size})."
            )
        return self


class AppSettings(BaseModel):
    """Application settings loaded from environment/secrets with validated defaults."""

    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    model_name: str = DEFAULT_MODEL
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD
    confidence_threshold: int = DEFAULT_CONFIDENCE_THRESHOLD
    config_warnings: list[str] = Field(default_factory=list)


def _read_setting_value(key: str, env: Mapping[str, str] | None = None) -> str | None:
    """Read a non-secret configuration value from env override, os.environ, or st.secrets."""
    if env is not None:
        val = env.get(key)
        return None if val is None or str(val).strip() == "" else str(val).strip()

    val = os.getenv(key)
    if val is not None and val.strip() != "":
        return val.strip()

    try:
        import streamlit as st
        sec_val = st.secrets.get(key)
        if sec_val is not None and str(sec_val).strip() != "":
            return str(sec_val).strip()
    except Exception:
        pass
    return None


def resolve_chunking_settings(
    chunk_size: int | str | None = None,
    chunk_overlap: int | str | None = None,
    env: Mapping[str, str] | None = None,
    fallback_on_invalid: bool = False,
) -> tuple[int, int, list[str]]:
    """
    Resolve (chunk_size, chunk_overlap, warnings) with defaults 900 / 120.

    Precedence:
      1. Explicit function arguments (when not None / empty string)
      2. Environment / Streamlit secrets (`CHUNK_SIZE`, `CHUNK_OVERLAP`)
      3. Built-in defaults (`900`, `120`)

    Partial override rule:
      - If `chunk_size` is validly set below `DEFAULT_CHUNK_OVERLAP` (e.g. `100`) and
        `chunk_overlap` was NOT explicitly provided, the default overlap is clamped to
        `chunk_size - 1` with a warning so valid small sizes work cleanly.
      - If `chunk_overlap` IS explicitly provided and `>= chunk_size`, it is rejected
        with `ChunkingConfigError` (or falls back to 900/120 when `fallback_on_invalid=True`).
    """
    warnings: list[str] = []

    raw_size = chunk_size
    if isinstance(raw_size, str) and raw_size.strip() == "":
        raw_size = None
    if raw_size is None:
        raw_size = _read_setting_value("CHUNK_SIZE", env=env)

    raw_overlap = chunk_overlap
    if isinstance(raw_overlap, str) and raw_overlap.strip() == "":
        raw_overlap = None
    if raw_overlap is None:
        raw_overlap = _read_setting_value("CHUNK_OVERLAP", env=env)

    overlap_explicitly_set = raw_overlap is not None

    candidate_size = DEFAULT_CHUNK_SIZE if raw_size is None else raw_size
    candidate_overlap = DEFAULT_CHUNK_OVERLAP if raw_overlap is None else raw_overlap

    # Handle valid partial override where chunk_size < 120 and overlap was omitted
    if not overlap_explicitly_set:
        try:
            probe_size = ChunkingSettings._parse_strict_int(candidate_size)
            if MIN_CHUNK_SIZE <= probe_size <= MAX_CHUNK_SIZE and candidate_overlap >= probe_size:
                clamped = max(0, probe_size - 1)
                warnings.append(
                    f"Default CHUNK_OVERLAP ({DEFAULT_CHUNK_OVERLAP}) exceeded partial CHUNK_SIZE ({probe_size}); "
                    f"clamped overlap to {clamped}."
                )
                candidate_overlap = clamped
        except ValueError:
            pass

    try:
        validated = ChunkingSettings(
            chunk_size=candidate_size,
            chunk_overlap=candidate_overlap,
        )
        return validated.chunk_size, validated.chunk_overlap, warnings
    except Exception as exc:
        safe_msg = (
            f"Invalid chunking configuration (expected {MIN_CHUNK_SIZE}<=CHUNK_SIZE<={MAX_CHUNK_SIZE} "
            f"and {MIN_CHUNK_OVERLAP}<=CHUNK_OVERLAP<CHUNK_SIZE): {exc}"
        )
        if fallback_on_invalid:
            warnings.append(
                f"{safe_msg} Falling back to defaults ({DEFAULT_CHUNK_SIZE}/{DEFAULT_CHUNK_OVERLAP})."
            )
            return DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP, warnings
        raise ChunkingConfigError(safe_msg) from exc


def load_settings(
    env: Mapping[str, str] | None = None,
    fallback_on_invalid: bool = False,
) -> AppSettings:
    """Load validated application settings (defaults: chunk_size=900, chunk_overlap=120)."""
    size, overlap, warnings = resolve_chunking_settings(
        env=env,
        fallback_on_invalid=fallback_on_invalid,
    )
    model_name = _read_setting_value("DEFAULT_MODEL", env=env) or DEFAULT_MODEL
    return AppSettings(
        chunk_size=size,
        chunk_overlap=overlap,
        model_name=model_name,
        distance_threshold=DEFAULT_DISTANCE_THRESHOLD,
        confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        config_warnings=warnings,
    )
