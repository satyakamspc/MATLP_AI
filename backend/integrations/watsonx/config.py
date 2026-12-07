"""Configuration validation for IBM watsonx.ai Granite inference."""

from dataclasses import dataclass

from pydantic import SecretStr

from backend.core.config import Settings


@dataclass(frozen=True)
class WatsonxConfig:
    """Validated runtime configuration for IBM watsonx.ai."""

    api_key: SecretStr | None
    project_id: str | None
    url: str | None
    model_id: str | None
    timeout_seconds: float = 45.0
    max_retries: int = 2
    retry_backoff_seconds: float = 1.0

    @classmethod
    def from_settings(cls, settings: Settings) -> "WatsonxConfig":
        return cls(
            api_key=settings.ibm_cloud_api_key,
            project_id=(settings.watsonx_project_id or "").strip() or None,
            url=(settings.watsonx_url or "").strip() or None,
            model_id=(settings.watsonx_model_id or "").strip() or None,
            timeout_seconds=settings.watsonx_timeout_seconds,
            max_retries=settings.watsonx_max_retries,
            retry_backoff_seconds=settings.watsonx_retry_backoff_seconds,
        )

    def missing_fields(self) -> list[str]:
        """Return names of any missing required IBM watsonx.ai environment variables."""
        missing: list[str] = []
        if not self.api_key or not self.api_key.get_secret_value().strip():
            missing.append("IBM_CLOUD_API_KEY")
        if not self.project_id:
            missing.append("WATSONX_PROJECT_ID")
        if not self.url:
            missing.append("WATSONX_URL")
        if not self.model_id:
            missing.append("WATSONX_MODEL_ID")
        return missing

    def is_configured(self) -> bool:
        """Return True only when all required IBM credentials and endpoint settings exist."""
        return len(self.missing_fields()) == 0

    def masked_summary(self) -> dict[str, str | bool | None]:
        """Return safe diagnostic metadata without ever exposing secrets."""
        return {
            "configured": self.is_configured(),
            "missing_fields": ",".join(self.missing_fields()) or None,
            "url": self.url,
            "model_id": self.model_id,
            "has_project_id": bool(self.project_id),
            "has_api_key": bool(self.api_key and self.api_key.get_secret_value().strip()),
        }
