"""IBM watsonx.ai Granite integration package."""

from backend.integrations.watsonx.client import WatsonxGraniteClient
from backend.integrations.watsonx.config import WatsonxConfig

__all__ = ["WatsonxConfig", "WatsonxGraniteClient"]
