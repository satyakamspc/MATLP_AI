"""Granite model registry helpers without hardcoding obsolete endpoints or credentials."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GraniteModelSpec:
    """Metadata describing a Granite foundation model family."""

    model_id: str
    family: str
    max_context_tokens: int
    notes: str


class GraniteModelRegistry:
    """Maintains reference Granite specs while accepting any user-configured account model ID."""

    _REFERENCE_SPECS: dict[str, GraniteModelSpec] = {
        "ibm/granite-3-8b-instruct": GraniteModelSpec(
            model_id="ibm/granite-3-8b-instruct",
            family="granite-3",
            max_context_tokens=8192,
            notes="Verify availability in target IBM Cloud watsonx.ai region catalog.",
        ),
        "ibm/granite-3-2b-instruct": GraniteModelSpec(
            model_id="ibm/granite-3-2b-instruct",
            family="granite-3",
            max_context_tokens=8192,
            notes="Lightweight Granite instruction model; verify regional catalog availability.",
        ),
        "ibm/granite-3-3-8b-instruct": GraniteModelSpec(
            model_id="ibm/granite-3-3-8b-instruct",
            family="granite-3.3",
            max_context_tokens=131072,
            notes="Verify availability in target IBM Cloud watsonx.ai region catalog.",
        ),
    }

    @classmethod
    def describe(cls, model_id: str | None) -> GraniteModelSpec | None:
        if not model_id:
            return None
        if model_id in cls._REFERENCE_SPECS:
            return cls._REFERENCE_SPECS[model_id]
        return GraniteModelSpec(
            model_id=model_id,
            family="custom_configured",
            max_context_tokens=8192,
            notes="User-configured watsonx.ai model ID.",
        )

    @classmethod
    def list_reference_models(cls) -> list[GraniteModelSpec]:
        return list(cls._REFERENCE_SPECS.values())
