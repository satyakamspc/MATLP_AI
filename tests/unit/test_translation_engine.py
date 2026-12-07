"""Unit tests for Module 4 watsonx.ai client, math protection, prompt, validator, and cache."""

from typing import Any
from unittest.mock import MagicMock

import pytest

from backend.core.config import Settings
from backend.integrations.watsonx.client import WatsonxGraniteClient
from backend.integrations.watsonx.config import WatsonxConfig
from backend.integrations.watsonx.exceptions import (
    WatsonxAuthenticationError,
    WatsonxConfigurationError,
    WatsonxConnectionError,
    WatsonxModelUnavailableError,
    WatsonxPermissionError,
    WatsonxRateLimitError,
    WatsonxResponseError,
    WatsonxServerError,
    WatsonxTimeoutError,
)
from backend.schemas.glossary import GlossaryEntry
from backend.schemas.translation import TranslationPreferences
from backend.services.translation.cache import TranslationCache
from backend.services.translation.context_builder import TranslationContext
from backend.services.translation.math_protector import ProtectedSpanManager
from backend.services.translation.prompt_builder import TranslationPromptBuilder
from backend.services.translation.validator import TranslationValidator
from backend.storage.local import LocalFilesystemStorage


def test_watsonx_client_rejects_missing_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "IBM_CLOUD_API_KEY",
        "WATSONX_API_KEY",
        "MATLP_IBM_CLOUD_API_KEY",
        "WATSONX_PROJECT_ID",
        "MATLP_WATSONX_PROJECT_ID",
        "WATSONX_URL",
        "MATLP_WATSONX_URL",
        "WATSONX_MODEL_ID",
        "MATLP_WATSONX_MODEL_ID",
    ):
        monkeypatch.delenv(var, raising=False)
    cfg = WatsonxConfig.from_settings(Settings(_env_file=None))
    client = WatsonxGraniteClient(cfg)
    assert client.is_configured() is False
    with pytest.raises(WatsonxConfigurationError) as exc_info:
        client.generate("Translate hello")
    assert "IBM_CLOUD_API_KEY" in exc_info.value.details["missing_fields"]


def test_watsonx_client_retries_rate_limit_and_validates_chat_response(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    monkeypatch.setattr("time.sleep", lambda _: None)
    from pydantic import SecretStr

    cfg = WatsonxConfig(
        api_key=SecretStr("dummy-test-key"),
        project_id="proj-123",
        url="https://us-south.ml.cloud.ibm.com",
        model_id="ibm/granite-4-h-small",
        max_retries=1,
        retry_backoff_seconds=0.1,
    )
    client = WatsonxGraniteClient(cfg)
    fake_model = MagicMock()
    realistic_chat_response = {
        "id": "chatcmpl-test-001",
        "object": "chat.completion",
        "model_id": "ibm/granite-4-h-small",
        "model": "ibm/granite-4-h-small",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": '{"translated_text": "नमस्ते"}'},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 22, "completion_tokens": 9, "total_tokens": 31},
    }
    fake_model.chat.side_effect = [
        RuntimeError("429 Too Many Requests rate limit"),
        realistic_chat_response,
    ]
    client._model_instance = fake_model

    with caplog.at_level(logging.INFO, logger="backend.integrations.watsonx.client"):
        res = client.generate_with_metadata(
            "Sensitive prompt text should never be logged",
            parameters={"max_new_tokens": 128, "stop_sequences": ["END", ""], "decoding_method": "greedy"},
        )
    assert res.text == '{"translated_text": "नमस्ते"}'
    assert res.model_id == "ibm/granite-4-h-small"
    assert res.token_usage["input_token_count"] == 22
    assert res.token_usage["generated_token_count"] == 9
    assert res.token_usage["finish_reason"] == "stop"
    assert fake_model.chat.call_count == 2
    sent_params = fake_model.chat.call_args_list[0].kwargs["params"]
    assert sent_params["max_tokens"] == 128
    assert sent_params["stop"] == ["END"]
    assert "decoding_method" not in sent_params
    assert "Sensitive prompt text" not in caplog.text
    assert "dummy-test-key" not in caplog.text

    # Handles list of content blocks in chat message
    fake_model.chat.reset_mock()
    fake_model.chat.side_effect = [
        {
            "model_id": "ibm/granite-4-h-small",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "Part one"},
                            {"type": "text", "text": "Part two"},
                        ],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
        }
    ]
    block_res = client.generate_with_metadata("prompt")
    assert block_res.text == "Part one\nPart two"

    # Empty chat content raises diagnostic WatsonxResponseError immediately with 0 retries
    fake_model.chat.reset_mock()
    fake_model.chat.side_effect = [
        {
            "model_id": "ibm/granite-4-h-small",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "   "}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10},
        },
        realistic_chat_response,
    ]
    with pytest.raises(WatsonxResponseError) as exc_empty:
        client.generate_with_metadata("prompt")
    assert "empty content" in exc_empty.value.message.lower()
    assert exc_empty.value.details["finish_reason"] == "stop"
    assert fake_model.chat.call_count == 1  # Never retried deterministic empty response

    # Missing choices raises WatsonxResponseError with 0 retries
    fake_model.chat.reset_mock()
    fake_model.chat.side_effect = [{"model_id": "ibm/granite-4-h-small", "choices": []}]
    with pytest.raises(WatsonxResponseError):
        client.generate_with_metadata("prompt")
    assert fake_model.chat.call_count == 1

    # Permanent non-retryable or exhausted rate limit raises typed error
    fake_model.chat.side_effect = RuntimeError("429 rate limit exceeded")
    with pytest.raises(WatsonxRateLimitError):
        client.generate_with_metadata("prompt")


def test_watsonx_client_classifies_auth_permission_model_quota_and_network_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic import SecretStr

    cfg = WatsonxConfig(
        api_key=SecretStr("super-secret-ibm-api-key"),
        project_id="proj-123",
        url="https://us-south.ml.cloud.ibm.com",
        model_id="ibm/granite-3-8b-instruct",
        max_retries=0,
        retry_backoff_seconds=0.01,
    )
    client = WatsonxGraniteClient(cfg)

    # Errors raised inside _get_or_create_model (e.g., SDK ModelInference init) are classified, never raw 500
    def _boom_403(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(
            "Status code: 403, body: no_associated_service_instance_error: project is not associated with WML "
            "api_key=super-secret-ibm-api-key"
        )

    monkeypatch.setattr(client, "_get_or_create_model", _boom_403)
    with pytest.raises(WatsonxPermissionError) as exc_403:
        client.generate_with_metadata("hi")
    assert exc_403.value.code == "watsonx_permission_denied"
    assert exc_403.value.status_code == 403
    assert "super-secret-ibm-api-key" not in exc_403.value.message

    def _boom_401(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("401 invalid_apikey BXNIM0415E authentication failed")

    monkeypatch.setattr(client, "_get_or_create_model", _boom_401)
    with pytest.raises(WatsonxAuthenticationError) as exc_401:
        client.generate_with_metadata("hi")
    assert exc_401.value.code == "watsonx_auth_failed"

    def _boom_404(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("404 model_not_supported: model ibm/granite-3-8b-instruct is withdrawn")

    monkeypatch.setattr(client, "_get_or_create_model", _boom_404)
    with pytest.raises(WatsonxModelUnavailableError) as exc_404:
        client.generate_with_metadata("hi")
    assert exc_404.value.code == "watsonx_model_unavailable"

    def _boom_quota(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("token_quota exceeded on free tier")

    monkeypatch.setattr(client, "_get_or_create_model", _boom_quota)
    with pytest.raises(WatsonxRateLimitError):
        client.generate_with_metadata("hi")

    def _boom_net(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("DNS name resolution failed for us-south.ml.cloud.ibm.com")

    monkeypatch.setattr(client, "_get_or_create_model", _boom_net)
    with pytest.raises(WatsonxConnectionError):
        client.generate_with_metadata("hi")

    import httpx

    def _boom_connect_timeout(*args: Any, **kwargs: Any) -> Any:
        raise httpx.ConnectTimeout("connect timed out")

    monkeypatch.setattr(client, "_get_or_create_model", _boom_connect_timeout)
    with pytest.raises(WatsonxTimeoutError) as exc_ct:
        client.generate_with_metadata("hi")
    assert exc_ct.value.details["timeout_type"] == "connect_timeout"

    def _boom_read_timeout(*args: Any, **kwargs: Any) -> Any:
        raise httpx.ReadTimeout("read timed out")

    monkeypatch.setattr(client, "_get_or_create_model", _boom_read_timeout)
    with pytest.raises(WatsonxTimeoutError) as exc_rt:
        client.generate_with_metadata("hi")
    assert exc_rt.value.details["timeout_type"] == "read_timeout"

    def _boom_503(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Status code: 503 Service Unavailable")

    monkeypatch.setattr(client, "_get_or_create_model", _boom_503)
    with pytest.raises(WatsonxServerError) as exc_503:
        client.generate_with_metadata("hi")
    assert exc_503.value.details["http_status"] == 503

    http_cfg = client._build_http_config()
    assert http_cfg.timeout.connect == 10.0
    assert http_cfg.timeout.read == 45.0


def test_math_protector_preserves_equations_chem_units_and_citations() -> None:
    mgr = ProtectedSpanManager()
    text = "Using H2SO4 at 25.5 °C, compute $E = mc^2$ and `grad(x)` [1]."
    protected = mgr.protect(text)

    assert "H2SO4" not in protected.masked_text
    assert "$E = mc^2$" not in protected.masked_text
    assert "`grad(x)`" not in protected.masked_text
    assert "[1]" not in protected.masked_text
    assert "[[CHEM_0]]" in protected.masked_text

    restored, missing = mgr.restore(protected.masked_text, protected.segments)
    assert missing == []
    assert restored == text


def test_prompt_builder_and_translation_validator() -> None:
    entry = GlossaryEntry(
        glossary_entry_id="glo_1",
        term="entropy",
        source_language="en",
        target_language="hi",
        translated_term="एन्ट्रॉपी",
        preferred_translation="एन्ट्रॉपी",
        subject="physics",
        definition="Measure of disorder",
    )
    ctx = TranslationContext(
        document_title="Thermodynamics",
        subject="physics",
        chapter_or_section="1. Second Law",
        previous_paragraph="Heat flows spontaneously from hot to cold.",
        current_text="Entropy increases in isolated systems.",
        following_paragraph="Equilibrium corresponds to maximum entropy.",
        glossary_entries=[entry],
        glossary_version="v_1_abc",
        related_equations=["dS >= dQ / T"],
    )
    prompt = TranslationPromptBuilder().build_prompt(
        protected_text=ctx.current_text,
        source_language="en",
        target_language="hi",
        context=ctx,
    )
    assert "Thermodynamics" in prompt
    assert "एन्ट्रॉपी" in prompt
    assert "dS >= dQ / T" in prompt

    validator = TranslationValidator()
    # Missing placeholder & missing glossary term triggers needs_review
    txt, ok, parse_issues = validator.extract_translated_text('{"translated_text": "एन्ट्रॉपी बढ़ता है"}')
    assert ok is True
    report = validator.validate(
        source_text="Entropy increases in isolated systems.",
        translated_text=txt,
        source_language="en",
        target_language="hi",
        structured_ok=ok,
        parse_issues=parse_issues,
        missing_placeholders=["[[MATH_0]]"],
        glossary_entries=[entry],
    )
    assert report.needs_review is True
    assert any("missing_protected_placeholders" in i for i in report.issues)

    # Unexpected Latin output for Hindi triggers review
    report_latin = validator.validate(
        source_text="Entropy increases in every isolated thermodynamic system over time.",
        translated_text="Entropy grows in isolated thermodynamic systems continuously.",
        source_language="en",
        target_language="hi",
        structured_ok=True,
        parse_issues=[],
        missing_placeholders=[],
        glossary_entries=[entry],
    )
    assert report_latin.needs_review is True
    assert "unexpected_latin_script_for_non_latin_target" in report_latin.issues


def test_translation_cache_invalidation_and_user_isolation(tmp_storage: LocalFilesystemStorage) -> None:
    cache = TranslationCache(storage=tmp_storage)
    prefs = TranslationPreferences()

    k1 = cache.build_key(
        owner_id="alice",
        source_text="Entropy increases.",
        source_language="en",
        target_language="hi",
        context_digest="ctx1",
        glossary_version="v1",
        model_id="granite",
        prompt_version="p1",
        preferences=prefs,
    )
    k_bob = cache.build_key(
        owner_id="bob",
        source_text="Entropy increases.",
        source_language="en",
        target_language="hi",
        context_digest="ctx1",
        glossary_version="v1",
        model_id="granite",
        prompt_version="p1",
        preferences=prefs,
    )
    k_new_glossary = cache.build_key(
        owner_id="alice",
        source_text="Entropy increases.",
        source_language="en",
        target_language="hi",
        context_digest="ctx1",
        glossary_version="v2",
        model_id="granite",
        prompt_version="p1",
        preferences=prefs,
    )
    assert k1 != k_bob
    assert k1 != k_new_glossary

    # Disallowed cache when privacy unsafe
    cache.put(
        k1,
        translated_content="should not store",
        model_id="granite",
        prompt_version="p1",
        glossary_version="v1",
        token_usage={},
        allow_cache=False,
    )
    assert cache.get(k1) is None

    cache.put(
        k1,
        translated_content="एन्ट्रॉपी बढ़ती है।",
        model_id="granite",
        prompt_version="p1",
        glossary_version="v1",
        token_usage={"input_token_count": 12},
        allow_cache=True,
    )
    assert cache.get(k1) is not None
    assert cache.get(k_bob) is None
    assert cache.get(k_new_glossary) is None
