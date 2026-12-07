"""Language capability registry distinguishing configured languages from live-evaluated support."""

from backend.core.exceptions import ValidationError
from backend.schemas.translation import LanguageCapability

_LANGUAGE_CATALOG: tuple[LanguageCapability, ...] = (
    LanguageCapability(
        code="en",
        name="English",
        native_name="English",
        script="Latin",
        model_support_status="requires_evaluation",
        ocr_support_status="tesseract_pack_eng",
        translation_evaluation_status="pending_live_evaluation",
        known_limitations=["Source/pivot academic language; live Granite evaluation pending credentials."],
    ),
    LanguageCapability(
        code="hi",
        name="Hindi",
        native_name="हिन्दी",
        script="Devanagari",
        model_support_status="requires_evaluation",
        ocr_support_status="tesseract_pack_hin",
        translation_evaluation_status="pending_live_evaluation",
        known_limitations=["Verify Granite model multilingual quality and regional technical terminology."],
    ),
    LanguageCapability(
        code="or",
        name="Odia",
        native_name="ଓଡ଼ିଆ",
        script="Odia",
        model_support_status="requires_evaluation",
        ocr_support_status="tesseract_pack_ori",
        translation_evaluation_status="pending_live_evaluation",
        known_limitations=["Low-resource script; evaluate Granite output fidelity carefully via glossary."],
    ),
    LanguageCapability(
        code="bn",
        name="Bengali",
        native_name="বাংলা",
        script="Bengali",
        model_support_status="requires_evaluation",
        ocr_support_status="tesseract_pack_ben",
        translation_evaluation_status="pending_live_evaluation",
        known_limitations=["Verify Granite script consistency on live model."],
    ),
    LanguageCapability(
        code="as",
        name="Assamese",
        native_name="অসমীয়া",
        script="Bengali-Assamese",
        model_support_status="requires_evaluation",
        ocr_support_status="tesseract_pack_asm",
        translation_evaluation_status="pending_live_evaluation",
        known_limitations=["Low-resource language; requires glossary reinforcement."],
    ),
    LanguageCapability(
        code="mr",
        name="Marathi",
        native_name="मराठी",
        script="Devanagari",
        model_support_status="requires_evaluation",
        ocr_support_status="tesseract_pack_mar",
        translation_evaluation_status="pending_live_evaluation",
        known_limitations=["Devanagari terminology overlap with Hindi requires subject glossary."],
    ),
    LanguageCapability(
        code="gu",
        name="Gujarati",
        native_name="ગુજરાતી",
        script="Gujarati",
        model_support_status="requires_evaluation",
        ocr_support_status="tesseract_pack_guj",
        translation_evaluation_status="pending_live_evaluation",
        known_limitations=["Verify Granite output fluency with live credentials."],
    ),
    LanguageCapability(
        code="ta",
        name="Tamil",
        native_name="தமிழ்",
        script="Tamil",
        model_support_status="requires_evaluation",
        ocr_support_status="tesseract_pack_tam",
        translation_evaluation_status="pending_live_evaluation",
        known_limitations=["Agglutinative morphology; verify technical compound handling."],
    ),
    LanguageCapability(
        code="te",
        name="Telugu",
        native_name="తెలుగు",
        script="Telugu",
        model_support_status="requires_evaluation",
        ocr_support_status="tesseract_pack_tel",
        translation_evaluation_status="pending_live_evaluation",
        known_limitations=["Verify Granite script fidelity with live credentials."],
    ),
    LanguageCapability(
        code="kn",
        name="Kannada",
        native_name="ಕನ್ನಡ",
        script="Kannada",
        model_support_status="requires_evaluation",
        ocr_support_status="tesseract_pack_kan",
        translation_evaluation_status="pending_live_evaluation",
        known_limitations=["Verify Granite script fidelity with live credentials."],
    ),
    LanguageCapability(
        code="ml",
        name="Malayalam",
        native_name="മലയാളം",
        script="Malayalam",
        model_support_status="requires_evaluation",
        ocr_support_status="tesseract_pack_mal",
        translation_evaluation_status="pending_live_evaluation",
        known_limitations=["Verify Granite script fidelity with live credentials."],
    ),
    LanguageCapability(
        code="pa",
        name="Punjabi",
        native_name="ਪੰਜਾਬੀ",
        script="Gurmukhi",
        model_support_status="requires_evaluation",
        ocr_support_status="tesseract_pack_pan",
        translation_evaluation_status="pending_live_evaluation",
        known_limitations=["Verify Gurmukhi output consistency with live credentials."],
    ),
    LanguageCapability(
        code="es",
        name="Spanish",
        native_name="Español",
        script="Latin",
        model_support_status="requires_evaluation",
        ocr_support_status="tesseract_pack_spa",
        translation_evaluation_status="pending_live_evaluation",
        known_limitations=[],
    ),
    LanguageCapability(
        code="fr",
        name="French",
        native_name="Français",
        script="Latin",
        model_support_status="requires_evaluation",
        ocr_support_status="tesseract_pack_fra",
        translation_evaluation_status="pending_live_evaluation",
        known_limitations=[],
    ),
    LanguageCapability(
        code="de",
        name="German",
        native_name="Deutsch",
        script="Latin",
        model_support_status="requires_evaluation",
        ocr_support_status="tesseract_pack_deu",
        translation_evaluation_status="pending_live_evaluation",
        known_limitations=[],
    ),
    LanguageCapability(
        code="ja",
        name="Japanese",
        native_name="日本語",
        script="Kanji/Kana",
        model_support_status="requires_evaluation",
        ocr_support_status="tesseract_pack_jpn",
        translation_evaluation_status="pending_live_evaluation",
        known_limitations=[],
    ),
)

_BY_CODE = {item.code: item for item in _LANGUAGE_CATALOG}
_BCP47_ALIASES: dict[str, str] = {
    "en-in": "en",
    "hi-in": "hi",
    "od-in": "or",
    "or-in": "or",
    "od": "or",
    "bn-in": "bn",
    "as-in": "as",
    "mr-in": "mr",
    "gu-in": "gu",
    "ta-in": "ta",
    "te-in": "te",
    "kn-in": "kn",
    "ml-in": "ml",
    "pa-in": "pa",
}


class LanguageCapabilityRegistry:
    """Provides language metadata without overclaiming unverified model support."""

    @classmethod
    def normalize_code(cls, code: str) -> str:
        """Normalize ISO-639-1 and Sarvam BCP-47 language codes (e.g. od-IN -> or)."""
        cleaned = code.strip().lower().replace("_", "-")
        return _BCP47_ALIASES.get(cleaned, cleaned)

    @classmethod
    def list_languages(cls) -> list[LanguageCapability]:
        return list(_LANGUAGE_CATALOG)

    @classmethod
    def get(cls, code: str) -> LanguageCapability:
        normalized = cls.normalize_code(code)
        if normalized in _BY_CODE:
            return _BY_CODE[normalized]
        raise ValidationError(
            f"Unsupported or unregistered language code '{code}'.",
            code="unsupported_language",
            details={"language": code, "available_codes": sorted(_BY_CODE.keys())},
        )

    @classmethod
    def resolve_source_language(cls, text: str, requested_source: str = "auto") -> str:
        """Detect source language script conservatively when source_language='auto'."""
        norm = cls.normalize_code(requested_source)
        if norm != "auto":
            cls.get(norm)
            return norm

        if not text:
            return "en"
        # Simple Unicode script block check for regional scripts
        for ch in text:
            cp = ord(ch)
            if 0x0900 <= cp <= 0x097F:
                return "hi"
            if 0x0B00 <= cp <= 0x0B7F:
                return "or"
            if 0x0980 <= cp <= 0x09FF:
                return "bn"
            if 0x0A80 <= cp <= 0x0AFF:
                return "gu"
            if 0x0B80 <= cp <= 0x0BFF:
                return "ta"
            if 0x0C00 <= cp <= 0x0C7F:
                return "te"
            if 0x0C80 <= cp <= 0x0CFF:
                return "kn"
            if 0x0D00 <= cp <= 0x0D7F:
                return "ml"
            if 0x0A00 <= cp <= 0x0A7F:
                return "pa"
        return "en"
