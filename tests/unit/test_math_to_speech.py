"""Comprehensive unit tests for the AST-based Math-to-Speech (MTS) preprocessing layer."""

from __future__ import annotations

from backend.services.voice.math_to_speech import MathToSpeechPreprocessor, preprocess_math_for_tts_provider
from backend.services.voice.speech_normalizer import AcademicSpeechNormalizer


def test_required_physics_and_math_examples() -> None:
    mts = MathToSpeechPreprocessor()

    assert mts.process(r"\(\sum \mathbf{F}=0\)", language_code="en").spoken_text == "The net force is zero."
    assert mts.process(r"\(\mathbf{a}=0\)", language_code="en").spoken_text == "Acceleration is zero."
    assert (
        mts.process(r"\(\sum \mathbf{F}=m\mathbf{a}\)", language_code="en").spoken_text
        == "Net force equals mass multiplied by acceleration."
    )
    assert (
        mts.process(r"\(\mathbf{p}=m\mathbf{v}\)", language_code="en").spoken_text
        == "Momentum equals mass multiplied by velocity."
    )
    assert (
        mts.process(r"\(a^2+b^2=c^2\)", language_code="en").spoken_text
        == "A squared plus B squared equals C squared."
    )
    assert mts.process(r"\(\frac{F}{m}\)", language_code="en").spoken_text == "F divided by m."


def test_inline_and_display_latex_fractions_powers_roots_subscripts() -> None:
    mts = MathToSpeechPreprocessor()

    # Inline $...$ and display \[...\] / $$...$$
    res_frac = mts.process(r"Compute $\frac{a+b}{c+d}$ and \[ x^3 - \sqrt[3]{27} + \sqrt{x^2 + y^2} \]", language_code="en")
    assert "quantity" in res_frac.spoken_text
    assert "divided by" in res_frac.spoken_text
    assert "x cubed" in res_frac.spoken_text
    assert "cube root of 27" in res_frac.spoken_text
    assert "square root of x squared plus y squared" in res_frac.spoken_text
    assert "\\" not in res_frac.spoken_text
    assert "{" not in res_frac.spoken_text

    res_sub = mts.process(r"$$F_{12} = -F_{21}$$", language_code="en")
    assert "F 1 2 equals negative F 2 1" in res_sub.spoken_text


def test_greek_letters_and_vector_vs_scalar_distinction() -> None:
    mts = MathToSpeechPreprocessor()

    greek = mts.process(r"Angle \(\theta = \frac{\pi}{4}\) with change \(\Delta \omega\) and \(\alpha + \beta\).", language_code="en")
    assert "theta equals pi divided by 4" in greek.spoken_text
    assert "delta omega" in greek.spoken_text
    assert "alpha plus beta" in greek.spoken_text

    vec = mts.process(r"Lorentz force \(\vec{F} = q(\mathbf{E} + \mathbf{v} \times \mathbf{B})\) and \(|\mathbf{F}|\), unit \(\hat{n}\).", language_code="en")
    assert "vector F" in vec.spoken_text
    assert "vector E" in vec.spoken_text
    assert "vector v" in vec.spoken_text
    assert "vector B" in vec.spoken_text
    assert "magnitude of vector F" in vec.spoken_text
    assert "unit vector n" in vec.spoken_text
    # Scalar q does not get "vector q"
    assert "vector q" not in vec.spoken_text


def test_mixed_prose_currency_and_unicode_equations_preserve_order() -> None:
    norm = AcademicSpeechNormalizer()
    src = (
        "Tickets cost $100 to $200, and input/output rates stay 9.8 m/s². "
        "By Newton's first law, when ∑F = 0 ⇔ v = constant, momentum p = m × v is conserved [C1]."
    )
    out = norm.normalize(src, language_code="en")

    # Original display string never mutated
    assert out.original_text == src
    # Ordinary text & currency preserved untouched
    assert "$100 to $200" in out.spoken_text
    assert "input/output" in out.spoken_text
    assert "9.8 meters per second squared" in out.spoken_text
    # Equations converted naturally in exact reading order
    assert "the net force is zero, if and only if velocity is constant" in out.spoken_text.lower()
    assert "momentum equals mass multiplied by velocity" in out.spoken_text.lower()
    assert "[C1]" not in out.spoken_text
    assert out.spoken_text.index("meters per second squared") < out.spoken_text.index("net force")
    assert out.spoken_text.index("net force") < out.spoken_text.index("momentum")


def test_hindi_and_odia_mathematical_explanations() -> None:
    mts = MathToSpeechPreprocessor()

    hi_src = r"न्यूटन के प्रथम नियम के अनुसार, जब \(\sum \mathbf{F}=0\) होता है, तब \(\mathbf{a}=0\) और \(\alpha + \beta = \theta\)।"
    hi_out = mts.process(hi_src, language_code="hi")
    assert hi_out.display_text == hi_src
    assert "कुल बल शून्य" in hi_out.spoken_text
    assert "त्वरण शून्य" in hi_out.spoken_text
    assert "अल्फा प्लस बीटा बराबर थीटा" in hi_out.spoken_text
    assert "\\" not in hi_out.spoken_text
    assert "है होता" not in hi_out.spoken_text

    or_src = r"ଯେତେବେଳେ \(\sum \mathbf{F}=0\), ସେତେବେଳେ \(\mathbf{a}=0\) ଏବଂ \(x^2 + \pi\)।"
    or_out = mts.process(or_src, language_code="or")
    assert "ମୋଟ ବଳ ଶୂନ୍ୟ ଅଟେ" in or_out.spoken_text
    assert "ତ୍ୱରଣ ଶୂନ୍ୟ ଅଟେ" in or_out.spoken_text
    assert "ପାଇ" in or_out.spoken_text
    assert "\\" not in or_out.spoken_text


def test_unsupported_and_malformed_latex_safe_recovery() -> None:
    mts = MathToSpeechPreprocessor()

    malformed = r"Evaluate \(\frac{F}{m + \customcmd{x} + \sqrt{y"
    out = mts.process(malformed, language_code="en")
    assert "\\" not in out.spoken_text
    assert "{" not in out.spoken_text
    assert "}" not in out.spoken_text
    assert "customcmd" not in out.spoken_text
    assert "divided by" in out.spoken_text
    assert "square root of y" in out.spoken_text
    assert "mts_unsupported_latex_safe_fallback" in out.applied_rules or "mts_malformed_latex_recovered" in out.applied_rules


def test_long_expression_segmentation_and_idempotence() -> None:
    mts = MathToSpeechPreprocessor()
    long_expr = (
        r"The total mechanical energy satisfies "
        r"\[ E = \frac{1}{2}mv^2 + mgh + \frac{1}{2}kx^2 + \int_{a}^{b} F(x)\,dx \] "
        r"Meanwhile, \(\sum \mathbf{F} = m\mathbf{a}\), \(\mathbf{p} = m\mathbf{v}\), and \(a^2+b^2=c^2\) also hold."
    )
    out = mts.process(long_expr, language_code="en")
    assert len(out.speech_segments) >= 2
    rejoined = " ".join(out.speech_segments)
    assert "divided by" in rejoined or "one half" in rejoined
    assert "integral from A to b" in rejoined
    normalized = rejoined.lower()
    assert normalized.index("mechanical energy") < normalized.index("net force equals")
    assert normalized.index("net force equals") < normalized.index("a squared plus b squared equals c squared")
    # Idempotence when direct provider hook also runs
    assert preprocess_math_for_tts_provider(out.spoken_text, language_code="en") == out.spoken_text
