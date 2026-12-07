"""Structured AST-based Math-to-Speech (MTS) preprocessing layer for MATLP_AI.

Converts inline/display LaTeX (\\(...\\), \\[...\\], $...$, $$...$$), Unicode math
expressions, vectors, fractions, roots, summations, integrals, powers, subscripts,
and Greek symbols into natural spoken prose across supported languages while leaving
visual display representations untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Literal

# ---------------------------------------------------------------------------
# Language lexicons for natural math speech (English, Hindi, Odia + Indic/EU)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MathSpeechLexicon:
    """Language-specific connectors, operators, and physics phrase templates."""

    equals: str
    is_verb: str
    approx: str
    not_equals: str
    less_equal: str
    greater_equal: str
    less_than: str
    greater_than: str
    plus: str
    minus: str
    negative: str
    plus_minus: str
    times: str
    divided_by: str
    quantity_open: str
    squared: str
    cubed: str
    power_of: str
    square_root_of: str
    cube_root_of: str
    root_of: str
    vector_prefix: str
    unit_vector_prefix: str
    magnitude_of: str
    sum_of: str
    sum_from: str
    product_of: str
    integral_of: str
    integral_from: str
    limit_as: str
    to_word: str
    of_word: str
    approaches: str
    implies: str
    iff: str
    infinity: str
    proportional_to: str
    dot_product: str
    cross_product: str
    sub_word: str
    comma_pause: str
    period: str
    zero_word: str
    # Mechanics/physics semantic phrases
    net_force_is_zero: str
    net_force_is_zero_clause: str
    acceleration_is_zero: str
    acceleration_is_zero_clause: str
    newton_second_law: str
    force_eq_ma: str
    momentum_eq_mv: str
    constant_word: str


_EN_LEXICON = MathSpeechLexicon(
    equals="equals",
    is_verb="is",
    approx="approximately equals",
    not_equals="is not equal to",
    less_equal="is less than or equal to",
    greater_equal="is greater than or equal to",
    less_than="is less than",
    greater_than="is greater than",
    plus="plus",
    minus="minus",
    negative="negative",
    plus_minus="plus or minus",
    times="multiplied by",
    divided_by="divided by",
    quantity_open="the quantity",
    squared="squared",
    cubed="cubed",
    power_of="to the power of",
    square_root_of="the square root of",
    cube_root_of="the cube root of",
    root_of="root of",
    vector_prefix="vector",
    unit_vector_prefix="unit vector",
    magnitude_of="the magnitude of",
    sum_of="the sum of",
    sum_from="the sum from",
    product_of="the product of",
    integral_of="the integral of",
    integral_from="the integral from",
    limit_as="the limit as",
    to_word="to",
    of_word="of",
    approaches="approaches",
    implies="implies",
    iff="if and only if",
    infinity="infinity",
    proportional_to="is proportional to",
    dot_product="dot",
    cross_product="cross",
    sub_word="sub",
    comma_pause=", ",
    period=".",
    zero_word="zero",
    net_force_is_zero="The net force is zero",
    net_force_is_zero_clause="the net force is zero",
    acceleration_is_zero="Acceleration is zero",
    acceleration_is_zero_clause="acceleration is zero",
    newton_second_law="Net force equals mass multiplied by acceleration",
    force_eq_ma="Force equals mass multiplied by acceleration",
    momentum_eq_mv="Momentum equals mass multiplied by velocity",
    constant_word="constant",
)

_HI_LEXICON = MathSpeechLexicon(
    equals="बराबर",
    is_verb="है",
    approx="लगभग बराबर",
    not_equals="के बराबर नहीं है",
    less_equal="से कम या बराबर है",
    greater_equal="से अधिक या बराबर है",
    less_than="से कम है",
    greater_than="से अधिक है",
    plus="प्लस",
    minus="माइनस",
    negative="ऋणात्मक",
    plus_minus="प्लस या माइनस",
    times="गुणा",
    divided_by="बटा",
    quantity_open="राशि",
    squared="का वर्ग",
    cubed="का घन",
    power_of="की घात",
    square_root_of="का वर्गमूल",
    cube_root_of="का घनमूल",
    root_of="मूल",
    vector_prefix="सदिश",
    unit_vector_prefix="इकाई सदिश",
    magnitude_of="का परिमाण",
    sum_of="का योग",
    sum_from="का योग जहाँ",
    product_of="का गुणनफल",
    integral_of="का समाकलन",
    integral_from="का समाकलन जहाँ",
    limit_as="की सीमा जब",
    to_word="से तक",
    of_word="का",
    approaches="की ओर अग्रसर",
    implies="का अर्थ है",
    iff="यदि और केवल यदि",
    infinity="अनंत",
    proportional_to="के अनुक्रमानुपाती है",
    dot_product="डॉट",
    cross_product="क्रॉस",
    sub_word="सब",
    comma_pause=", ",
    period="।",
    zero_word="शून्य",
    net_force_is_zero="कुल बल शून्य है",
    net_force_is_zero_clause="कुल बल शून्य है",
    acceleration_is_zero="त्वरण शून्य है",
    acceleration_is_zero_clause="त्वरण शून्य है",
    newton_second_law="कुल बल बराबर द्रव्यमान गुणा त्वरण",
    force_eq_ma="बल बराबर द्रव्यमान गुणा त्वरण",
    momentum_eq_mv="संवेग बराबर द्रव्यमान गुणा वेग",
    constant_word="नियत",
)

_OR_LEXICON = MathSpeechLexicon(
    equals="ସମାନ",
    is_verb="ଅଟେ",
    approx="ପ୍ରାୟ ସମାନ",
    not_equals="ସମାନ ନୁହେଁ",
    less_equal="ଠାରୁ କମ୍ କିମ୍ବା ସମାନ",
    greater_equal="ଠାରୁ ଅଧିକ କିମ୍ବା ସମାନ",
    less_than="ଠାରୁ କମ୍",
    greater_than="ଠାରୁ ଅଧିକ",
    plus="ମିଶାଣ",
    minus="ଫେଡ଼ାଣ",
    negative="ଋଣାତ୍ମକ",
    plus_minus="ମିଶାଣ କିମ୍ବା ଫେଡ଼ାଣ",
    times="ଗୁଣନ",
    divided_by="ହରଣ",
    quantity_open="ରାଶି",
    squared="ବର୍ଗ",
    cubed="ଘନ",
    power_of="ଘାତ",
    square_root_of="ର ବର୍ଗମୂଳ",
    cube_root_of="ର ଘନମୂଳ",
    root_of="ମୂଳ",
    vector_prefix="ଭେକ୍ଟର",
    unit_vector_prefix="ଏକକ ଭେକ୍ଟର",
    magnitude_of="ର ପରିମାଣ",
    sum_of="ର ସମଷ୍ଟି",
    sum_from="ର ସମଷ୍ଟି ଯେଉଁଠି",
    product_of="ର ଗୁଣଫଳ",
    integral_of="ର ସମାକଳନ",
    integral_from="ର ସମାକଳନ ଯେଉଁଠି",
    limit_as="ର ସୀମା ଯେତେବେଳେ",
    to_word="ଠାରୁ",
    of_word="ର",
    approaches="ଆଡ଼କୁ ଗତି କରେ",
    implies="ସୂଚାଏ",
    iff="ଯଦି ଏବଂ କେବଳ ଯଦି",
    infinity="ଅନନ୍ତ",
    proportional_to="ସହ ସମାନୁପାତୀ",
    dot_product="ଡଟ୍",
    cross_product="କ୍ରସ୍",
    sub_word="ସବ୍",
    comma_pause=", ",
    period="।",
    zero_word="ଶୂନ୍ୟ",
    net_force_is_zero="ମୋଟ ବଳ ଶୂନ୍ୟ ଅଟେ",
    net_force_is_zero_clause="ମୋଟ ବଳ ଶୂନ୍ୟ ଅଟେ",
    acceleration_is_zero="ତ୍ୱରଣ ଶୂନ୍ୟ ଅଟେ",
    acceleration_is_zero_clause="ତ୍ୱରଣ ଶୂନ୍ୟ ଅଟେ",
    newton_second_law="ମୋଟ ବଳ ବସ୍ତୁତ୍ୱ ଗୁଣନ ତ୍ୱରଣ ସହ ସମାନ",
    force_eq_ma="ବଳ ବସ୍ତୁତ୍ୱ ଗୁଣନ ତ୍ୱରଣ ସହ ସମାନ",
    momentum_eq_mv="ସଂବେଗ ବସ୍ତୁତ୍ୱ ଗୁଣନ ବେଗ ସହ ସମାନ",
    constant_word="ସ୍ଥିର",
)

_LEXICONS: dict[str, MathSpeechLexicon] = {
    "en": _EN_LEXICON,
    "hi": _HI_LEXICON,
    "or": _OR_LEXICON,
}


def get_lexicon(language_code: str | None) -> MathSpeechLexicon:
    norm = (language_code or "en").strip().lower().split("-")[0]
    return _LEXICONS.get(norm, _EN_LEXICON)


# ---------------------------------------------------------------------------
# Symbol tables
# ---------------------------------------------------------------------------

_LATEX_GREEK: dict[str, str] = {
    "alpha": "alpha",
    "beta": "beta",
    "gamma": "gamma",
    "Gamma": "gamma",
    "delta": "delta",
    "Delta": "delta",
    "epsilon": "epsilon",
    "varepsilon": "epsilon",
    "zeta": "zeta",
    "eta": "eta",
    "theta": "theta",
    "vartheta": "theta",
    "Theta": "theta",
    "iota": "iota",
    "kappa": "kappa",
    "lambda": "lambda",
    "Lambda": "lambda",
    "mu": "mu",
    "nu": "nu",
    "xi": "xi",
    "Xi": "xi",
    "pi": "pi",
    "Pi": "pi",
    "rho": "rho",
    "varrho": "rho",
    "sigma": "sigma",
    "varsigma": "sigma",
    "Sigma": "sigma",
    "tau": "tau",
    "upsilon": "upsilon",
    "Upsilon": "upsilon",
    "phi": "phi",
    "varphi": "phi",
    "Phi": "phi",
    "chi": "chi",
    "psi": "psi",
    "Psi": "psi",
    "omega": "omega",
    "Omega": "omega",
    "nabla": "del",
    "partial": "partial",
    "hbar": "h bar",
    "ell": "l",
}

_UNICODE_GREEK: dict[str, str] = {
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "Γ": "gamma",
    "δ": "delta",
    "Δ": "delta",
    "ε": "epsilon",
    "ζ": "zeta",
    "η": "eta",
    "θ": "theta",
    "Θ": "theta",
    "ι": "iota",
    "κ": "kappa",
    "λ": "lambda",
    "Λ": "lambda",
    "μ": "mu",
    "ν": "nu",
    "ξ": "xi",
    "Ξ": "xi",
    "π": "pi",
    "Π": "pi",
    "ρ": "rho",
    "σ": "sigma",
    "Σ": "sigma",
    "τ": "tau",
    "φ": "phi",
    "Φ": "phi",
    "χ": "chi",
    "ψ": "psi",
    "Ψ": "psi",
    "ω": "omega",
    "Ω": "omega",
    "∇": "del",
    "∂": "partial",
    "ℏ": "h bar",
}

_HI_GREEK: dict[str, str] = {
    "alpha": "अल्फा",
    "beta": "बीटा",
    "gamma": "गामा",
    "delta": "डेल्टा",
    "epsilon": "एप्सिलॉन",
    "theta": "थीटा",
    "lambda": "लैम्ब्डा",
    "mu": "म्यू",
    "nu": "न्यू",
    "pi": "पाई",
    "rho": "रो",
    "sigma": "सिग्मा",
    "tau": "टाऊ",
    "phi": "फाई",
    "omega": "ओमेगा",
}

_OR_GREEK: dict[str, str] = {
    "alpha": "ଆଲଫା",
    "beta": "ବିଟା",
    "gamma": "ଗାମା",
    "delta": "ଡେଲଟା",
    "theta": "ଥିଟା",
    "lambda": "ଲାମଡା",
    "mu": "ମ୍ୟୁ",
    "pi": "ପାଇ",
    "rho": "ରୋ",
    "sigma": "ସିଗମା",
    "phi": "ଫାଇ",
    "omega": "ଓମେଗା",
}

_TRIG_AND_FUNC_NAMES: dict[str, str] = {
    "sin": "sine",
    "cos": "cosine",
    "tan": "tangent",
    "csc": "cosecant",
    "sec": "secant",
    "cot": "cotangent",
    "arcsin": "arc sine",
    "arccos": "arc cosine",
    "arctan": "arc tangent",
    "sinh": "hyperbolic sine",
    "cosh": "hyperbolic cosine",
    "tanh": "hyperbolic tangent",
    "log": "log",
    "ln": "natural log",
    "exp": "exponential",
    "det": "determinant",
    "max": "maximum",
    "min": "minimum",
    "arg": "argument",
    "deg": "degree",
}

_LATEX_BINARY_OPS: dict[str, str] = {
    "times": "*",
    "cdot": "cdot",
    "div": "/",
    "pm": "pm",
    "mp": "mp",
    "approx": "approx",
    "simeq": "approx",
    "cong": "approx",
    "equiv": "=",
    "neq": "!=",
    "ne": "!=",
    "leq": "<=",
    "le": "<=",
    "geq": ">=",
    "ge": ">=",
    "ll": "<",
    "gg": ">",
    "to": "->",
    "rightarrow": "->",
    "longrightarrow": "->",
    "implies": "=>",
    "Rightarrow": "=>",
    "iff": "<=>",
    "Leftrightarrow": "<=>",
    "Longleftrightarrow": "<=>",
    "propto": "propto",
}

_UNICODE_OP_NORMALIZE: dict[str, str] = {
    "−": "-",
    "–": "-",
    "—": "-",
    "×": "*",
    "⋅": "cdot",
    "·": "cdot",
    "÷": "/",
    "≈": "approx",
    "≤": "<=",
    "≥": ">=",
    "≠": "!=",
    "±": "pm",
    "→": "->",
    "⇒": "=>",
    "⇔": "<=>",
    "∝": "propto",
    "∞": "infty",
}

_VECTOR_WRAPPERS = frozenset({"mathbf", "vec", "boldsymbol", "bm", "overrightarrow"})
_TEXT_WRAPPERS = frozenset({"text", "textrm", "mathrm", "operatorname", "mathsf", "mathtt", "mathit", "mathcal", "mathbb"})
_IGNORED_FORMAT_CMDS = frozenset(
    {
        "left",
        "right",
        "big",
        "Big",
        "bigg",
        "Bigg",
        "displaystyle",
        "textstyle",
        "scriptstyle",
        "quad",
        "qquad",
        ",",
        ";",
        "!",
        ":",
        " ",
    }
)

_SUPERSCRIPT_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_SUBSCRIPT_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")

_COMMON_FRACTIONS_EN: dict[tuple[str, str], str] = {
    ("1", "2"): "one half",
    ("1", "3"): "one third",
    ("2", "3"): "two thirds",
    ("1", "4"): "one quarter",
    ("3", "4"): "three quarters",
    ("1", "5"): "one fifth",
}

_CLAUSE_LOWER_TRIGGERS = (
    "when",
    "if",
    "where",
    "because",
    "since",
    "that",
    "while",
    "whereas",
    "although",
    "unless",
    "until",
    "whenever",
    "means",
    "implies",
    "shows",
    "states",
    "gives",
    "or",
    "and",
    "with",
    "for",
    "then",
)


# ---------------------------------------------------------------------------
# AST Node Definitions
# ---------------------------------------------------------------------------


class ExprNode:
    """Base AST node for mathematical expressions."""


@dataclass(frozen=True)
class SequenceNode(ExprNode):
    items: tuple[ExprNode, ...]


@dataclass(frozen=True)
class NumberNode(ExprNode):
    value: str


@dataclass(frozen=True)
class SymbolNode(ExprNode):
    name: str
    style: Literal["plain", "greek", "vector", "unit_vector", "function", "text", "constant"] = "plain"


@dataclass(frozen=True)
class OperatorNode(ExprNode):
    op: str


@dataclass(frozen=True)
class FractionNode(ExprNode):
    numerator: ExprNode
    denominator: ExprNode


@dataclass(frozen=True)
class PowerNode(ExprNode):
    base: ExprNode
    exponent: ExprNode


@dataclass(frozen=True)
class SubscriptNode(ExprNode):
    base: ExprNode
    subscript: ExprNode


@dataclass(frozen=True)
class RootNode(ExprNode):
    radicand: ExprNode
    degree: ExprNode | None = None


@dataclass(frozen=True)
class VectorNode(ExprNode):
    inner: ExprNode
    is_unit: bool = False


@dataclass(frozen=True)
class BigOpNode(ExprNode):
    op: str  # "sum" | "prod" | "int" | "lim"
    lower: ExprNode | None = None
    upper: ExprNode | None = None
    body: ExprNode | None = None


@dataclass(frozen=True)
class GroupNode(ExprNode):
    inner: ExprNode
    kind: Literal["paren", "bracket", "abs"] = "paren"


@dataclass(frozen=True)
class UnsupportedCommandNode(ExprNode):
    command: str
    args: tuple[ExprNode, ...] = ()


# ---------------------------------------------------------------------------
# LaTeX Lexer & Recursive-Descent Parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Tok:
    kind: Literal["CMD", "LBRACE", "RBRACE", "LBRACK", "RBRACK", "LPAREN", "RPAREN", "PIPE", "CARET", "UNDERSCORE", "OP", "NUM", "IDENT", "PUNCT", "SUP", "SUB"]
    val: str


def _tokenize_math(expr: str) -> list[_Tok]:
    tokens: list[_Tok] = []
    n = len(expr)
    i = 0
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "\\":
            if i + 1 >= n:
                i += 1
                continue
            nxt = expr[i + 1]
            if nxt in {",", ";", "!", ":", " ", "%", "&", "#", "_"}:
                if nxt in {"%", "&", "#"}:
                    tokens.append(_Tok("IDENT", nxt))
                i += 2
                continue
            if nxt == "\\":  # line break \\ in aligned environments -> clause pause
                tokens.append(_Tok("PUNCT", ";"))
                i += 2
                continue
            if nxt in {"{", "}"}:
                tokens.append(_Tok("LPAREN" if nxt == "{" else "RPAREN", nxt))
                i += 2
                continue
            j = i + 1
            while j < n and expr[j].isalpha():
                j += 1
            cmd = expr[i + 1 : j]
            if cmd:
                tokens.append(_Tok("CMD", cmd))
                i = j
            else:
                i += 2
            continue
        if ch == "{":
            tokens.append(_Tok("LBRACE", ch))
            i += 1
        elif ch == "}":
            tokens.append(_Tok("RBRACE", ch))
            i += 1
        elif ch == "[":
            tokens.append(_Tok("LBRACK", ch))
            i += 1
        elif ch == "]":
            tokens.append(_Tok("RBRACK", ch))
            i += 1
        elif ch == "(":
            tokens.append(_Tok("LPAREN", ch))
            i += 1
        elif ch == ")":
            tokens.append(_Tok("RPAREN", ch))
            i += 1
        elif ch == "|":
            tokens.append(_Tok("PIPE", ch))
            i += 1
        elif ch == "^":
            tokens.append(_Tok("CARET", ch))
            i += 1
        elif ch == "_":
            tokens.append(_Tok("UNDERSCORE", ch))
            i += 1
        elif expr.startswith("<=>", i):
            tokens.append(_Tok("OP", "<=>"))
            i += 3
        elif expr.startswith("!=", i) or expr.startswith("<=", i) or expr.startswith(">=", i) or expr.startswith("->", i) or expr.startswith("=>", i):
            tokens.append(_Tok("OP", expr[i : i + 2]))
            i += 2
        elif ch in _UNICODE_OP_NORMALIZE:
            norm = _UNICODE_OP_NORMALIZE[ch]
            if norm == "infty":
                tokens.append(_Tok("CMD", "infty"))
            else:
                tokens.append(_Tok("OP", norm))
            i += 1
        elif ch in {"+", "-", "*", "/", "=", "<", ">"}:
            tokens.append(_Tok("OP", ch))
            i += 1
        elif ch == "√":
            tokens.append(_Tok("CMD", "sqrt"))
            i += 1
        elif ch == "∑":
            tokens.append(_Tok("CMD", "sum"))
            i += 1
        elif ch == "∏":
            tokens.append(_Tok("CMD", "prod"))
            i += 1
        elif ch == "∫":
            tokens.append(_Tok("CMD", "int"))
            i += 1
        elif ch in "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻":
            j = i
            while j < n and expr[j] in "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻":
                j += 1
            tokens.append(_Tok("SUP", expr[i:j].translate(_SUPERSCRIPT_DIGITS)))
            i = j
        elif ch in "₀₁₂₃₄₅₆₇₈₉":
            j = i
            while j < n and expr[j] in "₀₁₂₃₄₅₆₇₈₉":
                j += 1
            tokens.append(_Tok("SUB", expr[i:j].translate(_SUBSCRIPT_DIGITS)))
            i = j
        elif ch.isdigit() or (ch == "." and i + 1 < n and expr[i + 1].isdigit()):
            j = i + 1
            while j < n and (expr[j].isdigit() or (expr[j] == "." and j + 1 < n and expr[j + 1].isdigit())):
                j += 1
            tokens.append(_Tok("NUM", expr[i:j]))
            i = j
        elif ch in {",", ";", ":", "."}:
            tokens.append(_Tok("PUNCT", ch))
            i += 1
        elif ch in _UNICODE_GREEK:
            tokens.append(_Tok("IDENT", ch))
            i += 1
        elif ch.isalpha():
            j = i + 1
            # Collect multi-char identifiers only inside words; keep e.g. 'ma' or 'mv' split?
            # Wait: check whether word is known multi-letter word ('constant', 'sin', 'cos', 'log', 'net')
            while j < n and expr[j].isalpha():
                j += 1
            word = expr[i:j]
            low = word.lower()
            if low in _TRIG_AND_FUNC_NAMES or low in {"constant", "net", "max", "min", "and", "if", "for", "where"} or len(word) >= 4:
                tokens.append(_Tok("IDENT", word))
            elif len(word) == 2 and word[0].isupper() and word[1].isdigit():
                tokens.append(_Tok("IDENT", word))
            elif word.isalpha() and len(word) in {2, 3} and not word.isupper():
                # In physics/math inline/LaTeX like `ma`, `mv`, `dx`, split adjacent variables for implicit multiplication
                for ch_var in word:
                    tokens.append(_Tok("IDENT", ch_var))
            else:
                tokens.append(_Tok("IDENT", word))
            i = j
        elif ch == "&":
            tokens.append(_Tok("PUNCT", ","))
            i += 1
        else:
            tokens.append(_Tok("IDENT", ch))
            i += 1
    return tokens


class _MathParser:
    """Recursive-descent LaTeX/math expression parser with safe malformed recovery."""

    def __init__(self, tokens: list[_Tok], raw_source: str = "") -> None:
        self.tokens = tokens
        self.pos = 0
        self.raw_source = raw_source
        self.unsupported_commands: list[str] = []
        self.had_malformed_syntax = False

    def _peek(self) -> _Tok | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self) -> _Tok | None:
        tok = self._peek()
        if tok is not None:
            self.pos += 1
        return tok

    def parse(self) -> ExprNode:
        return self._parse_sequence(stop_kinds=set())

    def _parse_sequence(self, *, stop_kinds: set[str]) -> ExprNode:
        items: list[ExprNode] = []
        while (tok := self._peek()) is not None:
            if tok.kind in stop_kinds:
                break
            if tok.kind in {"RBRACE", "RPAREN", "RBRACK"} and tok.kind not in stop_kinds:
                self.had_malformed_syntax = True
                self._consume()
                continue
            node = self._parse_item()
            if node is not None:
                items.append(node)
        if not items:
            return SequenceNode(())
        if len(items) == 1:
            return items[0]
        return SequenceNode(tuple(items))

    def _parse_required_arg(self) -> ExprNode:
        tok = self._peek()
        if tok is None:
            self.had_malformed_syntax = True
            return SequenceNode(())
        if tok.kind == "LBRACE":
            self._consume()
            inner = self._parse_sequence(stop_kinds={"RBRACE"})
            if self._peek() is not None and self._peek().kind == "RBRACE":  # type: ignore[union-attr]
                self._consume()
            else:
                self.had_malformed_syntax = True
            return inner
        if tok.kind == "LPAREN":
            self._consume()
            inner = self._parse_sequence(stop_kinds={"RPAREN"})
            if self._peek() is not None and self._peek().kind == "RPAREN":  # type: ignore[union-attr]
                self._consume()
            else:
                self.had_malformed_syntax = True
            return inner
        return self._parse_atom()

    def _parse_item(self) -> ExprNode | None:
        tok = self._peek()
        if tok is None:
            return None
        if tok.kind == "OP":
            self._consume()
            return OperatorNode(tok.val)
        if tok.kind == "PUNCT":
            self._consume()
            return OperatorNode(tok.val)
        return self._parse_postfix()

    def _parse_postfix(self) -> ExprNode:
        node = self._parse_atom()
        while (tok := self._peek()) is not None:
            if tok.kind == "CARET":
                self._consume()
                exp = self._parse_required_arg()
                node = PowerNode(base=node, exponent=exp)
            elif tok.kind == "UNDERSCORE":
                self._consume()
                sub = self._parse_required_arg()
                node = SubscriptNode(base=node, subscript=sub)
            elif tok.kind == "SUP":
                self._consume()
                node = PowerNode(base=node, exponent=NumberNode(tok.val))
            elif tok.kind == "SUB":
                self._consume()
                node = SubscriptNode(base=node, subscript=NumberNode(tok.val))
            else:
                break
        return node

    def _parse_atom(self) -> ExprNode:
        tok = self._consume()
        if tok is None:
            self.had_malformed_syntax = True
            return SequenceNode(())

        if tok.kind == "LBRACE":
            inner = self._parse_sequence(stop_kinds={"RBRACE"})
            if self._peek() is not None and self._peek().kind == "RBRACE":  # type: ignore[union-attr]
                self._consume()
            else:
                self.had_malformed_syntax = True
            return inner

        if tok.kind == "LPAREN":
            inner = self._parse_sequence(stop_kinds={"RPAREN"})
            if self._peek() is not None and self._peek().kind == "RPAREN":  # type: ignore[union-attr]
                self._consume()
            else:
                self.had_malformed_syntax = True
            return GroupNode(inner=inner, kind="paren")

        if tok.kind == "LBRACK":
            inner = self._parse_sequence(stop_kinds={"RBRACK"})
            if self._peek() is not None and self._peek().kind == "RBRACK":  # type: ignore[union-attr]
                self._consume()
            else:
                self.had_malformed_syntax = True
            return GroupNode(inner=inner, kind="bracket")

        if tok.kind == "PIPE":
            inner = self._parse_sequence(stop_kinds={"PIPE"})
            if self._peek() is not None and self._peek().kind == "PIPE":  # type: ignore[union-attr]
                self._consume()
            return GroupNode(inner=inner, kind="abs")

        if tok.kind == "NUM":
            return NumberNode(tok.val)

        if tok.kind == "IDENT":
            if tok.val in _UNICODE_GREEK:
                return SymbolNode(_UNICODE_GREEK[tok.val], style="greek")
            if tok.val.lower() == "constant":
                return SymbolNode("constant", style="constant")
            if tok.val.lower() in _TRIG_AND_FUNC_NAMES:
                return SymbolNode(_TRIG_AND_FUNC_NAMES[tok.val.lower()], style="function")
            return SymbolNode(tok.val, style="plain")

        if tok.kind == "CMD":
            return self._parse_command(tok.val)

        if tok.kind in {"CARET", "UNDERSCORE"}:
            self.had_malformed_syntax = True
            return self._parse_required_arg()

        return SymbolNode(tok.val, style="plain")

    def _parse_command(self, cmd: str) -> ExprNode:
        if cmd in _IGNORED_FORMAT_CMDS:
            return SequenceNode(())
        if cmd in {"begin", "end"}:
            # Consume environment name {...} silently cleanly
            if self._peek() and self._peek().kind == "LBRACE":  # type: ignore[union-attr]
                self._parse_required_arg()
            return SequenceNode(())
        if cmd in {"frac", "dfrac", "tfrac", "cfrac"}:
            num = self._parse_required_arg()
            den = self._parse_required_arg()
            return FractionNode(numerator=num, denominator=den)
        if cmd == "sqrt":
            degree: ExprNode | None = None
            if self._peek() and self._peek().kind == "LBRACK":
                self._consume()
                degree = self._parse_sequence(stop_kinds={"RBRACK"})
                if self._peek() and self._peek().kind == "RBRACK":
                    self._consume()
                else:
                    self.had_malformed_syntax = True
            rad = self._parse_required_arg()
            return RootNode(radicand=rad, degree=degree)
        if cmd in _VECTOR_WRAPPERS:
            inner = self._parse_required_arg()
            return VectorNode(inner=inner, is_unit=False)
        if cmd == "hat":
            inner = self._parse_required_arg()
            return VectorNode(inner=inner, is_unit=True)
        if cmd in {"bar", "overline", "tilde", "dot", "ddot"}:
            inner = self._parse_required_arg()
            return inner
        if cmd in _TEXT_WRAPPERS:
            inner = self._parse_required_arg()
            return SymbolNode(_extract_plain_text(inner), style="text")
        if cmd in {"sum", "prod", "int", "iint", "iiint", "oint", "lim"}:
            kind = "int" if cmd in {"int", "iint", "iiint", "oint"} else cmd
            lower: ExprNode | None = None
            upper: ExprNode | None = None
            for _ in range(2):
                nxt = self._peek()
                if nxt is not None and nxt.kind == "UNDERSCORE" and lower is None:
                    self._consume()
                    lower = self._parse_required_arg()
                elif nxt is not None and nxt.kind == "CARET" and upper is None:
                    self._consume()
                    upper = self._parse_required_arg()
                else:
                    break
            return BigOpNode(op=kind, lower=lower, upper=upper, body=None)
        if cmd in _LATEX_GREEK:
            return SymbolNode(_LATEX_GREEK[cmd], style="greek")
        if cmd in _TRIG_AND_FUNC_NAMES:
            return SymbolNode(_TRIG_AND_FUNC_NAMES[cmd], style="function")
        if cmd in _LATEX_BINARY_OPS:
            return OperatorNode(_LATEX_BINARY_OPS[cmd])
        if cmd in {"infty", "infinity"}:
            return SymbolNode("infinity", style="constant")
        if cmd in {"ldots", "cdots", "dots"}:
            return SymbolNode("and so on", style="text")

        # Unsupported LaTeX command fallback: safely extract braced arguments, never emit `\cmd`
        self.unsupported_commands.append(cmd)
        args: list[ExprNode] = []
        while self._peek() is not None and self._peek().kind == "LBRACE":  # type: ignore[union-attr]
            args.append(self._parse_required_arg())
        return UnsupportedCommandNode(command=cmd, args=tuple(args))


def _extract_plain_text(node: ExprNode) -> str:
    if isinstance(node, SymbolNode):
        return node.name
    if isinstance(node, NumberNode):
        return node.value
    if isinstance(node, SequenceNode):
        return "".join(_extract_plain_text(it) for it in node.items)
    if isinstance(node, OperatorNode):
        return f" {node.op} "
    return ""


# ---------------------------------------------------------------------------
# AST Pattern Recognition & Context-Aware Speech Renderer
# ---------------------------------------------------------------------------


def _flatten_items(node: ExprNode) -> list[ExprNode]:
    if isinstance(node, SequenceNode):
        out: list[ExprNode] = []
        for item in node.items:
            if isinstance(item, SequenceNode) and not item.items:
                continue
            out.extend(_flatten_items(item))
        return out
    return [node]


def _unwrap_vector_name(node: ExprNode) -> tuple[str | None, bool]:
    if isinstance(node, VectorNode):
        inner = _flatten_items(node.inner)
        if len(inner) == 1 and isinstance(inner[0], SymbolNode):
            return inner[0].name, True
    if isinstance(node, SymbolNode):
        return node.name, node.style == "vector"
    return None, False


def _is_zero(node: ExprNode) -> bool:
    items = _flatten_items(node)
    return len(items) == 1 and isinstance(items[0], NumberNode) and items[0].value in {"0", "0.0"}


def _is_net_force(items: list[ExprNode]) -> bool:
    # Matches: \sum \mathbf{F}, \sum F, F_{net}, \mathbf{F}_{net}
    if len(items) == 2 and isinstance(items[0], BigOpNode) and items[0].op == "sum":
        name, _ = _unwrap_vector_name(items[1])
        return name == "F"
    if len(items) == 1 and isinstance(items[0], SubscriptNode):
        base_name, _ = _unwrap_vector_name(items[0].base)
        sub_txt = _extract_plain_text(items[0].subscript).strip().lower()
        return base_name == "F" and sub_txt == "net"
    return False


def _is_mass_times_var(items: list[ExprNode], target_var: str, *, require_vector: bool = False) -> bool:
    filtered = [it for it in items if not (isinstance(it, OperatorNode) and it.op in {"*", "cdot"})]
    if len(filtered) != 2:
        return False
    m_name, _ = _unwrap_vector_name(filtered[0])
    v_name, is_vec = _unwrap_vector_name(filtered[1])
    if m_name != "m" or v_name != target_var:
        return False
    return (not require_vector) or is_vec


def _is_single_vector_or_var(items: list[ExprNode], target_var: str, *, require_vector: bool = False) -> bool:
    if len(items) != 1:
        return False
    name, is_vec = _unwrap_vector_name(items[0])
    return name == target_var and ((not require_vector) or is_vec)


class _SpeechRenderer:
    """Context-aware recursive AST renderer."""

    def __init__(self, *, language_code: str, allow_clause_lowercase: bool = False) -> None:
        self.lang = (language_code or "en").strip().lower().split("-")[0]
        self.lex = get_lexicon(self.lang)
        self.allow_clause_lowercase = allow_clause_lowercase

    def render(self, root: ExprNode, *, force_upper_abc: bool | None = None) -> str:
        items = _flatten_items(root)
        if not items:
            return ""
        use_upper_abc = self._detect_pythagorean_triad(items) if force_upper_abc is None else force_upper_abc

        # Check bi-implication chains like: \sum F = 0 <=> v = constant
        iff_idx = next((i for i, it in enumerate(items) if isinstance(it, OperatorNode) and it.op == "<=>"), None)
        if iff_idx is not None:
            left_seq = SequenceNode(tuple(items[:iff_idx]))
            right_seq = SequenceNode(tuple(items[iff_idx + 1 :]))
            left_txt = _SpeechRenderer(language_code=self.lang, allow_clause_lowercase=self.allow_clause_lowercase).render(
                left_seq, force_upper_abc=use_upper_abc
            )
            right_txt = _SpeechRenderer(language_code=self.lang, allow_clause_lowercase=True).render(
                right_seq, force_upper_abc=use_upper_abc
            )
            return f"{left_txt}, {self.lex.iff} {right_txt}".strip()

        eq_indices = [i for i, it in enumerate(items) if isinstance(it, OperatorNode) and it.op == "="]
        if len(eq_indices) == 1:
            eq_pos = eq_indices[0]
            lhs_items = items[:eq_pos]
            rhs_items = items[eq_pos + 1 :]
            if lhs_items and rhs_items:
                semantic = self._try_physics_equation(lhs_items, rhs_items)
                if semantic is not None:
                    return semantic
            lhs_str = self._render_expr_sequence(lhs_items, force_upper_abc=use_upper_abc)
            rhs_str = self._render_expr_sequence(rhs_items, force_upper_abc=use_upper_abc)
            if self.lang == "hi":
                return f"{lhs_str} {self.lex.equals} {rhs_str}".strip()
            return f"{lhs_str} {self.lex.equals} {rhs_str}".strip()

        return self._render_expr_sequence(items, force_upper_abc=use_upper_abc)

    def _try_physics_equation(self, lhs_items: list[ExprNode], rhs_items: list[ExprNode]) -> str | None:
        rhs_node = rhs_items[0] if len(rhs_items) == 1 else SequenceNode(tuple(rhs_items))
        if _is_net_force(lhs_items):
            if _is_zero(rhs_node):
                return self.lex.net_force_is_zero_clause if self.allow_clause_lowercase else self.lex.net_force_is_zero
            if _is_mass_times_var(rhs_items, "a"):
                txt = self.lex.newton_second_law
                return txt[0].lower() + txt[1:] if self.allow_clause_lowercase and self.lang == "en" else txt
        if _is_single_vector_or_var(lhs_items, "F", require_vector=True) and _is_mass_times_var(rhs_items, "a"):
            txt = self.lex.force_eq_ma
            return txt[0].lower() + txt[1:] if self.allow_clause_lowercase and self.lang == "en" else txt
        if _is_single_vector_or_var(lhs_items, "a", require_vector=True) and _is_zero(rhs_node):
            return self.lex.acceleration_is_zero_clause if self.allow_clause_lowercase else self.lex.acceleration_is_zero
        if _is_single_vector_or_var(lhs_items, "p") and _is_mass_times_var(rhs_items, "v"):
            if _is_single_vector_or_var(lhs_items, "p", require_vector=True) or any(isinstance(x, OperatorNode) and x.op == "*" for x in rhs_items):
                txt = self.lex.momentum_eq_mv
                return txt[0].lower() + txt[1:] if self.allow_clause_lowercase and self.lang == "en" else txt
        if len(lhs_items) == 1 and isinstance(lhs_items[0], SymbolNode) and lhs_items[0].name == "v":
            if len(rhs_items) == 1 and isinstance(rhs_items[0], SymbolNode) and rhs_items[0].style == "constant":
                if self.lang == "hi":
                    return f"वेग {self.lex.constant_word} है"
                if self.lang == "or":
                    return f"ବେଗ {self.lex.constant_word} ଅଟେ"
                return "velocity is constant" if self.allow_clause_lowercase else "Velocity is constant"
        return None

    def _detect_pythagorean_triad(self, items: list[ExprNode]) -> bool:
        letters: set[str] = set()
        for it in items:
            if isinstance(it, PowerNode) and isinstance(it.base, SymbolNode) and it.base.style == "plain":
                letters.add(it.base.name)
            elif isinstance(it, SymbolNode) and it.style == "plain":
                letters.add(it.name)
        return len(letters) >= 2 and letters.issubset({"a", "b", "c"})

    def _render_expr_sequence(self, items: list[ExprNode], *, force_upper_abc: bool | None = None) -> str:
        # Collapse inline infix `A / B` into a structured FractionNode first!
        collapsed: list[ExprNode] = []
        idx = 0
        while idx < len(items):
            if (
                isinstance(items[idx], OperatorNode)
                and items[idx].op == "/"
                and collapsed
                and idx + 1 < len(items)
            ):
                num_node = collapsed.pop()
                den_node = items[idx + 1]
                collapsed.append(FractionNode(numerator=num_node, denominator=den_node))
                idx += 2
                continue
            collapsed.append(items[idx])
            idx += 1

        use_upper_abc = self._detect_pythagorean_triad(collapsed) if force_upper_abc is None else force_upper_abc
        parts: list[str] = []
        for i, item in enumerate(collapsed):
            prev_item = collapsed[i - 1] if i > 0 else None
            next_item = collapsed[i + 1] if i + 1 < len(collapsed) else None

            if isinstance(item, BigOpNode) and item.body is None and next_item is not None and not isinstance(next_item, OperatorNode):
                # Attach remaining expression until binary relation/operator if sum/int
                body_items: list[ExprNode] = []
                j = i + 1
                while j < len(collapsed) and not (
                    isinstance(collapsed[j], OperatorNode) and collapsed[j].op in {"=", "<=>", "=>", "->", "<=", ">=", "!=", "approx", "<", ">"}
                ):
                    body_items.append(collapsed[j])
                    j += 1
                merged = BigOpNode(
                    op=item.op,
                    lower=item.lower,
                    upper=item.upper,
                    body=SequenceNode(tuple(body_items)),
                )
                parts.append(self._render_big_op(merged, use_upper_abc=use_upper_abc))
                # Advance by substituting remaining items directly
                if j < len(collapsed):
                    tail = self._render_expr_sequence(collapsed[j:])
                    if tail:
                        parts.append(tail)
                break

            if isinstance(item, OperatorNode):
                is_unary = item.op in {"-", "+"} and (prev_item is None or isinstance(prev_item, OperatorNode))
                parts.append(self._render_operator(item.op, is_unary=is_unary))
                continue

            # Implicit multiplication between adjacent operands (e.g. m a, 4 a c, a (b+c))
            if prev_item is not None and not isinstance(prev_item, OperatorNode):
                # Don't insert "times" before a function call parenthesis like f(x) or sin(theta)
                is_func_call = (
                    isinstance(prev_item, SymbolNode)
                    and prev_item.style in {"function", "plain"}
                    and prev_item.name in {"f", "g", "h", "p", "y"}
                    and isinstance(item, GroupNode)
                    and item.kind == "paren"
                ) or (isinstance(prev_item, SymbolNode) and prev_item.style == "function")
                # Also allow `dx`, `dt`, `dy` differentials to read smoothly without "multiplied by"
                is_differential = (
                    isinstance(prev_item, SymbolNode)
                    and prev_item.name == "d"
                    and isinstance(item, SymbolNode)
                    and len(item.name) == 1
                )
                # Number followed by variable like `2x` reads `2 x`, vector product `m \mathbf{a}` -> `m times vector a`
                is_num_var = isinstance(prev_item, NumberNode) and isinstance(item, SymbolNode)
                if is_func_call:
                    parts.append(self.lex.of_word)
                elif not is_differential and not is_num_var and not (
                    isinstance(prev_item, BigOpNode) or isinstance(item, OperatorNode)
                ):
                    # Implicit product between scalar/vector symbols when vector or compound group involved
                    if isinstance(item, (VectorNode, GroupNode, FractionNode, RootNode)):
                        parts.append(self.lex.times)

            parts.append(self._render_node(item, use_upper_abc=use_upper_abc))

        return " ".join(p for p in parts if p).replace(" ,", ",").strip()

    def _render_operator(self, op: str, *, is_unary: bool) -> str:
        if op == "-":
            return self.lex.negative if is_unary else self.lex.minus
        if op == "+":
            return "" if is_unary else self.lex.plus
        mapping = {
            "=": self.lex.equals,
            "approx": self.lex.approx,
            "!=": self.lex.not_equals,
            "<=": self.lex.less_equal,
            ">=": self.lex.greater_equal,
            "<": self.lex.less_than,
            ">": self.lex.greater_than,
            "pm": self.lex.plus_minus,
            "mp": self.lex.plus_minus,
            "*": self.lex.times,
            "cdot": self.lex.dot_product if False else self.lex.times,
            "->": self.lex.approaches,
            "=>": self.lex.implies,
            "<=>": self.lex.iff,
            "propto": self.lex.proportional_to,
            ",": ",",
            ";": ";",
            ":": ":",
        }
        return mapping.get(op, op)

    def _render_symbol(self, sym: SymbolNode, *, use_upper_abc: bool = False) -> str:
        if sym.style == "greek":
            if self.lang == "hi":
                return _HI_GREEK.get(sym.name, sym.name)
            if self.lang == "or":
                return _OR_GREEK.get(sym.name, sym.name)
            return sym.name
        if sym.style == "constant":
            if sym.name == "infinity":
                return self.lex.infinity
            if sym.name == "constant":
                return self.lex.constant_word
            return sym.name
        if sym.style == "text":
            return sym.name.strip()
        if sym.style == "function":
            return sym.name
        # Avoid TTS mispronouncing lowercase 'a' as indefinite article "uh"
        if sym.name == "a":
            return "A"
        if use_upper_abc and sym.name in {"a", "b", "c"}:
            return sym.name.upper()
        return sym.name

    def _render_node(self, node: ExprNode, *, use_upper_abc: bool = False) -> str:
        if isinstance(node, NumberNode):
            return node.value
        if isinstance(node, SymbolNode):
            return self._render_symbol(node, use_upper_abc=use_upper_abc)
        if isinstance(node, OperatorNode):
            return self._render_operator(node.op, is_unary=False)
        if isinstance(node, SequenceNode):
            return self._render_expr_sequence(list(node.items))
        if isinstance(node, VectorNode):
            inner_items = _flatten_items(node.inner)
            if len(inner_items) == 1 and isinstance(inner_items[0], SymbolNode):
                inner_txt = inner_items[0].name
            else:
                inner_txt = self._render_expr_sequence(inner_items)
            prefix = self.lex.unit_vector_prefix if node.is_unit else self.lex.vector_prefix
            return f"{prefix} {inner_txt}".strip()
        if isinstance(node, FractionNode):
            return self._render_fraction(node, use_upper_abc=use_upper_abc)
        if isinstance(node, PowerNode):
            return self._render_power(node, use_upper_abc=use_upper_abc)
        if isinstance(node, SubscriptNode):
            return self._render_subscript(node, use_upper_abc=use_upper_abc)
        if isinstance(node, RootNode):
            rad_txt = self._render_group_or_node(node.radicand, use_upper_abc=use_upper_abc)
            if node.degree is not None:
                deg_txt = self._render_node(node.degree, use_upper_abc=use_upper_abc).strip()
                if deg_txt == "3":
                    return f"{self.lex.cube_root_of} {rad_txt}"
                return f"{deg_txt} {self.lex.root_of} {rad_txt}"
            return f"{self.lex.square_root_of} {rad_txt}"
        if isinstance(node, GroupNode):
            inner_txt = self._render_node(node.inner, use_upper_abc=use_upper_abc)
            if node.kind == "abs":
                return f"{self.lex.magnitude_of} {inner_txt}"
            return f"{self.lex.quantity_open} {inner_txt}" if self._is_compound(node.inner) else inner_txt
        if isinstance(node, BigOpNode):
            return self._render_big_op(node, use_upper_abc=use_upper_abc)
        if isinstance(node, UnsupportedCommandNode):
            rendered_args = [self._render_node(arg, use_upper_abc=use_upper_abc) for arg in node.args]
            return " ".join(a for a in rendered_args if a).strip()
        return ""

    def _render_group_or_node(self, node: ExprNode, *, use_upper_abc: bool = False) -> str:
        if isinstance(node, GroupNode) and node.kind == "paren":
            return self._render_node(node.inner, use_upper_abc=use_upper_abc)
        return self._render_node(node, use_upper_abc=use_upper_abc)

    @staticmethod
    def _is_compound(node: ExprNode) -> bool:
        return any(isinstance(it, OperatorNode) and it.op in {"+", "-", "*", "/"} for it in _flatten_items(node))

    def _render_fraction(self, node: FractionNode, *, use_upper_abc: bool = False) -> str:
        num_items = _flatten_items(node.numerator)
        den_items = _flatten_items(node.denominator)
        if (
            self.lang == "en"
            and len(num_items) == 1
            and len(den_items) == 1
            and isinstance(num_items[0], NumberNode)
            and isinstance(den_items[0], NumberNode)
        ):
            common = _COMMON_FRACTIONS_EN.get((num_items[0].value, den_items[0].value))
            if common:
                return common

        num_txt = self._render_node(node.numerator, use_upper_abc=use_upper_abc)
        den_txt = self._render_node(node.denominator, use_upper_abc=use_upper_abc)
        if self._is_compound(node.numerator):
            num_txt = f"{self.lex.quantity_open} {num_txt}"
        if self._is_compound(node.denominator):
            den_txt = f"{self.lex.quantity_open} {den_txt}"
        return f"{num_txt} {self.lex.divided_by} {den_txt}".strip()

    def _render_power(self, node: PowerNode, *, use_upper_abc: bool = False) -> str:
        base_txt = self._render_node(node.base, use_upper_abc=use_upper_abc)
        exp_items = _flatten_items(node.exponent)
        if len(exp_items) == 1 and isinstance(exp_items[0], NumberNode):
            val = exp_items[0].value
            if val == "2":
                return f"{base_txt} {self.lex.squared}"
            if val == "3":
                return f"{base_txt} {self.lex.cubed}"
        exp_txt = self._render_node(node.exponent, use_upper_abc=use_upper_abc)
        return f"{base_txt} {self.lex.power_of} {exp_txt}".strip()

    def _render_subscript(self, node: SubscriptNode, *, use_upper_abc: bool = False) -> str:
        # Handle semantic F_{net}
        base_name, _ = _unwrap_vector_name(node.base)
        raw_sub = _extract_plain_text(node.subscript).strip()
        if base_name == "F" and raw_sub.lower() == "net" and self.lang == "en":
            return "net force"
        base_txt = self._render_node(node.base, use_upper_abc=use_upper_abc)
        if raw_sub.isdigit():
            spaced = " ".join(list(raw_sub))
            return f"{base_txt} {spaced}".strip()
        sub_txt = self._render_node(node.subscript, use_upper_abc=False)
        if len(sub_txt) == 1 and sub_txt.isalpha():
            return f"{base_txt} {self.lex.sub_word} {sub_txt}".strip()
        return f"{base_txt} {sub_txt}".strip()

    def _render_big_op(self, node: BigOpNode, *, use_upper_abc: bool = False) -> str:
        body_txt = self._render_node(node.body, use_upper_abc=use_upper_abc) if node.body is not None else ""
        if node.op == "sum" and node.lower is None and node.upper is None:
            if node.body is not None:
                body_items = _flatten_items(node.body)
                if len(body_items) == 1:
                    name, _ = _unwrap_vector_name(body_items[0])
                    if name == "F" and self.lang == "en":
                        return "the net force"
            return f"{self.lex.sum_of} {body_txt}".strip() if body_txt else self.lex.sum_of
        if node.op == "sum":
            parts = [self.lex.sum_from if node.lower else self.lex.sum_of]
            if node.lower is not None:
                parts.append(self._render_node(node.lower))
            if node.upper is not None:
                parts.append(f"{self.lex.to_word} {self._render_node(node.upper)}")
            if body_txt:
                parts.append(f"{self.lex.of_word} {body_txt}")
            return " ".join(parts).strip()
        if node.op == "prod":
            return f"{self.lex.product_of} {body_txt}".strip()
        if node.op == "int":
            parts = [self.lex.integral_from if (node.lower or node.upper) else self.lex.integral_of]
            if node.lower is not None:
                parts.append(self._render_node(node.lower))
            if node.upper is not None:
                parts.append(f"{self.lex.to_word} {self._render_node(node.upper)}")
            if body_txt:
                prefix = f"{self.lex.of_word} " if (node.lower or node.upper) else ""
                parts.append(f"{prefix}{body_txt}".strip())
            return " ".join(parts).strip()
        if node.op == "lim":
            lim_cond = self._render_node(node.lower) if node.lower is not None else ""
            if body_txt:
                return f"{self.lex.limit_as} {lim_cond} {self.lex.of_word} {body_txt}".strip()
            return f"{self.lex.limit_as} {lim_cond}".strip()
        return body_txt


# ---------------------------------------------------------------------------
# Public Math-to-Speech Preprocessor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MathSpeechSegment:
    """Single source-mapped segment showing original display text vs spoken text."""

    kind: Literal["prose", "inline_math", "display_math", "unicode_math"]
    display_text: str
    spoken_text: str


@dataclass(frozen=True)
class MathSpeechOutput:
    """Dual representation preserving display LaTeX and segmented natural speech."""

    display_text: str
    spoken_text: str
    speech_segments: list[str] = field(default_factory=list)
    parsed_spans: list[MathSpeechSegment] = field(default_factory=list)
    applied_rules: list[str] = field(default_factory=list)


_BARE_UNICODE_EQUATION_RE = re.compile(
    r"(?<![A-Za-z0-9/\\])"
    r"(?:"
    r"[∑∏∫√∇∂]\s*[^\n,.;:!?]{1,90}"
    r"|"
    r"[A-Za-zΑ-Ωα-ωΔ][A-Za-z0-9₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹]*(?:\s*[+\-*/×÷=≈≤≥≠⇔→∝]\s*[A-Za-z0-9Α-Ωα-ωΔ√∑∫(][^\n,.;:!?]{0,60}){1,6}"
    r")"
)
_STANDALONE_VAR_OP_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-zα-ωΑ-ΩΔ][₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹]*(?:\^[A-Za-z0-9{}\-]+)?)\s*(≈|≤|≥|≠|±|⇔|∝|×|÷)\s*([A-Za-z0-9α-ωΑ-ΩΔ√∞(][^\s,;]*)"
)


class MathToSpeechPreprocessor:
    """AST-backed Math-to-Speech preprocessor integrated before all TTS providers."""

    def convert_expression(
        self,
        expr: str,
        *,
        language_code: str = "en",
        allow_clause_lowercase: bool = False,
        ensure_terminal_period: bool = False,
    ) -> tuple[str, list[str]]:
        """Parse a single LaTeX/Unicode math expression into natural speech."""
        rules: list[str] = []
        tokens = _tokenize_math(expr)
        parser = _MathParser(tokens, raw_source=expr)
        ast = parser.parse()
        if parser.unsupported_commands:
            rules.append("mts_unsupported_latex_safe_fallback")
        if parser.had_malformed_syntax:
            rules.append("mts_malformed_latex_recovered")

        renderer = _SpeechRenderer(
            language_code=language_code,
            allow_clause_lowercase=allow_clause_lowercase,
        )
        spoken = renderer.render(ast)
        spoken = self._final_safety_cleanup(spoken)
        if not spoken:
            return "", rules

        if ensure_terminal_period and spoken[-1] not in {".", "!", "?", "।"}:
            spoken = f"{spoken}{get_lexicon(language_code).period}"
        return spoken, rules

    def process(self, text: str, *, language_code: str = "en") -> MathSpeechOutput:
        """Scan mixed prose + math without altering visual text, producing clean spoken prose."""
        raw = text or ""
        if not raw.strip():
            return MathSpeechOutput(display_text=raw, spoken_text="", speech_segments=[], applied_rules=[])

        spans = self._scan_regions(raw)
        applied_rules: list[str] = []
        built_parts: list[str] = []

        for idx, (kind, chunk) in enumerate(spans):
            if kind == "prose":
                processed_prose, prose_rules = self._convert_inline_unicode_math(chunk, language_code=language_code)
                applied_rules.extend(prose_rules)
                built_parts.append(processed_prose)
                continue

            prev_prose = "".join(built_parts)
            is_clause = self._should_lowercase_clause(prev_prose)
            standalone_math = (
                kind == "display_math"
                and self._is_standalone_context(spans, idx)
                and not is_clause
            )
            inner = self._strip_delimiters(chunk)
            spoken_expr, expr_rules = self.convert_expression(
                inner,
                language_code=language_code,
                allow_clause_lowercase=(is_clause and (kind == "inline_math" or not standalone_math)),
                ensure_terminal_period=standalone_math,
            )
            applied_rules.append(f"mts_{kind}")
            applied_rules.extend(expr_rules)

            # Capitalize standalone display equation cleanly only when terminating a block/sentence
            if kind == "display_math" and spoken_expr:
                if standalone_math:
                    spoken_expr = spoken_expr[0].upper() + spoken_expr[1:]
                if not prev_prose.strip():
                    built_parts.append(spoken_expr + " ")
                else:
                    stripped_prev = prev_prose.rstrip()
                    if standalone_math and stripped_prev and stripped_prev[-1] not in {".", "!", "?", "।", ":", ";", ","}:
                        built_parts.append(f": {spoken_expr}. ")
                    else:
                        if not prev_prose[-1].isspace():
                            built_parts.append(" ")
                        built_parts.append(f"{spoken_expr} ")
            else:
                # Check punctuation adjacency right after inline math
                next_chunk = spans[idx + 1][1] if idx + 1 < len(spans) and spans[idx + 1][0] == "prose" else ""
                has_trailing_punct = bool(next_chunk.lstrip() and next_chunk.lstrip()[0] in {".", ",", ";", ":", "!", "?", "।"})
                if not has_trailing_punct and self._is_only_math(spans) and spoken_expr and spoken_expr[-1] not in {".", "!", "?", "।"}:
                    spoken_expr = f"{spoken_expr}{get_lexicon(language_code).period}"
                if built_parts and built_parts[-1] and not built_parts[-1][-1].isspace():
                    built_parts.append(" ")
                built_parts.append(spoken_expr)

        combined = "".join(built_parts)
        combined = self._polish_spacing_and_punctuation(combined, language_code=language_code)
        segments = self.segment_speech(combined)
        return MathSpeechOutput(
            display_text=raw,
            spoken_text=combined,
            speech_segments=segments,
            parsed_spans=[],
            applied_rules=list(dict.fromkeys(applied_rules)),
        )

    @staticmethod
    def _is_only_math(spans: list[tuple[str, str]]) -> bool:
        non_empty = [(k, s) for k, s in spans if s.strip()]
        return len(non_empty) == 1 and non_empty[0][0] in {"inline_math", "display_math"}

    @staticmethod
    def _is_standalone_context(spans: list[tuple[str, str]], idx: int) -> bool:
        next_prose = spans[idx + 1][1] if idx + 1 < len(spans) else ""
        stripped = next_prose.lstrip()
        if not stripped:
            return True
        if stripped[0] in {",", ";", ")"} or stripped[0].islower():
            return False
        return True

    @staticmethod
    def _should_lowercase_clause(prev_text: str) -> bool:
        stripped = prev_text.rstrip()
        if not stripped:
            return False
        if stripped[-1] in {".", "!", "?", "।", "\n"}:
            return False
        if stripped[-1] in {",", ":"}:
            return True
        last_word = stripped.split()[-1].lower().strip(".,;:")
        return last_word in _CLAUSE_LOWER_TRIGGERS

    @staticmethod
    def _strip_delimiters(chunk: str) -> str:
        for open_d, close_d in (("\\(", "\\)"), ("\\[", "\\]"), ("$$", "$$"), ("$", "$")):
            if chunk.startswith(open_d):
                body = chunk[len(open_d) :]
                if close_d and body.endswith(close_d):
                    body = body[: -len(close_d)]
                return body.strip()
        return chunk.strip()

    @staticmethod
    def _looks_like_dollar_math(candidate: str) -> bool:
        body = candidate.strip()
        if not body or "\n" in body:
            return False
        # Avoid interpreting currency ranges like `$10 to $20` or `$100 and $200` as math
        if re.match(r"^\d[\d,.]*(?:\s+[A-Za-z]{2,})+", body):
            return False
        if re.match(r"^\d[\d,.]*$", body):
            return False
        if "\\" in body or "^" in body or "_" in body or "{" in body:
            return True
        if any(sym in body for sym in ("=", "+", "-", "*", "/", "<", ">", "≈", "≤", "≥", "≠", "∑", "∫", "√", "±")):
            return True
        # Short single variable / vector / function like `$x$` or `$f(x)$`
        if re.match(r"^[A-Za-zΑ-Ωα-ω](?:\([A-Za-z0-9,\s]+\))?$", body):
            return True
        return False

    def _scan_regions(self, text: str) -> list[tuple[Literal["prose", "inline_math", "display_math"], str]]:
        regions: list[tuple[Literal["prose", "inline_math", "display_math"], str]] = []
        n = len(text)
        i = 0
        prose_start = 0

        def _flush_prose(end_idx: int) -> None:
            nonlocal prose_start
            if end_idx > prose_start:
                regions.append(("prose", text[prose_start:end_idx]))
            prose_start = end_idx

        while i < n:
            # Skip escaped dollar `\$`
            if text.startswith("\\$", i):
                i += 2
                continue
            if text.startswith("\\[", i):
                _flush_prose(i)
                close = text.find("\\]", i + 2)
                if close != -1:
                    regions.append(("display_math", text[i : close + 2]))
                    i = close + 2
                else:
                    # Malformed unclosed `\[` -> safely consume to line/block end
                    nl = text.find("\n\n", i + 2)
                    end_pos = nl if nl != -1 else n
                    regions.append(("display_math", text[i:end_pos]))
                    i = end_pos
                prose_start = i
                continue
            if text.startswith("\\(", i):
                _flush_prose(i)
                close = text.find("\\)", i + 2)
                if close != -1:
                    regions.append(("inline_math", text[i : close + 2]))
                    i = close + 2
                else:
                    nl = text.find("\n", i + 2)
                    end_pos = nl if nl != -1 else n
                    regions.append(("inline_math", text[i:end_pos]))
                    i = end_pos
                prose_start = i
                continue
            if text.startswith("$$", i):
                _flush_prose(i)
                close = text.find("$$", i + 2)
                if close != -1:
                    regions.append(("display_math", text[i : close + 2]))
                    i = close + 2
                else:
                    regions.append(("display_math", text[i:]))
                    i = n
                prose_start = i
                continue
            if text[i] == "$":
                # Check if currency `$100` (digit immediately after `$` without operator or closing `$` with math)
                close = i + 1
                found_close = -1
                while close < n:
                    if text[close] == "\\" and close + 1 < n:
                        close += 2
                        continue
                    if text[close] == "\n":
                        break
                    if text[close] == "$":
                        found_close = close
                        break
                    close += 1
                if found_close != -1 and not text[i + 1].isspace() and not text[found_close - 1].isspace():
                    inner = text[i + 1 : found_close]
                    if self._looks_like_dollar_math(inner):
                        _flush_prose(i)
                        regions.append(("inline_math", text[i : found_close + 1]))
                        i = found_close + 1
                        prose_start = i
                        continue
                i += 1
                continue
            i += 1

        _flush_prose(n)
        return regions

    def _convert_inline_unicode_math(self, prose: str, *, language_code: str) -> tuple[str, list[str]]:
        """Safely convert bare Unicode equations/fractions outside delimiters without harming prose."""
        applied: list[str] = []

        # Protect URLs and markdown/citation noise first isn't needed here when called inside AcademicSpeechNormalizer,
        # but guard standalone direct calls against URLs (`https://...`) and SI units.
        protected: dict[str, str] = {}

        def _stash(match: re.Match[str]) -> str:
            key = f"__MTS_KEEP_{len(protected)}__"
            protected[key] = match.group(0)
            return key

        working = re.sub(
            r"https?://\S+|www\.\S+|\b(?:m/s²|m/s\^2|m/s|km/h|kg/m³|kg/m\^3|mol/L|kJ/mol|J/K|s⁻¹|m⁻¹)\b",
            _stash,
            prose,
        )

        # Bare Unicode summation/integral/root/equation spans (e.g. `∑F = 0 ⇔ v = constant`, `F12 = −F21`)
        def _replace_bare_eq(match: re.Match[str]) -> str:
            snippet = match.group(0)
            # Avoid corrupting hyphenated English prose (`non-zero`, `well-known`, `action-reaction`)
            if "-" in snippet and not any(op in snippet for op in ("=", "≈", "≤", "≥", "≠", "⇔", "→", "∑", "∏", "∫", "√", "²", "³", "^")):
                return snippet
            # Require at least one math signal beyond plain words/slashes like `and/or`
            has_math_signal = any(
                ch in snippet
                for ch in ("=", "≈", "≤", "≥", "≠", "⇔", "→", "∝", "±", "×", "÷", "∑", "∏", "∫", "√", "^", "²", "³", "⁰", "¹", "₀", "₁", "₂", "−")
            ) or bool(re.search(r"(?<![A-Za-z])[A-Za-z]\s*/\s*[A-Za-z](?![A-Za-z])", snippet))
            if not has_math_signal:
                return snippet
            # Also ignore multi-word English prose accidentally bridged by `/` (e.g. `input/output`)
            if "/" in snippet and "=" not in snippet and not any(
                c in snippet for c in ("∑", "∫", "√", "Δ", "π", "θ", "²", "³", "^")
            ):
                if re.search(r"[A-Za-z]{3,}\s*/\s*[A-Za-z]{3,}", snippet):
                    return snippet
            equation_text = snippet
            prose_tail = ""
            tail_match = re.search(
                r"\s+(?:is|are|was|were|remains|becomes)\s+(?!constant\b)[a-z][a-z -]*$",
                snippet,
                flags=re.IGNORECASE,
            )
            if tail_match:
                equation_text = snippet[: tail_match.start()].rstrip()
                prose_tail = snippet[tail_match.start() :]
            spoken, rules = self.convert_expression(
                equation_text,
                language_code=language_code,
                allow_clause_lowercase=False,
                ensure_terminal_period=False,
            )
            if not spoken:
                return snippet
            applied.append("mts_unicode_equation")
            applied.extend(rules)
            return f"{spoken}{prose_tail}"

        working = _BARE_UNICODE_EQUATION_RE.sub(_replace_bare_eq, working)

        # Catch remaining isolated `a/b` single-symbol fractions inside prose (`\pi/2`, `F/m`)
        def _replace_bare_frac(match: re.Match[str]) -> str:
            num, den = match.group(1), match.group(2)
            # Keep `km/h` etc. protected; only 1-char Latin/Greek numerator & denominator
            spoken, rules = self.convert_expression(
                f"\\frac{{{num}}}{{{den}}}",
                language_code=language_code,
            )
            if not spoken:
                return match.group(0)
            applied.append("mts_inline_fraction")
            applied.extend(rules)
            return spoken

        working = re.sub(r"(?<![A-Za-z0-9_])([A-Za-zα-ωΑ-ΩπθΔ])\s*/\s*([A-Za-z0-9α-ωΑ-ΩπθΔ])(?![A-Za-z0-9_])", _replace_bare_frac, working)

        # Standalone Unicode math operators/Greek tokens (e.g. `x ≈ y`, `α + β`)
        def _replace_var_op(match: re.Match[str]) -> str:
            spoken, rules = self.convert_expression(match.group(0), language_code=language_code)
            if not spoken:
                return match.group(0)
            applied.append("mts_unicode_operator")
            applied.extend(rules)
            return spoken

        working = _STANDALONE_VAR_OP_RE.sub(_replace_var_op, working)

        # Standalone Greek characters in prose
        for sym, name in _UNICODE_GREEK.items():
            if sym in working:
                spoken_name = name
                if language_code.startswith("hi"):
                    spoken_name = _HI_GREEK.get(name, name)
                elif language_code.startswith("or"):
                    spoken_name = _OR_GREEK.get(name, name)
                working = working.replace(sym, f" {spoken_name} ")
                applied.append(f"mts_greek_{name}")

        # Remaining stray bare mathematical operators in prose (only true math symbols, never hyphens/slashes!)
        bare_ops = {
            "≈": f" {get_lexicon(language_code).approx} ",
            "≤": f" {get_lexicon(language_code).less_equal} ",
            "≥": f" {get_lexicon(language_code).greater_equal} ",
            "≠": f" {get_lexicon(language_code).not_equals} ",
            "±": f" {get_lexicon(language_code).plus_minus} ",
            "→": f" {get_lexicon(language_code).approaches} ",
            "⇔": f" {get_lexicon(language_code).iff} ",
            "∞": f" {get_lexicon(language_code).infinity} ",
            "×": f" {get_lexicon(language_code).times} ",
            "÷": f" {get_lexicon(language_code).divided_by} ",
        }
        for sym, repl in bare_ops.items():
            if sym in working:
                working = working.replace(sym, repl)
                applied.append("mts_unicode_symbol")

        for key, orig in protected.items():
            working = working.replace(key, orig)

        return working, list(dict.fromkeys(applied))

    @staticmethod
    def _final_safety_cleanup(spoken: str) -> str:
        # Ensure zero raw LaTeX delimiters, braces, or backslashes escape to TTS
        cleaned = spoken.replace("\\", " ").replace("{", " ").replace("}", " ").replace("^", " ").replace("_", " ")
        cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
        return " ".join(cleaned.split()).strip()

    @staticmethod
    def _polish_spacing_and_punctuation(text: str, *, language_code: str) -> str:
        cleaned = text.replace("\\(", " ").replace("\\)", " ").replace("\\[", " ").replace("\\]", " ")
        # Preserve escaped currency `\$` as `$`
        cleaned = cleaned.replace("\\$", "$")
        if language_code.startswith("hi"):
            cleaned = re.sub(r"\s+है\s+(?=(?:होता|होती|हैं|है)(?=\s|$|[.,।]))", " ", cleaned)
        cleaned = re.sub(r"\s+([.,;:!?।])", r"\1", cleaned)
        cleaned = re.sub(r"([.,;:!?।])\1+", r"\1", cleaned)
        cleaned = re.sub(r"\.\s*,", ",", cleaned)
        cleaned = re.sub(r":\s*\.", ".", cleaned)
        return " ".join(cleaned.split()).strip()

    @staticmethod
    def segment_speech(spoken_text: str, *, max_segment_chars: int = 240) -> list[str]:
        """Split long spoken explanations/equations into natural segments preserving reading order."""
        clean = " ".join((spoken_text or "").split()).strip()
        if not clean:
            return []
        if len(clean) <= max_segment_chars:
            return [clean]

        # First split by sentence boundaries (preserving punctuation)
        raw_sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?।])\s+", clean)
            if s.strip()
        ]
        segments: list[str] = []

        for sent in raw_sentences:
            if len(sent) <= max_segment_chars:
                segments.append(sent)
                continue
            # Split long multi-term equation / sentence along natural clause separators
            clauses = [
                c.strip()
                for c in re.split(
                    r"(?<=[,;:])\s+|\s+(?=(?:if and only if|equals|बराबर|ସମାନ)\b)",
                    sent,
                )
                if c.strip()
            ]
            current = ""
            for clause in clauses:
                if len(clause) > max_segment_chars:
                    if current:
                        segments.append(current)
                        current = ""
                    # Final word-boundary split keeping phrases intact where possible
                    words = clause.split(" ")
                    buf = ""
                    for w in words:
                        if buf and len(buf) + 1 + len(w) > max_segment_chars:
                            segments.append(buf)
                            buf = w
                        else:
                            buf = f"{buf} {w}".strip()
                    if buf:
                        segments.append(buf)
                elif current and len(current) + 1 + len(clause) > max_segment_chars:
                    segments.append(current)
                    current = clause
                else:
                    current = f"{current} {clause}".strip()
            if current:
                segments.append(current)

        return segments


_DEFAULT_PREPROCESSOR = MathToSpeechPreprocessor()


def has_math_or_latex(text: str) -> bool:
    """Fast check used by direct TTS adapters to avoid touching ordinary plain prose."""
    if not text:
        return False
    return any(
        marker in text
        for marker in (
            "\\(",
            "\\[",
            "$$",
            "\\",
            "∑",
            "∫",
            "∏",
            "√",
            "≈",
            "≤",
            "≥",
            "≠",
            "⇔",
            "→",
            "²",
            "³",
            "⁰",
            "¹",
            "₀",
            "₁",
            "₂",
            "^",
            "Δ",
            "π",
            "θ",
            "α",
            "β",
            "γ",
            "ω",
            "λ",
            "μ",
            "σ",
        )
    ) or bool(re.search(r"\$[^$\n]+\$", text))


def preprocess_math_for_tts_provider(text: str, *, language_code: str = "en") -> str:
    """Idempotent entry point safe to invoke in both service and direct TTS adapters."""
    if not has_math_or_latex(text):
        return text
    return _DEFAULT_PREPROCESSOR.process(text, language_code=language_code).spoken_text or text
