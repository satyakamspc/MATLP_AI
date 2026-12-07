"""Argon2id password hashing, password policy enforcement, and JWT utilities."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import secrets
from uuid import uuid4

from argon2 import PasswordHasher as Argon2PasswordHasher
from argon2.exceptions import VerifyMismatchError, VerificationError
import jwt

from backend.core.config import Settings
from backend.core.exceptions import AuthenticationError, ExternalModelConfigurationError, ValidationError


def normalize_email(email: str) -> str:
    """Normalize email address consistently for unique indexing and lookup."""
    norm = email.strip().lower()
    if "@" not in norm or norm.startswith("@") or norm.endswith("@"):
        raise ValidationError("Invalid email address.", code="invalid_email")
    return norm


def validate_password_strength(password: str) -> None:
    """Require minimum length and mixed character classes without weak common defaults."""
    if len(password) < 8:
        raise ValidationError(
            "Password must be at least 8 characters long.",
            code="weak_password",
        )
    has_alpha = any(c.isalpha() for c in password)
    has_digit_or_sym = any(c.isdigit() or not c.isalnum() for c in password)
    if not (has_alpha and has_digit_or_sym):
        raise ValidationError(
            "Password must include letters and at least one number or special character.",
            code="weak_password",
        )


def hash_refresh_token(raw_token: str) -> str:
    """Compute irreversible SHA-256 digest of an opaque refresh token."""
    return sha256(raw_token.encode("utf-8")).hexdigest()


def generate_refresh_token_secret() -> str:
    """Generate a high-entropy random refresh token."""
    return secrets.token_urlsafe(48)


class PasswordHasher:
    """Argon2id password hasher with tuned local parameters and rehash support."""

    def __init__(self) -> None:
        self._hasher = Argon2PasswordHasher(
            time_cost=2,
            memory_cost=65536,
            parallelism=2,
            hash_len=32,
            salt_len=16,
        )

    def hash_password(self, plain_password: str) -> str:
        return self._hasher.hash(plain_password)

    def verify_password(self, plain_password: str, password_hash: str) -> bool:
        if not password_hash or password_hash.startswith("!"):
            return False
        try:
            return self._hasher.verify(password_hash, plain_password)
        except (VerifyMismatchError, VerificationError):
            return False

    def needs_rehash(self, password_hash: str) -> bool:
        try:
            return self._hasher.check_needs_rehash(password_hash)
        except Exception:
            return False


@dataclass(frozen=True)
class AccessTokenClaims:
    """Validated claims extracted from a JWT Bearer access token."""

    user_id: str
    role: str
    jti: str
    exp: datetime


class JwtManager:
    """Issues and validates signed short-lived JWT access tokens."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _require_secret(self) -> str:
        secret = self.settings.jwt_secret_key.get_secret_value() if self.settings.jwt_secret_key else ""
        if not secret.strip():
            raise ExternalModelConfigurationError(
                "JWT_SECRET_KEY is not configured. Set a strong secret in .env before using authentication.",
                code="jwt_secret_not_configured",
            )
        return secret

    def create_access_token(self, *, user_id: str, role: str) -> tuple[str, int]:
        secret = self._require_secret()
        now = datetime.now(timezone.utc)
        expires_delta = timedelta(minutes=self.settings.jwt_access_token_expire_minutes)
        exp = now + expires_delta
        payload = {
            "sub": user_id,
            "role": role,
            "type": "access",
            "jti": f"tok_{uuid4().hex}",
            "iss": self.settings.jwt_issuer,
            "aud": self.settings.jwt_audience,
            "iat": int(now.timestamp()),
            "exp": int(exp.timestamp()),
        }
        encoded = jwt.encode(payload, secret, algorithm=self.settings.jwt_algorithm)
        return encoded, int(expires_delta.total_seconds())

    def decode_access_token(self, token: str) -> AccessTokenClaims:
        secret = self._require_secret()
        try:
            payload = jwt.decode(
                token,
                secret,
                algorithms=[self.settings.jwt_algorithm],
                issuer=self.settings.jwt_issuer,
                audience=self.settings.jwt_audience,
                options={"require": ["sub", "role", "type", "exp", "iat", "iss", "aud"]},
            )
        except jwt.ExpiredSignatureError as exc:
            raise AuthenticationError("Access token has expired.", code="token_expired") from exc
        except jwt.InvalidTokenError as exc:
            raise AuthenticationError("Invalid authentication token.", code="invalid_token") from exc

        if payload.get("type") != "access":
            raise AuthenticationError("Invalid token type.", code="invalid_token")

        return AccessTokenClaims(
            user_id=str(payload["sub"]),
            role=str(payload["role"]),
            jti=str(payload.get("jti") or ""),
            exp=datetime.fromtimestamp(int(payload["exp"]), tz=timezone.utc),
        )
