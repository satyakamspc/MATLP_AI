"""Shared repository helpers preserving FK integrity during legacy test-mode runs."""

from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.models.auth import UserModel


def ensure_legacy_owner_if_allowed(
    session: Session,
    settings: Settings,
    owner_id: str | None,
) -> None:
    """Create a synthetic test user row ONLY when allow_legacy_header_auth=True in non-prod tests."""
    if not owner_id or not settings.allow_legacy_header_auth or settings.app_env.strip().lower() == "production":
        return
    if session.get(UserModel, owner_id) is None:
        session.add(
            UserModel(
                id=owner_id,
                email=f"{owner_id}@legacy-test.local",
                username=owner_id[:64],
                password_hash="!legacy_test_user!",
                role="user",
                is_active=True,
                is_verified=False,
            )
        )
        session.flush()
