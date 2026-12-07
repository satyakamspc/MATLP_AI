"""Repositories for User accounts and rotating Refresh Tokens."""

from datetime import datetime

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from backend.db.base import utc_now
from backend.models.auth import RefreshTokenModel, UserModel


class UserRepository:
    """Parameterized CRUD for UserModel without exposing password hashes."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_by_id(self, user_id: str) -> UserModel | None:
        return self.session.get(UserModel, user_id)

    def get_by_email(self, normalized_email: str) -> UserModel | None:
        stmt = select(UserModel).where(UserModel.email == normalized_email)
        return self.session.execute(stmt).scalar_one_or_none()

    def get_by_username(self, username: str) -> UserModel | None:
        stmt = select(UserModel).where(UserModel.username == username)
        return self.session.execute(stmt).scalar_one_or_none()

    def create(self, user: UserModel) -> UserModel:
        self.session.add(user)
        self.session.flush()
        return user

    def list_users(self, *, limit: int = 50, offset: int = 0) -> tuple[list[UserModel], int]:
        total = self.session.query(UserModel).count()
        stmt = (
            select(UserModel)
            .order_by(UserModel.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        rows = list(self.session.execute(stmt).scalars().all())
        return rows, total


class RefreshTokenRepository:
    """Manages refresh token rotation, family revocation, and active session listing."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, token: RefreshTokenModel) -> RefreshTokenModel:
        self.session.add(token)
        self.session.flush()
        return token

    def get_by_hash(self, token_hash: str) -> RefreshTokenModel | None:
        stmt = select(RefreshTokenModel).where(RefreshTokenModel.token_hash == token_hash)
        return self.session.execute(stmt).scalar_one_or_none()

    def get_by_id_for_user(self, token_id: str, user_id: str) -> RefreshTokenModel | None:
        stmt = select(RefreshTokenModel).where(
            RefreshTokenModel.id == token_id,
            RefreshTokenModel.user_id == user_id,
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def list_active_for_user(self, user_id: str, now: datetime | None = None) -> list[RefreshTokenModel]:
        ts = now or utc_now()
        stmt = (
            select(RefreshTokenModel)
            .where(
                RefreshTokenModel.user_id == user_id,
                RefreshTokenModel.revoked_at.is_(None),
                RefreshTokenModel.expires_at > ts,
            )
            .order_by(RefreshTokenModel.issued_at.desc())
        )
        return list(self.session.execute(stmt).scalars().all())

    def revoke_family(self, token_family: str, *, when: datetime | None = None) -> int:
        ts = when or utc_now()
        stmt = (
            update(RefreshTokenModel)
            .where(
                RefreshTokenModel.token_family == token_family,
                RefreshTokenModel.revoked_at.is_(None),
            )
            .values(revoked_at=ts)
        )
        res = self.session.execute(stmt)
        return int(res.rowcount or 0)

    def revoke_all_for_user(self, user_id: str, *, when: datetime | None = None) -> int:
        ts = when or utc_now()
        stmt = (
            update(RefreshTokenModel)
            .where(
                RefreshTokenModel.user_id == user_id,
                RefreshTokenModel.revoked_at.is_(None),
            )
            .values(revoked_at=ts)
        )
        res = self.session.execute(stmt)
        return int(res.rowcount or 0)
