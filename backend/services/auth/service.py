"""Authentication service implementing registration, login, Argon2id, JWT, and refresh rotation."""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from backend.core.config import Settings
from backend.core.exceptions import AuthenticationError, ConflictError
from backend.core.logging import get_logger
from backend.db.base import utc_now
from backend.db.session import DatabaseManager
from backend.models.auth import RefreshTokenModel, UserModel
from backend.repositories.auth_repo import RefreshTokenRepository, UserRepository
from backend.schemas.auth import (
    AdminUserListResponse,
    ChangePasswordRequest,
    LoginRequest,
    RegisterRequest,
    SessionInfo,
    SessionListResponse,
    TokenResponse,
    UpdateProfileRequest,
    UserResponse,
    UserRole,
)
from backend.services.auth.security import (
    JwtManager,
    PasswordHasher,
    generate_refresh_token_secret,
    hash_refresh_token,
    normalize_email,
    validate_password_strength,
)

logger = get_logger(__name__)


class AuthService:
    """Handles user lifecycle, credential validation, JWT minting, and refresh-token rotation."""

    def __init__(self, *, settings: Settings, db: DatabaseManager) -> None:
        self.settings = settings
        self.db = db
        self.hasher = PasswordHasher()
        self.jwt = JwtManager(settings)

    def register(self, request: RegisterRequest) -> UserResponse:
        norm_email = normalize_email(str(request.email))
        validate_password_strength(request.password)

        with self.db.session_scope() as session:
            user_repo = UserRepository(session)
            if user_repo.get_by_email(norm_email) is not None:
                raise ConflictError("An account with this email already exists.", code="duplicate_email")
            if request.username and user_repo.get_by_username(request.username) is not None:
                raise ConflictError("Username is already taken.", code="duplicate_username")

            user = UserModel(
                id=f"usr_{uuid4().hex[:12]}",
                email=norm_email,
                username=request.username,
                full_name=request.full_name.strip() if request.full_name else None,
                password_hash=self.hasher.hash_password(request.password),
                role=UserRole.USER.value,  # Admin cannot be self-assigned via public signup
                is_active=True,
                is_verified=False,
            )
            user_repo.create(user)
            logger.info("Registered user %s", user.id)
            return self._to_user_response(user)

    def login(
        self,
        request: LoginRequest,
        *,
        user_agent: str | None = None,
        ip_address: str | None = None,
    ) -> TokenResponse:
        norm_email = normalize_email(str(request.email))

        with self.db.session_scope() as session:
            user_repo = UserRepository(session)
            token_repo = RefreshTokenRepository(session)
            user = user_repo.get_by_email(norm_email)

            if user is None or not user.is_active or not self.hasher.verify_password(request.password, user.password_hash):
                raise AuthenticationError("Invalid email or password.", code="invalid_credentials")

            if self.hasher.needs_rehash(user.password_hash):
                user.password_hash = self.hasher.hash_password(request.password)

            now = utc_now()
            user.last_login_at = now
            session.flush()

            access_token, ttl_sec = self.jwt.create_access_token(user_id=user.id, role=user.role)
            raw_refresh = generate_refresh_token_secret()
            family = f"fam_{uuid4().hex[:12]}"
            refresh_row = RefreshTokenModel(
                id=f"rt_{uuid4().hex[:12]}",
                user_id=user.id,
                token_family=family,
                jti=f"rtj_{uuid4().hex[:12]}",
                token_hash=hash_refresh_token(raw_refresh),
                issued_at=now,
                expires_at=now + timedelta(days=self.settings.jwt_refresh_token_expire_days),
                user_agent=(user_agent or "")[:500] or None,
                ip_address=(ip_address or "")[:64] or None,
            )
            token_repo.create(refresh_row)
            logger.info("User %s authenticated cleanly", user.id)
            return TokenResponse(
                access_token=access_token,
                refresh_token=raw_refresh,
                expires_in_seconds=ttl_sec,
                user=self._to_user_response(user),
            )

    def refresh(
        self,
        raw_refresh_token: str,
        *,
        user_agent: str | None = None,
        ip_address: str | None = None,
    ) -> TokenResponse:
        if not raw_refresh_token or not raw_refresh_token.strip():
            raise AuthenticationError("Refresh token is required.", code="missing_refresh_token")

        digest = hash_refresh_token(raw_refresh_token.strip())
        now = utc_now()

        with self.db.session_scope() as session:
            token_repo = RefreshTokenRepository(session)
            user_repo = UserRepository(session)
            stored = token_repo.get_by_hash(digest)
            if stored is None:
                raise AuthenticationError("Invalid refresh token.", code="invalid_refresh_token")

            if stored.revoked_at is not None:
                # Token reuse detected -> revoke entire token family immediately
                token_repo.revoke_family(stored.token_family, when=now)
                session.commit()
                raise AuthenticationError(
                    "Refresh token reuse detected; session family revoked.",
                    code="refresh_token_reused",
                )

            exp_utc = (
                stored.expires_at.replace(tzinfo=timezone.utc)
                if stored.expires_at.tzinfo is None
                else stored.expires_at
            )
            if exp_utc <= now:
                stored.revoked_at = now
                session.commit()
                raise AuthenticationError("Refresh token has expired.", code="refresh_token_expired")

            user = user_repo.get_by_id(stored.user_id)
            if user is None or not user.is_active:
                raise AuthenticationError("User account is inactive.", code="inactive_user")

            new_id = f"rt_{uuid4().hex[:12]}"
            stored.revoked_at = now
            stored.replaced_by_id = new_id

            raw_next = generate_refresh_token_secret()
            next_row = RefreshTokenModel(
                id=new_id,
                user_id=user.id,
                token_family=stored.token_family,
                jti=f"rtj_{uuid4().hex[:12]}",
                token_hash=hash_refresh_token(raw_next),
                issued_at=now,
                expires_at=now + timedelta(days=self.settings.jwt_refresh_token_expire_days),
                user_agent=(user_agent or "")[:500] or None,
                ip_address=(ip_address or "")[:64] or None,
            )
            token_repo.create(next_row)

            access_token, ttl_sec = self.jwt.create_access_token(user_id=user.id, role=user.role)
            return TokenResponse(
                access_token=access_token,
                refresh_token=raw_next,
                expires_in_seconds=ttl_sec,
                user=self._to_user_response(user),
            )

    def logout(
        self,
        *,
        user_id: str | None = None,
        raw_refresh_token: str | None = None,
        revoke_all: bool = False,
    ) -> dict[str, object]:
        now = utc_now()
        revoked_count = 0
        with self.db.session_scope() as session:
            token_repo = RefreshTokenRepository(session)
            if revoke_all and user_id:
                revoked_count = token_repo.revoke_all_for_user(user_id, when=now)
            elif raw_refresh_token:
                stored = token_repo.get_by_hash(hash_refresh_token(raw_refresh_token.strip()))
                if stored is not None and (user_id is None or stored.user_id == user_id):
                    revoked_count = token_repo.revoke_family(stored.token_family, when=now)
        return {"logged_out": True, "revoked_sessions": revoked_count}

    def change_password(self, user_id: str, request: ChangePasswordRequest) -> dict[str, object]:
        validate_password_strength(request.new_password)
        with self.db.session_scope() as session:
            user_repo = UserRepository(session)
            token_repo = RefreshTokenRepository(session)
            user = user_repo.get_by_id(user_id)
            if user is None or not user.is_active:
                raise AuthenticationError("User not found or inactive.", code="unauthorized")
            if not self.hasher.verify_password(request.current_password, user.password_hash):
                raise AuthenticationError("Current password is incorrect.", code="invalid_credentials")
            user.password_hash = self.hasher.hash_password(request.new_password)
            revoked = token_repo.revoke_all_for_user(user.id)
            return {"password_changed": True, "revoked_sessions": revoked}

    def authenticate_access_token(self, token: str) -> UserResponse:
        claims = self.jwt.decode_access_token(token)
        with self.db.session_scope() as session:
            user = UserRepository(session).get_by_id(claims.user_id)
            if user is None or not user.is_active:
                raise AuthenticationError("User account is inactive or missing.", code="unauthorized")
            return self._to_user_response(user)

    def get_profile(self, user_id: str) -> UserResponse:
        with self.db.session_scope() as session:
            user = UserRepository(session).get_by_id(user_id)
            if user is None or not user.is_active:
                raise AuthenticationError("User not found.", code="unauthorized")
            return self._to_user_response(user)

    def update_profile(self, user_id: str, request: UpdateProfileRequest) -> UserResponse:
        with self.db.session_scope() as session:
            user = UserRepository(session).get_by_id(user_id)
            if user is None or not user.is_active:
                raise AuthenticationError("User not found.", code="unauthorized")
            if request.full_name is not None:
                user.full_name = request.full_name.strip() or None
            if request.preferences is not None:
                merged = dict(user.preferences or {})
                merged.update(request.preferences)
                user.preferences = merged
            session.flush()
            return self._to_user_response(user)

    def list_sessions(self, user_id: str) -> SessionListResponse:
        with self.db.session_scope() as session:
            rows = RefreshTokenRepository(session).list_active_for_user(user_id)
            sessions = [
                SessionInfo(
                    session_id=r.id,
                    issued_at=r.issued_at,
                    expires_at=r.expires_at,
                    user_agent=r.user_agent,
                    ip_address=r.ip_address,
                )
                for r in rows
            ]
            return SessionListResponse(sessions=sessions, total=len(sessions))

    def revoke_session(self, user_id: str, session_id: str) -> dict[str, object]:
        with self.db.session_scope() as session:
            repo = RefreshTokenRepository(session)
            row = repo.get_by_id_for_user(session_id, user_id)
            if row is None:
                return {"revoked": False, "revoked_count": 0}
            count = repo.revoke_family(row.token_family)
            return {"revoked": count > 0, "revoked_count": count}

    def list_all_users_admin(self, *, limit: int = 50, offset: int = 0) -> AdminUserListResponse:
        with self.db.session_scope() as session:
            rows, total = UserRepository(session).list_users(limit=limit, offset=offset)
            return AdminUserListResponse(
                users=[self._to_user_response(u) for u in rows],
                total=total,
            )

    def ensure_legacy_test_user(self, user_id: str) -> UserResponse:
        """Used strictly when allow_legacy_header_auth=True in non-production test suites."""
        clean_id = user_id.strip()
        with self.db.session_scope() as session:
            repo = UserRepository(session)
            existing = repo.get_by_id(clean_id)
            if existing is not None:
                return self._to_user_response(existing)
            user = UserModel(
                id=clean_id,
                email=f"{clean_id}@legacy-test.local",
                username=clean_id,
                password_hash="!legacy_test_user!",
                role=UserRole.USER.value,
                is_active=True,
                is_verified=False,
            )
            repo.create(user)
            return self._to_user_response(user)

    @staticmethod
    def _to_user_response(user: UserModel) -> UserResponse:
        return UserResponse(
            id=user.id,
            email=user.email,
            username=user.username,
            full_name=user.full_name,
            role=UserRole(user.role),
            is_active=user.is_active,
            is_verified=user.is_verified,
            preferences=dict(user.preferences or {}),
            created_at=user.created_at,
            last_login_at=user.last_login_at,
        )
