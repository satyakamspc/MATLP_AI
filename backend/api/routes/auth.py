"""Authentication endpoints: register, login, refresh rotation, logout, profile, and sessions."""

from fastapi import APIRouter, Cookie, Depends, Request, Response, status

from backend.api.dependencies import (
    get_app_settings,
    get_auth_service,
    get_current_user,
    rate_limit_auth_dep,
)
from backend.core.config import Settings
from backend.core.exceptions import AuthenticationError
from backend.core.security_middleware import validate_identifier
from backend.schemas.auth import (
    ChangePasswordRequest,
    LoginRequest,
    LogoutRequest,
    RefreshRequest,
    RegisterRequest,
    SessionListResponse,
    TokenResponse,
    UpdateProfileRequest,
    UserResponse,
)
from backend.services.auth.service import AuthService

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


def _set_refresh_cookie(response: Response, refresh_token: str, settings: Settings) -> None:
    response.set_cookie(
        key=settings.refresh_cookie_name,
        value=refresh_token,
        httponly=True,
        secure=settings.refresh_cookie_secure,
        samesite=settings.refresh_cookie_samesite,
        max_age=settings.jwt_refresh_token_expire_days * 86400,
        path="/api/v1/auth",
    )


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_auth_dep)],
)
def register_user(
    request: RegisterRequest,
    auth_service: AuthService = Depends(get_auth_service),
) -> UserResponse:
    """Register a new local account with Argon2id password hashing and default `user` role."""
    return auth_service.register(request)


@router.post("/login", response_model=TokenResponse, dependencies=[Depends(rate_limit_auth_dep)])
def login_user(
    request: LoginRequest,
    http_request: Request,
    response: Response,
    settings: Settings = Depends(get_app_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> TokenResponse:
    """Authenticate credentials and issue short-lived JWT access token + rotating refresh token."""
    tokens = auth_service.login(
        request,
        user_agent=http_request.headers.get("user-agent"),
        ip_address=http_request.client.host if http_request.client else None,
    )
    _set_refresh_cookie(response, tokens.refresh_token, settings)
    return tokens


@router.post("/refresh", response_model=TokenResponse, dependencies=[Depends(rate_limit_auth_dep)])
def refresh_tokens(
    http_request: Request,
    response: Response,
    request: RefreshRequest | None = None,
    cookie_refresh: str | None = Cookie(default=None, alias="matlp_refresh_token"),
    settings: Settings = Depends(get_app_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> TokenResponse:
    """Rotate refresh token, detect reuse, and issue a fresh JWT access token."""
    raw = (request.refresh_token if request and request.refresh_token else None) or cookie_refresh
    if not raw:
        raise AuthenticationError("Refresh token is required.", code="missing_refresh_token")

    # CSRF origin check when relying solely on HttpOnly cookie
    if (request is None or not request.refresh_token) and cookie_refresh:
        origin = http_request.headers.get("origin")
        if origin and origin not in settings.cors_allowed_origins:
            raise AuthenticationError("Cross-origin cookie refresh blocked.", code="csrf_origin_mismatch")

    tokens = auth_service.refresh(
        raw,
        user_agent=http_request.headers.get("user-agent"),
        ip_address=http_request.client.host if http_request.client else None,
    )
    _set_refresh_cookie(response, tokens.refresh_token, settings)
    return tokens


@router.post("/logout")
def logout_user(
    response: Response,
    request: LogoutRequest | None = None,
    cookie_refresh: str | None = Cookie(default=None, alias="matlp_refresh_token"),
    current_user: UserResponse = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> dict[str, object]:
    """Revoke refresh token session(s) and clear HttpOnly refresh cookie."""
    raw = (request.refresh_token if request and request.refresh_token else None) or cookie_refresh
    res = auth_service.logout(
        user_id=current_user.id,
        raw_refresh_token=raw,
        revoke_all=bool(request.revoke_all) if request else False,
    )
    response.delete_cookie(key=settings.refresh_cookie_name, path="/api/v1/auth")
    return res


@router.get("/me", response_model=UserResponse)
def get_current_profile(
    current_user: UserResponse = Depends(get_current_user),
) -> UserResponse:
    """Return the authenticated user's profile without sensitive auth fields."""
    return current_user


@router.patch("/me", response_model=UserResponse)
def update_current_profile(
    request: UpdateProfileRequest,
    current_user: UserResponse = Depends(get_current_user),
    auth_service: AuthService = Depends(get_auth_service),
) -> UserResponse:
    """Update the authenticated user's display name and persistent preferences."""
    return auth_service.update_profile(current_user.id, request)


@router.post("/change-password", dependencies=[Depends(rate_limit_auth_dep)])
def change_password(
    request: ChangePasswordRequest,
    response: Response,
    current_user: UserResponse = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> dict[str, object]:
    """Change user password and invalidate all existing refresh sessions."""
    res = auth_service.change_password(current_user.id, request)
    response.delete_cookie(key=settings.refresh_cookie_name, path="/api/v1/auth")
    return res


@router.get("/sessions", response_model=SessionListResponse)
def list_active_sessions(
    current_user: UserResponse = Depends(get_current_user),
    auth_service: AuthService = Depends(get_auth_service),
) -> SessionListResponse:
    """List active unrevoked refresh sessions for the authenticated user."""
    return auth_service.list_sessions(current_user.id)


@router.delete("/sessions/{session_id}")
def revoke_session(
    session_id: str,
    current_user: UserResponse = Depends(get_current_user),
    auth_service: AuthService = Depends(get_auth_service),
) -> dict[str, object]:
    """Revoke one active session family belonging to the current user."""
    clean_id = validate_identifier(session_id, field_name="session_id")
    return auth_service.revoke_session(current_user.id, clean_id)
