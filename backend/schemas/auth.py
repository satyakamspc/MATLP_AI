"""Pydantic schemas for User registration, JWT authentication, sessions, and RBAC."""

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class UserRole(StrEnum):
    """Supported application roles (admin cannot be self-assigned)."""

    USER = "user"
    ADMIN = "admin"


class RegisterRequest(BaseModel):
    """Public registration payload (role field explicitly forbidden)."""

    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)
    full_name: str | None = Field(default=None, max_length=200)
    username: str | None = Field(default=None, min_length=3, max_length=64, pattern="^[a-zA-Z0-9_.-]+$")


class LoginRequest(BaseModel):
    """Email/password authentication payload."""

    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class RefreshRequest(BaseModel):
    """Refresh token rotation payload (cookie fallback supported)."""

    refresh_token: str | None = None


class LogoutRequest(BaseModel):
    """Logout payload revoking active refresh session."""

    refresh_token: str | None = None
    revoke_all: bool = False


class ChangePasswordRequest(BaseModel):
    """Password change request invalidating existing refresh sessions."""

    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=8, max_length=128)


class UserResponse(BaseModel):
    """Safe user profile representation (never exposes password hashes or secrets)."""

    id: str
    email: str
    username: str | None = None
    full_name: str | None = None
    role: UserRole
    is_active: bool
    is_verified: bool
    preferences: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    last_login_at: datetime | None = None


class TokenResponse(BaseModel):
    """Authentication token response returned on login and refresh."""

    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in_seconds: int
    user: UserResponse


class SessionInfo(BaseModel):
    """Active session summary excluding raw token secrets."""

    session_id: str
    issued_at: datetime
    expires_at: datetime
    user_agent: str | None = None
    ip_address: str | None = None


class SessionListResponse(BaseModel):
    """Active sessions for the authenticated user."""

    sessions: list[SessionInfo]
    total: int


class AdminUserListResponse(BaseModel):
    """Paginated user listing restricted to admin accounts."""

    users: list[UserResponse]
    total: int


class UpdateProfileRequest(BaseModel):
    """Profile & persistent preference updates for the authenticated user."""

    model_config = ConfigDict(extra="forbid")

    full_name: str | None = Field(default=None, max_length=200)
    preferences: dict[str, Any] | None = None
