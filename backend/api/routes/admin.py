"""Administrative endpoints restricted strictly to admin role."""

from fastapi import APIRouter, Depends, Query

from backend.api.dependencies import get_auth_service, require_admin
from backend.schemas.auth import AdminUserListResponse, UserResponse
from backend.services.auth.service import AuthService

router = APIRouter(prefix="/api/v1/admin", tags=["admin"])


@router.get("/users", response_model=AdminUserListResponse)
def list_users_admin(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _: UserResponse = Depends(require_admin),
    auth_service: AuthService = Depends(get_auth_service),
) -> AdminUserListResponse:
    """List registered user accounts (explicit `admin` role required)."""
    return auth_service.list_all_users_admin(limit=limit, offset=offset)
