"""Centralized authorization and safe cross-user access enforcement."""

from backend.core.exceptions import AuthorizationError, ResourceNotFoundError


def assert_resource_access(
    *,
    resource_owner_id: str | None,
    current_user_id: str | None,
    resource_name: str = "Resource",
    is_admin: bool = False,
    hide_inaccessible_as_404: bool = False,
) -> None:
    """Enforce owner-scoped access without leaking existence when hide_inaccessible_as_404=True."""
    if is_admin:
        return
    if resource_owner_id is not None and current_user_id != resource_owner_id:
        if hide_inaccessible_as_404:
            raise ResourceNotFoundError(f"{resource_name} not found")
        raise AuthorizationError(f"Not authorized to access this {resource_name.lower()}.")
