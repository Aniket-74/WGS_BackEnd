"""
==============================================================================
  Users Router — /api/users
==============================================================================
  Endpoints for user registration, listing, lookup, login, and deletion.
==============================================================================
"""

import logging
from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db import crud
from app.db.schemas import UserCreate, UserOut, LoginRequest

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/users", tags=["Users"])


# ── Register ─────────────────────────────────────────────────────────────

@router.post(
    "/register",
    response_model=UserOut,
    status_code=201,
    summary="Register a new user",
)
async def register_user(
    data: UserCreate,
    db: Session = Depends(get_db),
):
    """
    Create a new user account.

    The password is hashed before storage — plaintext is never saved.
    Returns the created user (password excluded).
    """
    try:
        user = crud.create_user(db, data)
        return UserOut.model_validate(user)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))


# ── Login (authenticate) ─────────────────────────────────────────────────

@router.post(
    "/login",
    response_model=UserOut,
    summary="Authenticate user",
)
async def login(
    data: LoginRequest,
    db: Session = Depends(get_db),
):
    """
    Verify email and password.

    Returns the user record if credentials are valid, 401 otherwise.
    """
    user = crud.authenticate_user(db, data.email, data.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    return UserOut.model_validate(user)


# ── List all users ───────────────────────────────────────────────────────

@router.get(
    "",
    response_model=list[UserOut],
    summary="List all users",
)
async def list_users(
    skip: int = 0,
    limit: int = 50,
    db: Session = Depends(get_db),
):
    """Retrieve all registered users (newest first)."""
    return [UserOut.model_validate(u) for u in crud.get_all_users(db, skip, limit)]


# ── Get user by ID ───────────────────────────────────────────────────────

@router.get(
    "/{user_id}",
    response_model=UserOut,
    summary="Get user by ID",
)
async def get_user(
    user_id: int,
    db: Session = Depends(get_db),
):
    """Retrieve a single user by their ID."""
    user = crud.get_user_by_id(db, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found.")
    return UserOut.model_validate(user)


# ── Delete user ──────────────────────────────────────────────────────────

@router.delete(
    "/{user_id}",
    summary="Delete a user",
)
async def delete_user(
    user_id: int,
    db: Session = Depends(get_db),
):
    """Delete a user account by ID."""
    deleted = crud.delete_user(db, user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found.")
    return {"success": True, "message": f"User {user_id} deleted."}
