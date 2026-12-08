"""Users and roles management (admin only). Backs the future admin UI section.

The SPA must not use /users as a page route: nginx/Vite proxy this prefix to the backend.
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

import users_service
from db import get_db
from models import User, UserCreate, UserOut, UserUpdate
from permissions import Action, Resource, permissions_of, require

router = APIRouter(
    prefix="/users",
    tags=["users"],
    dependencies=[Depends(require(Resource.USERS, Action.MANAGE))],
)


def _get_or_404(db: Session, user_id: int):
    user = users_service.get_by_id(db, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@router.get("/roles")
async def list_roles():
    """Available roles and their permissions, e.g. {"doctor": ["models:predict", ...]}."""
    return {
        role: permissions_of(role)
        for role in users_service.available_roles()
    }


@router.get("", response_model=list[UserOut])
async def list_users(db: Session = Depends(get_db)):
    return [users_service.to_dict(u) for u in users_service.list_users(db)]


@router.post("", response_model=UserOut, status_code=201)
async def create_user(payload: UserCreate, db: Session = Depends(get_db)):
    try:
        user = users_service.create_user(db, payload.email, payload.role, payload.name)
    except users_service.UserError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return users_service.to_dict(user)


@router.patch("/{user_id}", response_model=UserOut)
async def update_user(
    user_id: int,
    payload: UserUpdate,
    db: Session = Depends(get_db),
    current: User = Depends(require(Resource.USERS, Action.MANAGE)),
):
    user = _get_or_404(db, user_id)
    try:
        if payload.role is not None:
            users_service.set_role(db, user, payload.role)
        if payload.is_active is not None:
            if not payload.is_active and user.id == current.id:
                raise users_service.UserError("You can't deactivate yourself")
            users_service.set_active(db, user, payload.is_active)
    except users_service.UserError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return users_service.to_dict(user)


@router.delete("/{user_id}")
async def delete_user(
    user_id: int,
    db: Session = Depends(get_db),
    current: User = Depends(require(Resource.USERS, Action.MANAGE)),
):
    user = _get_or_404(db, user_id)
    if user.id == current.id:
        raise HTTPException(status_code=400, detail="You can't delete yourself")
    try:
        users_service.delete_user(db, user)
    except users_service.UserError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"message": "User deleted"}
