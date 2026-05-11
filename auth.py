from pydantic import BaseModel, EmailStr, field_validator
from typing import Optional
import re


# ── Register ──────────────────────────
class RegisterRequest(BaseModel):
    name: str
    email: EmailStr
    password: str
    confirm_password: str

    @field_validator("name")
    @classmethod
    def name_not_empty(cls, v):
        if not v.strip():
            raise ValueError("Name cannot be empty")
        return v.strip()

    @field_validator("password")
    @classmethod
    def password_strong(cls, v):
        if len(v) < 8:
            raise ValueError("Password must be at least 8 characters")
        if not re.search(r"[A-Z]", v):
            raise ValueError("Must contain at least one uppercase letter")
        if not re.search(r"[0-9]", v):
            raise ValueError("Must contain at least one number")
        if not re.search(r"[^A-Za-z0-9]", v):
            raise ValueError("Must contain at least one special character (!@#$)")
        return v

    @field_validator("confirm_password")
    @classmethod
    def passwords_match(cls, v, info):
        if "password" in info.data and v != info.data["password"]:
            raise ValueError("Passwords do not match")
        return v


# ── Login ──────────────────────────────
class LoginRequest(BaseModel):
    email: EmailStr
    password: str


# ── Token Response ─────────────────────
class TokenResponse(BaseModel):
    access_token: str
    token_type: str
    name: str
    email: str


# ── User Response ──────────────────────
class UserResponse(BaseModel):
    id: int
    name: str
    email: str
    

    class Config:
        from_attributes = True