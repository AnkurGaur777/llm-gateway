import hashlib
import hmac

from fastapi import Header, HTTPException, status


def hash_api_key(api_key: str) -> str:
    """Return a short non-reversible identifier for an API key."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]


def verify_bearer_token(
    authorization: str | None, valid_keys: frozenset[str]
) -> str:
    """Validate an Authorization Bearer header and return the hashed key id."""
    if not authorization or not valid_keys:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    matched = any(hmac.compare_digest(token, key) for key in valid_keys)
    if not matched:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return hash_api_key(token)


def make_auth_dependency(valid_keys: frozenset[str]):
    """Build a FastAPI dependency that enforces Bearer API-key auth."""

    def _require_key(authorization: str | None = Header(default=None)) -> str:
        return verify_bearer_token(authorization, valid_keys)

    return _require_key
