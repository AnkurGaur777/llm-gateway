import pytest
from fastapi import HTTPException

from gateway.auth import hash_api_key, verify_bearer_token


def test_verify_bearer_token_accepts_valid_key() -> None:
    """Verify a valid Bearer token passes and returns a short hashed key id."""
    keys = frozenset({"secret-key-1", "secret-key-2"})
    key_id = verify_bearer_token("Bearer secret-key-1", keys)

    assert key_id == hash_api_key("secret-key-1")
    assert key_id != "secret-key-1"
    assert len(key_id) == 12


@pytest.mark.parametrize(
    "header",
    [
        None,
        "",
        "Basic secret-key-1",
        "Bearer",
        "Bearer ",
        "Bearer wrong-key",
    ],
)
def test_verify_bearer_token_rejects_invalid_headers(header: str | None) -> None:
    """Verify missing, malformed, or unknown Bearer tokens return 401."""
    keys = frozenset({"secret-key-1"})
    with pytest.raises(HTTPException) as exc_info:
        verify_bearer_token(header, keys)
    assert exc_info.value.status_code == 401


def test_verify_bearer_token_rejects_when_no_keys_configured() -> None:
    """Verify authentication fails closed when no API keys are configured."""
    with pytest.raises(HTTPException) as exc_info:
        verify_bearer_token("Bearer anything", frozenset())
    assert exc_info.value.status_code == 401
