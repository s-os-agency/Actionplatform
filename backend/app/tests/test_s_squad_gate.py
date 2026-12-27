import asyncio
from types import SimpleNamespace

import pytest
from app.api.routes import s_squad as squad
from app.core.config import settings
from fastapi import HTTPException
from httpx import Request, Response
from pydantic import ValidationError


def make_response(status_code: int, body: object) -> Response:
    return Response(
        status_code=status_code,
        json=body,
        request=Request("POST", "https://registry.example/functions/v1/passport-gate"),
    )


def test_squad_request_rejects_client_asserted_secondary_validation() -> None:
    with pytest.raises(ValidationError):
        squad.SquadRequest.model_validate(
            {
                "task": "Review the plan",
                "action_id": "action-123",
                "secondary_validation": True,
            }
        )


@pytest.mark.parametrize("status_code", [400, 401, 403, 500])
def test_non_success_gate_response_never_becomes_an_allow(status_code: int) -> None:
    response = make_response(
        status_code,
        {"decision": "allow", "receipt_id": "receipt-123"},
    )

    with pytest.raises(HTTPException) as exc_info:
        squad.parse_gate_response(response)

    assert exc_info.value.status_code == 503


def test_gate_response_requires_a_json_object() -> None:
    with pytest.raises(HTTPException) as exc_info:
        squad.parse_gate_response(make_response(200, ["allow", "receipt-123"]))

    assert exc_info.value.status_code == 503


@pytest.mark.parametrize("receipt_id", [None, "", "   ", 17])
def test_allow_requires_a_nonempty_receipt(receipt_id: object) -> None:
    with pytest.raises(HTTPException) as exc_info:
        squad.parse_gate_response(
            make_response(200, {"decision": "allow", "receipt_id": receipt_id})
        )

    assert exc_info.value.status_code == 503


def test_deny_decision_remains_a_denial_without_receipt() -> None:
    decision, receipt_id = squad.parse_gate_response(
        make_response(200, {"decision": "deny", "reasons": ["paused"]})
    )

    assert decision["decision"] == "deny"
    assert receipt_id is None


def test_route_forwards_secondary_validation_as_false(monkeypatch: pytest.MonkeyPatch) -> None:
    posted_payloads: list[dict[str, object]] = []

    class FakeAsyncClient:
        async def __aenter__(self) -> "FakeAsyncClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(
            self,
            _url: str,
            *,
            headers: dict[str, str],
            json: dict[str, object],
        ) -> Response:
            assert headers["Authorization"] == "Bearer test-service-role-key"
            posted_payloads.append(json)
            return make_response(
                200,
                {"decision": "allow", "receipt_id": "receipt-123"},
            )

    async def active_passport(
        _client: object, _passport_id: str, _seat_id: str
    ) -> str:
        return "active"

    monkeypatch.setattr(squad, "passport_status", active_passport)
    monkeypatch.setattr(squad.httpx, "AsyncClient", lambda **_: FakeAsyncClient())
    monkeypatch.setattr(settings, "S_PASSPORT_URL", "https://registry.example")
    monkeypatch.setattr(settings, "S_PASSPORT_SERVICE_ROLE_KEY", "test-service-role-key")
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", None)

    body = squad.SquadRequest(task="Review the plan", action_id="action-123")
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            squad.run_squad_seat(
                "engineering-integration",
                body,
                SimpleNamespace(is_superuser=True),  # type: ignore[arg-type]
            )
        )

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == "AI service not configured"
    assert posted_payloads[0]["secondary_validation"] is False


def test_route_fails_closed_on_non_success_allow_response(monkeypatch: pytest.MonkeyPatch) -> None:
    model_calls = 0

    def reject_model_call() -> None:
        nonlocal model_calls
        model_calls += 1
        raise AssertionError("model must not run after a non-success gate response")

    class FakeAsyncClient:
        async def __aenter__(self) -> "FakeAsyncClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(
            self,
            _url: str,
            *,
            headers: dict[str, str],
            json: dict[str, object],
        ) -> Response:
            assert headers["Authorization"] == "Bearer test-service-role-key"
            return make_response(
                500,
                {"decision": "allow", "receipt_id": "receipt-123"},
            )

    async def active_passport(
        _client: object, _passport_id: str, _seat_id: str
    ) -> str:
        return "active"

    monkeypatch.setattr(squad, "passport_status", active_passport)
    monkeypatch.setattr(squad.httpx, "AsyncClient", lambda **_: FakeAsyncClient())
    monkeypatch.setattr(settings, "S_PASSPORT_URL", "https://registry.example")
    monkeypatch.setattr(settings, "S_PASSPORT_SERVICE_ROLE_KEY", "test-service-role-key")
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "configured-for-test")
    monkeypatch.setattr(squad, "get_anthropic_client", reject_model_call)

    body = squad.SquadRequest(task="Review the plan", action_id="action-123")
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            squad.run_squad_seat(
                "engineering-integration",
                body,
                SimpleNamespace(is_superuser=True),  # type: ignore[arg-type]
            )
        )

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == "Passport authority gate unavailable"
    assert model_calls == 0
