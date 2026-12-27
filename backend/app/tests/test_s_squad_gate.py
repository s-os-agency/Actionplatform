import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.api.routes import s_squad as squad
from app.core.config import settings


def test_squad_request_rejects_client_asserted_secondary_validation() -> None:
    with pytest.raises(ValidationError):
        squad.SquadRequest.model_validate(
            {
                "task": "Review the plan",
                "action_id": "action-123",
                "secondary_validation": True,
            }
        )


def test_run_is_available_to_non_owner_without_passport_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def unexpected_passport_status(*_: object, **__: object) -> str:
        raise AssertionError("run must not check Passport status")

    def unexpected_http_client(*_: object, **__: object) -> None:
        raise AssertionError("run must not call the Passport service")

    class FakeMessages:
        async def create(self, **_: object) -> SimpleNamespace:
            return SimpleNamespace(
                content=[squad.anthropic_sdk.types.TextBlock(type="text", text="Answer")]
            )

    monkeypatch.setattr(squad, "passport_status", unexpected_passport_status)
    monkeypatch.setattr(squad.httpx, "AsyncClient", unexpected_http_client)
    monkeypatch.setattr(squad, "get_anthropic_client", lambda: SimpleNamespace(messages=FakeMessages()))
    monkeypatch.setattr(settings, "S_PASSPORT_URL", None)
    monkeypatch.setattr(settings, "S_PASSPORT_SERVICE_ROLE_KEY", None)
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "configured-for-test")

    result = asyncio.run(
        squad.run_squad_seat(
            "engineering-integration",
            squad.SquadRequest(task="Review the plan", action_id="action-123"),
            SimpleNamespace(is_superuser=False),  # type: ignore[arg-type]
        )
    )

    assert result.answer == "Answer"
    assert result.receipt_id is None


def test_seat_list_is_available_to_non_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeAsyncClient:
        async def __aenter__(self) -> "FakeAsyncClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

    async def paused_status(_client: object, _passport_id: str, _seat_id: str) -> str:
        return "paused"

    monkeypatch.setattr(squad.httpx, "AsyncClient", lambda **_: FakeAsyncClient())
    monkeypatch.setattr(squad, "passport_status", paused_status)

    seats = asyncio.run(squad.list_squad_seats(SimpleNamespace(is_superuser=False)))

    assert len(seats) == len(squad.SEATS)
    assert all(seat.status == "paused" for seat in seats)


def test_unknown_seat_remains_not_found() -> None:
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            squad.run_squad_seat(
                "unknown-seat",
                squad.SquadRequest(task="Review the plan", action_id="action-123"),
                SimpleNamespace(is_superuser=False),  # type: ignore[arg-type]
            )
        )

    assert exc_info.value.status_code == 404
