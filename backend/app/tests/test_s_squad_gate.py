from types import SimpleNamespace

import anthropic
import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import s_squad as squad
from app.core.config import settings


def squad_client() -> TestClient:
    app = FastAPI()
    app.include_router(squad.router, prefix="/api/v1")
    return TestClient(app)


def test_request_validation_rejects_client_asserted_secondary_validation() -> None:
    response = squad_client().post(
        "/api/v1/s-squad/engineering-integration/run",
        json={
            "task": "Review the plan",
            "action_id": "action-123",
            "secondary_validation": True,
        },
    )

    assert response.status_code == 422


def test_anonymous_run_works_without_passport_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def unexpected_passport_status(*_: object, **__: object) -> str:
        raise AssertionError("run must not check Passport status")

    def unexpected_http_client(*_: object, **__: object) -> None:
        raise AssertionError("run must not call the Passport service")

    class FakeMessages:
        async def create(self, **_: object) -> SimpleNamespace:
            return SimpleNamespace(
                content=[anthropic.types.TextBlock(type="text", text="Answer")]
            )

    monkeypatch.setattr(squad, "passport_status", unexpected_passport_status)
    monkeypatch.setattr(httpx, "AsyncClient", unexpected_http_client)
    monkeypatch.setattr(
        squad, "get_anthropic_client", lambda: SimpleNamespace(messages=FakeMessages())
    )
    monkeypatch.setattr(settings, "S_PASSPORT_URL", None)
    monkeypatch.setattr(settings, "S_PASSPORT_SERVICE_ROLE_KEY", None)
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "configured-for-test")

    response = squad_client().post(
        "/api/v1/s-squad/engineering-integration/run",
        json={"task": "Review the plan", "action_id": "action-123"},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Answer"
    assert response.json()["receipt_id"] is None


def test_anonymous_seat_list_keeps_status_display(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeAsyncClient:
        async def __aenter__(self) -> "FakeAsyncClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

    async def paused_status(_client: object, _passport_id: str, _seat_id: str) -> str:
        return "paused"

    monkeypatch.setattr(httpx, "AsyncClient", lambda **_: FakeAsyncClient())
    monkeypatch.setattr(squad, "passport_status", paused_status)

    response = squad_client().get("/api/v1/s-squad/seats")

    assert response.status_code == 200
    assert len(response.json()) == len(squad.SEATS)
    assert all(seat["status"] == "paused" for seat in response.json())


def test_unknown_seat_remains_not_found_anonymously() -> None:
    response = squad_client().post(
        "/api/v1/s-squad/unknown-seat/run",
        json={"task": "Review the plan", "action_id": "action-123"},
    )

    assert response.status_code == 404
