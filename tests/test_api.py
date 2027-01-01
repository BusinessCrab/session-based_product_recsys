from collections.abc import Iterator
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from api import main
from src.train import ModelArtifacts


@pytest.fixture
def model_loader(
    monkeypatch: pytest.MonkeyPatch,
    tiny_model: ModelArtifacts,
) -> Mock:
    loader = Mock(return_value=tiny_model)

    monkeypatch.setattr(main, "load_model", loader)

    return loader


@pytest.fixture
def client(model_loader: Mock) -> Iterator[TestClient]:
    with TestClient(main.app) as test_client:
        yield test_client

        def test_health(client: TestClient) -> None:
            response = client.get("/health")

            assert response.status_code == 200
            assert response.json() == {"status": "ok"}

        def test_recommend_success(client: TestClient) -> None:
            response = client.post(
                "/recommend",
                json={
                    "item_ids": [10, 40],
                    "top_k": 2,
                },
            )

            assert response.status_code == 200

            assert response.json() == {
                "recommendations": [30, 20],
            }

        def test_recommend_empty_session(client: TestClient) -> None:
            response = client.post(
                "/recommend",
                json={
                    "item_ids": [],
                    "top_k": 3,
                },
            )

            assert response.status_code == 200
            assert response.json()["recommendations"] == [10, 20, 30]

        def test_recommend_unknown_products(client: TestClient) -> None:
            response = client.post(
                "/recommend",
                json={
                    "item_ids": [999, 888],
                    "top_k": 3,
                },
            )

            assert response.status_code == 200
            assert response.json()["recommendations"] == [10, 20, 30]

        def test_recommend_default_top_k(client: TestClient) -> None:
            response = client.post(
                "/recommend",
                json={"item_ids": [10]},
            )

            assert response.status_code == 200

            recommendations = response.json()["recommendations"]

            assert len(recommendations) == 4
            assert len(recommendations) == len(set(recommendations))

        def test_recommend_consecutive_duplicates(
            client: TestClient,
        ) -> None:
            first_response = client.post(
                "/recommend",
                json={
                    "item_ids": [10, 40],
                    "top_k": 2,
                },
            )

            second_response = client.post(
                "/recommend",
                json={
                    "item_ids": [10, 10, 40],
                    "top_k": 2,
                },
            )

            assert first_response.status_code == 200
            assert second_response.status_code == 200
            assert first_response.json() == second_response.json()

        def test_model_loaded_once(
            client: TestClient,
            model_loader: Mock,
        ) -> None:
            for _ in range(3):
                response = client.post(
                    "/recommend",
                    json={
                        "item_ids": [10],
                        "top_k": 2,
                    },
                )

                assert response.status_code == 200

            model_loader.assert_called_once_with()

@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"item_ids": None},
        {"item_ids": "123"},
        {"item_ids": ["123"]},
        {"item_ids": [-1]},
        {"item_ids": [True]},
        {"item_ids": [1.5]},
        {"item_ids": [10], "top_k": 0},
        {"item_ids": [10], "top_k": -1},
        {"item_ids": [10], "top_k": 101},
        {"item_ids": [10], "top_k": "10"},
        {"item_ids": [10], "user_id": 123},
    ],
)
def test_invalid_recommendation_request(
    client: TestClient,
    payload: dict,
) -> None:
    response = client.post(
        "/recommend",
        json=payload,
    )

    assert response.status_code == 422
    assert "detail" in response.json()

def test_recommend_wrong_method(client: TestClient) -> None:
    response = client.get("/recommend")

    assert response.status_code == 405


def test_unknown_endpoint(client: TestClient) -> None:
    response = client.get("/unknown")

    assert response.status_code == 404