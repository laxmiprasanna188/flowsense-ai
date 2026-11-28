import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.main import app, get_db

# Use an in-memory SQLite database for fast, isolated testing
SQLALCHEMY_DATABASE_URL = "sqlite:///:memory:"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(
    autocommit=False, autoflush=False, bind=engine
)

Base.metadata.create_all(bind=engine)


def override_get_db():
    try:
        db = TestingSessionLocal()
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "Running"


def test_get_cameras():
    response = client.get("/api/cameras")
    assert response.status_code == 200
    data = response.json()
    assert "total_cameras" in data
    assert data["total_cameras"] == 3


def test_watchlist_crud():
    plate = "TS09XY9999"

    # 1. Add to watchlist
    response = client.post(
        "/api/watchlist",
        json={"plate_text": plate, "reason": "Testing vehicle", "camera_id": "CAM01"}
    )
    assert response.status_code == 200
    assert response.json()["data"]["plate_text"] == plate

    # 2. Get watchlist
    response = client.get("/api/watchlist")
    assert response.status_code == 200
    assert response.json()["total"] >= 1

    # 3. Duplicate add should fail
    response = client.post(
        "/api/watchlist",
        json={"plate_text": plate, "reason": "Duplicate test"}
    )
    assert response.status_code == 400

    # 4. Delete from watchlist
    response = client.delete(f"/api/watchlist/{plate}")
    assert response.status_code == 200
    assert response.json()["message"] == "Removed from watchlist"


def test_heatmap_api():
    response = client.get("/api/analytics/heatmap")
    assert response.status_code == 200
    data = response.json()
    assert "heatmap" in data
    assert len(data["heatmap"]) == 3
    assert "latitude" in data["heatmap"][0]
    assert "longitude" in data["heatmap"][0]
