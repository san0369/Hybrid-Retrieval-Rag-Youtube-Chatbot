from fastapi.testclient import TestClient
from app.api import app

def test_delete_endpoint():
    client = TestClient(app)
    # 1. Test deleting a non-existent or dummy video ID
    response = client.delete("/videos/dummy_test_video_123")
    assert response.status_code == 200
    data = response.json()
    assert data["video_id"] == "dummy_test_video_123"
    assert "deleted_chunks" in data
    assert "message" in data

    # 2. Test GET /videos works properly
    videos_resp = client.get("/videos")
    assert videos_resp.status_code == 200
    assert "videos" in videos_resp.json()

if __name__ == "__main__":
    test_delete_endpoint()
    print("SUCCESS: test_delete_endpoint passed!")

