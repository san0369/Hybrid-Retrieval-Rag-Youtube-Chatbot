import pytest
from app.youtube import extract_video_id

@pytest.mark.parametrize("url,expected", [
    ("https://www.youtube.com/watch?v=abcdefghijk", "abcdefghijk"),
    ("https://youtu.be/abcdefghijk", "abcdefghijk"),
    ("https://www.youtube.com/shorts/abcdefghijk", "abcdefghijk"),
    ("https://www.youtube.com/embed/abcdefghijk", "abcdefghijk"),
])
def test_extract_video_id(url, expected):
    assert extract_video_id(url) == expected

def test_invalid_url():
    with pytest.raises(ValueError):
        extract_video_id("https://example.com/not-youtube")
