"""Unit tests for the YouTube video discovery tool."""

from unittest.mock import MagicMock, patch


def test_find_video_returns_normalized_dict_on_hit(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-fake-key")

    fake_tavily_response = {
        "results": [
            {
                "title": "Recursion Explained Simply",
                "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "content": "A clear, short introduction to recursion for CS students.",
            }
        ]
    }

    with patch(
        "cs_navigator_unified.tools.video_search.TavilyClient"
    ) as mock_client_cls, patch(
        "cs_navigator_unified.tools.video_search._youtube_video_exists", return_value=True
    ):
        mock_client = MagicMock()
        mock_client.search.return_value = fake_tavily_response
        mock_client_cls.return_value = mock_client

        from cs_navigator_unified.tools.video_search import find_video

        result = find_video("recursion")

    assert result["video_id"] == "dQw4w9WgXcQ"
    assert result["watch_url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert result["thumbnail_url"] == "https://img.youtube.com/vi/dQw4w9WgXcQ/mqdefault.jpg"
    assert result["title"] == "Recursion Explained Simply"
    assert "error" not in result


def test_find_video_handles_youtu_be_short_links(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-fake-key")
    fake_tavily_response = {
        "results": [
            {"title": "Short link video", "url": "https://youtu.be/abcdEFGHijk", "content": "..."}
        ]
    }
    with patch("cs_navigator_unified.tools.video_search.TavilyClient") as mock_client_cls, patch(
        "cs_navigator_unified.tools.video_search._youtube_video_exists", return_value=True
    ):
        mock_client = MagicMock()
        mock_client.search.return_value = fake_tavily_response
        mock_client_cls.return_value = mock_client
        from cs_navigator_unified.tools.video_search import find_video
        result = find_video("anything")
    assert result["video_id"] == "abcdEFGHijk"
    assert "youtu.be" not in result["watch_url"]


def test_find_video_skips_non_video_youtube_urls(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-fake-key")
    fake_tavily_response = {
        "results": [
            {"title": "A channel page", "url": "https://www.youtube.com/@3blue1brown", "content": "..."},
            {"title": "A real video", "url": "https://www.youtube.com/watch?v=XYZ12345abc", "content": "..."},
        ]
    }
    with patch("cs_navigator_unified.tools.video_search.TavilyClient") as mock_client_cls, patch(
        "cs_navigator_unified.tools.video_search._youtube_video_exists", return_value=True
    ):
        mock_client = MagicMock()
        mock_client.search.return_value = fake_tavily_response
        mock_client_cls.return_value = mock_client
        from cs_navigator_unified.tools.video_search import find_video
        result = find_video("neural networks")
    assert result["video_id"] == "XYZ12345abc"
    assert result["title"] == "A real video"


def test_find_video_returns_error_when_api_key_missing(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    from cs_navigator_unified.tools.video_search import find_video
    result = find_video("anything")
    assert result["video_id"] == ""
    assert "error" in result
    assert "TAVILY_API_KEY" in result["error"]


def test_find_video_returns_error_when_no_youtube_results(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-fake-key")
    fake_tavily_response = {
        "results": [{"title": "Not a video", "url": "https://example.com/article", "content": "..."}]
    }
    with patch("cs_navigator_unified.tools.video_search.TavilyClient") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.search.return_value = fake_tavily_response
        mock_client_cls.return_value = mock_client
        from cs_navigator_unified.tools.video_search import find_video
        result = find_video("anything")
    assert result["video_id"] == ""
    assert "error" in result


def test_find_video_skips_dead_videos_and_returns_first_live_one(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-fake-key")
    fake_tavily_response = {
        "results": [
            {"title": "Dead video", "url": "https://www.youtube.com/watch?v=DEADvideoID", "content": "..."},
            {"title": "Live video", "url": "https://www.youtube.com/watch?v=LIVEvideoID", "content": "..."},
        ]
    }
    def fake_exists(video_id: str) -> bool:
        return video_id == "LIVEvideoID"
    with patch("cs_navigator_unified.tools.video_search.TavilyClient") as mock_client_cls, patch(
        "cs_navigator_unified.tools.video_search._youtube_video_exists", side_effect=fake_exists
    ):
        mock_client = MagicMock()
        mock_client.search.return_value = fake_tavily_response
        mock_client_cls.return_value = mock_client
        from cs_navigator_unified.tools.video_search import find_video
        result = find_video("anything")
    assert result["video_id"] == "LIVEvideoID"
    assert result["title"] == "Live video"
    assert "error" not in result


def test_find_video_returns_error_when_all_videos_are_dead(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-fake-key")
    fake_tavily_response = {
        "results": [
            {"title": "Dead 1", "url": "https://www.youtube.com/watch?v=aaaaaaaaaaa", "content": "..."},
            {"title": "Dead 2", "url": "https://www.youtube.com/watch?v=bbbbbbbbbbb", "content": "..."},
        ]
    }
    with patch("cs_navigator_unified.tools.video_search.TavilyClient") as mock_client_cls, patch(
        "cs_navigator_unified.tools.video_search._youtube_video_exists", return_value=False
    ):
        mock_client = MagicMock()
        mock_client.search.return_value = fake_tavily_response
        mock_client_cls.return_value = mock_client
        from cs_navigator_unified.tools.video_search import find_video
        result = find_video("anything")
    assert result["video_id"] == ""
    assert "error" in result


def test_find_video_returns_error_on_tavily_exception(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-fake-key")
    with patch("cs_navigator_unified.tools.video_search.TavilyClient") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.search.side_effect = RuntimeError("Rate limited")
        mock_client_cls.return_value = mock_client
        from cs_navigator_unified.tools.video_search import find_video
        result = find_video("anything")
    assert result["video_id"] == ""
    assert "Rate limited" in result["error"]
