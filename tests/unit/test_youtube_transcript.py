"""`fetch_youtube_transcript` answers with the transcript, or with why there is none.

The model reads only the return value, so a failure has to come back as text, not as
a line printed to the terminal and a bare None."""

import sys
import types

import pytest

from zrb_extras.llm.tool.youtube.transcript import (
    extract_video_id,
    fetch_youtube_transcript,
)


class TranscriptsDisabled(Exception):
    pass


class NoTranscriptFound(Exception):
    pass


class VideoUnavailable(Exception):
    pass


@pytest.fixture
def fake_api(monkeypatch):
    """A stand-in `youtube_transcript_api` whose fetch returns or raises `fake_api.result`."""
    state = types.SimpleNamespace(result=[])

    class YouTubeTranscriptApi:
        def fetch(self, video_id):
            if isinstance(state.result, Exception):
                raise state.result
            return [types.SimpleNamespace(text=text) for text in state.result]

    package = types.ModuleType("youtube_transcript_api")
    package.YouTubeTranscriptApi = YouTubeTranscriptApi
    errors = types.ModuleType("youtube_transcript_api._errors")
    errors.TranscriptsDisabled = TranscriptsDisabled
    errors.NoTranscriptFound = NoTranscriptFound
    errors.VideoUnavailable = VideoUnavailable
    monkeypatch.setitem(sys.modules, "youtube_transcript_api", package)
    monkeypatch.setitem(sys.modules, "youtube_transcript_api._errors", errors)
    return state


def test_the_transcript_is_joined_into_one_text(fake_api):
    fake_api.result = ["hello", "world"]
    assert fetch_youtube_transcript("https://youtu.be/abc123") == "hello world"


@pytest.mark.parametrize(
    "error, reason",
    [
        (TranscriptsDisabled(), "disabled"),
        (NoTranscriptFound(), "none was found"),
        (VideoUnavailable(), "unavailable"),
        (RuntimeError("blocked"), "failed: blocked"),
    ],
)
def test_a_missing_transcript_says_why(fake_api, error, reason):
    fake_api.result = error
    answer = fetch_youtube_transcript("abc123")
    assert answer.startswith("No transcript:")
    assert reason in answer
    assert "abc123" in answer


@pytest.mark.parametrize(
    "url",
    [
        "abc123",
        "https://www.youtube.com/watch?v=abc123",
        "https://youtu.be/abc123",
        "https://www.youtube.com/shorts/abc123",
        "https://www.youtube.com/embed/abc123",
    ],
)
def test_every_url_shape_gives_the_id(url):
    assert extract_video_id(url) == "abc123"
