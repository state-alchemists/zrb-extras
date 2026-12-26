from typing import Annotated
from urllib.parse import parse_qs, urlparse

from pydantic import Field


def fetch_youtube_transcript(
    url: Annotated[
        str,
        Field(
            description=(
                "The video's URL (watch, youtu.be, shorts or embed) or its bare id."
            )
        ),
    ],
) -> str:
    """Get the spoken text of a YouTube video, as one block of plain text.

    Use it to read, quote or summarize a video. When there is no transcript, the reply
    says why instead of returning text.
    """
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        from youtube_transcript_api._errors import (
            NoTranscriptFound,
            TranscriptsDisabled,
            VideoUnavailable,
        )
    except ImportError:
        raise ImportError(
            "youtube-transcript-api is not installed. Please install "
            "zrb-extras[youtube] or zrb-extras[all]."
        )

    video_id = extract_video_id(url)
    if not video_id:
        raise ValueError("Could not extract a video id from the provided string/url")
    try:
        # v1.x: instantiate the API, then call .fetch(video_id)
        api = YouTubeTranscriptApi()
        transcript = api.fetch(video_id)
        return " ".join([snippet.text for snippet in transcript])
    except TranscriptsDisabled:
        return f"No transcript: transcripts are disabled for video {video_id}."
    except NoTranscriptFound:
        return f"No transcript: none was found for video {video_id}."
    except VideoUnavailable:
        return f"No transcript: video {video_id} is unavailable."
    except Exception as e:
        # RequestBlocked / IpBlocked etc can happen in cloud environments
        return f"No transcript: fetching it for video {video_id} failed: {e}"


def extract_video_id(url: str) -> str | None:
    url = url.strip()
    # raw id
    if "://" not in url and "=" not in url and "/" not in url:
        return url
    parsed = urlparse(url)
    # /shorts/VIDEOID or /shorts/VIDEOID/...
    if parsed.path.startswith("/shorts/"):
        parts = parsed.path.split("/")
        # /shorts/ID  -> parts ['', 'shorts', 'ID']
        if len(parts) >= 3 and parts[2]:
            return parts[2]
    # youtu.be/ID
    if parsed.netloc.endswith("youtu.be"):
        return parsed.path.lstrip("/")
    # /watch?v=ID or &v=ID
    query = parse_qs(parsed.query)
    if "v" in query:
        return query["v"][0]
    # embed path: /embed/ID
    if parsed.path.startswith("/embed/"):
        return parsed.path.split("/")[2]
    return None
