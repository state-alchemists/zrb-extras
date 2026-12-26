"""A chat that talks back with the `speak` tool.

Loaded as the init module `zrb_extras.zrb_init`. Importing the `zrb_extras` package does
not import this file, so a project that adds the tools itself gets them once.

Dictation (`/voice`, `/handsfree`) is built into zrb; this adds a `speak`
tool the agent calls to answer aloud, and the YouTube transcript tool.

The backend is zrb's speech backend: set ``ZRB_LLM_SPEECH_BACKEND`` (``auto``,
``openai``, ``gemini``, ``termux``, ``kokoro``, ...) and ``ZRB_LLM_SPEECH_VOICE``.
"""

from zrb.plugin import require_plugin_api

require_plugin_api(1, 0, plugin="zrb-extras")

# Below the check, so a zrb that predates the facade fails with the version
# message instead of an AttributeError from the first name it cannot resolve.
from zrb.plugin import auto_approve, on_chat  # noqa: E402

from zrb_extras.llm.tool import create_speak_tool, fetch_youtube_transcript  # noqa: E402


def add_speak_tools(task) -> None:
    """Give the chat the `speak` tool and the YouTube transcript tool.

    `speak` is approved without asking: it only says what the model already
    wrote, and the user is waiting for the sentence.
    """
    task.append_tool(create_speak_tool(), fetch_youtube_transcript)
    task.prepend_tool_policy(auto_approve("speak"))


on_chat(add_speak_tools)
