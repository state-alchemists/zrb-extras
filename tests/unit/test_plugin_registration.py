"""`zrb_extras/zrb_init.py` is the plugin entry point: it adds its tools
through `on_chat`, so zrb's chat task stays deferred until a command addresses
it."""

import importlib
import sys
from unittest.mock import MagicMock

import pytest

# What a user puts in `ZRB_INIT_MODULES`.
INIT_MODULE = "zrb_extras.zrb_init"


@pytest.fixture
def plugin(monkeypatch):
    """Load the plugin afresh with zrb's chat stand-in replaced by a stub."""
    chat = MagicMock()
    monkeypatch.setattr("zrb.builtin.llm.deferred.llm_chat", chat)
    monkeypatch.delitem(sys.modules, INIT_MODULE, raising=False)
    return importlib.import_module(INIT_MODULE), chat


def test_the_plugin_registers_its_tools_through_on_chat(plugin):
    module, chat = plugin
    # on_chat handed zrb a callback; the plugin itself holds no chat task.
    chat.on_resolve.assert_called_once()
    assert not hasattr(module, "llm_chat")

    task = MagicMock()
    chat.on_resolve.call_args.args[0](task)

    tools = [tool.__name__ for tool in task.append_tool.call_args.args]
    assert tools == ["speak", "fetch_youtube_transcript"]
    task.prepend_tool_policy.assert_called_once()
