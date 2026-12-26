"""`zrb_extras` is the plugin entry point: importing the package imports
`zrb_extras/zrb_side.py`, which adds its tools through `on_chat`, so zrb's
chat task stays deferred until a command addresses it."""

import importlib
import sys
from unittest.mock import MagicMock

import pytest

# What a user puts in `ZRB_INIT_MODULES`.
INIT_MODULE = "zrb_extras"

# The module the package imports to register the tools.
SIDE_MODULE = f"{INIT_MODULE}.zrb_side"


@pytest.fixture
def plugin(monkeypatch):
    """Load the plugin afresh with zrb's chat stand-in replaced by a stub."""
    chat = MagicMock()
    monkeypatch.setattr("zrb.builtin.llm.deferred.llm_chat", chat)
    # Both: a cached side module would import fine but register nothing.
    for name in (INIT_MODULE, SIDE_MODULE):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module(INIT_MODULE), chat


def test_the_plugin_registers_its_tools_through_on_chat(plugin):
    module, chat = plugin
    # on_chat handed zrb a callback; the plugin itself holds no chat task.
    chat.on_resolve.assert_called_once()
    side = importlib.import_module(SIDE_MODULE)
    assert not hasattr(module, "llm_chat")
    assert not hasattr(side, "llm_chat")

    task = MagicMock()
    chat.on_resolve.call_args.args[0](task)

    tools = [tool.__name__ for tool in task.append_tool.call_args.args]
    assert tools == ["speak", "fetch_youtube_transcript"]
    task.prepend_tool_policy.assert_called_once()
