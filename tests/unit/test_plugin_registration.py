"""`zrb_extras.zrb_init` is the plugin entry point: it adds its tools through
`on_chat`, so zrb's chat task stays deferred until a command addresses it.
Importing the package or a tool registers nothing."""

import importlib
import sys
from unittest.mock import MagicMock

import pytest

# What a user puts in `ZRB_INIT_MODULES`.
INIT_MODULE = "zrb_extras.zrb_init"


@pytest.fixture
def chat(monkeypatch):
    """zrb's chat stand-in replaced by a stub, with zrb_extras not yet imported."""
    chat = MagicMock()
    monkeypatch.setattr("zrb.builtin.llm.deferred.llm_chat", chat)
    # A cached module would import fine but register nothing.
    for name in list(sys.modules):
        if name == "zrb_extras" or name.startswith("zrb_extras."):
            monkeypatch.delitem(sys.modules, name)
    return chat


def test_the_plugin_registers_its_tools_through_on_chat(chat):
    module = importlib.import_module(INIT_MODULE)
    # on_chat handed zrb a callback; the plugin itself holds no chat task.
    chat.on_resolve.assert_called_once()
    assert not hasattr(module, "llm_chat")

    task = MagicMock()
    chat.on_resolve.call_args.args[0](task)

    tools = [tool.__name__ for tool in task.append_tool.call_args.args]
    assert tools == ["speak", "fetch_youtube_transcript"]
    task.prepend_tool_policy.assert_called_once()


@pytest.mark.parametrize("name", ["zrb_extras", "zrb_extras.llm.tool"])
def test_importing_the_tools_registers_nothing(chat, name):
    importlib.import_module(name)
    chat.on_resolve.assert_not_called()
    assert INIT_MODULE not in sys.modules
