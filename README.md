# Zrb extras

zrb-extras is a [pypi](https://pypi.org) package.

Install it into the environment zrb itself runs from, then name it once in your shell
profile. zrb imports the module `zrb_extras.zrb_init`, so only a package in zrb's own environment is reachable:

```bash
pipx inject zrb zrb-extras          # if zrb came from pipx
pip install zrb-extras              # if zrb came from pip, in that same venv

pip install "zrb-extras[pyttsx3]"   # the extras are [pyttsx3], [youtube], [all]

# once, e.g. in ~/.zshrc: the speak and transcript tools, in every zrb chat
export ZRB_INIT_MODULES="${ZRB_INIT_MODULES:+$ZRB_INIT_MODULES,}zrb_extras.zrb_init"
```

Open a new shell afterwards. `pipx install zrb-extras` on its own puts the package in a separate
environment, where zrb cannot import it. A `zrb_init.py` you copied from an earlier release keeps
working: it imports the tools from the same `zrb_extras` package, and zrb still loads a file
through `ZRB_INIT_SCRIPTS`.

zrb-extras 4.2.0 loaded as `ZRB_INIT_MODULES=zrb_extras`, and importing any part of the package
registered the tools, so a project that imported `fetch_youtube_transcript` and added it itself got
it twice and the chat failed with a tool name conflict. The package now registers nothing on import:
name `zrb_extras.zrb_init` instead, or the chat has neither tool.

## zrb 4.21.0 or newer

Since 4.2.0 the package imports zrb's plugin API — `zrb.plugin` for `on_chat` and `auto_approve`,
`zrb.plugin.media` for the speech names — instead of zrb's internal `zrb.llm...` paths. It therefore
needs **zrb 4.21.0 or newer**, the first release that ships `zrb.plugin`. Every module calls
`require_plugin_api(1, 0, plugin="zrb-extras")` before it touches another zrb name, so an older zrb
refuses to load with a message saying to upgrade zrb, rather than failing later on a moved import.
`pyproject.toml` says the same thing as a dependency, `zrb = ">=4.21.0"`, and the Python floor moved
to 3.11.5 with it, because that is the range zrb 4.21.0 itself supports.

## Let your LLM task `speak`

`create_speak_tool` gives the agent a tool that says text aloud. The agent decides what to say and when, which suits an `LLMTask` that runs unattended ("the build finished") or a persona that should talk rather than print.

Talking *to* zrb is built into zrb itself since 3.10: `/voice` and `/handsfree` dictate, and hands-free can answer tool approvals. zrb can also read every reply aloud (`ZRB_LLM_SPEECH_ENABLED=on`). See zrb's [Voice and Camera](https://github.com/state-alchemists/zrb/blob/main/docs/llm/voice-camera.md) guide. The `listen` tool that used to live here was removed in zrb-extras 3.1.0 for that reason, and since 4.0.0 `speak` runs on zrb's speech backends instead of its own OpenAI, Gemini, Termux and pyttsx3 clients.

> Use the `speak` tool **or** zrb's built-in speech, not both, or replies are said twice.

### Or: a pyttsx3 voice for zrb's built-in speech

zrb reads replies aloud with Termux:API (on Android), `say`, `espeak-ng`, OpenAI or Gemini. zrb-extras adds `Pyttsx3SpeechBackend`: offline, in process, extra `[pyttsx3]`. If it fails, zrb's local engine speaks instead.

```python
from zrb.builtin import llm_chat
from zrb.llm.speech import SpeechConfig, enable_speech
from zrb_extras.llm.speech import Pyttsx3SpeechBackend

enable_speech(
    llm_chat,
    SpeechConfig(backend=Pyttsx3SpeechBackend(rate=150), enabled=True),
)
```

Calling `enable_speech` again replaces the built-in call, so there is still one speaker and one `/speech` command.

### Prerequisites

#### Termux

> First of all, make sure termux has permission to access the speaker

```bash
pkg update && pkg upgrade -y
pkg install pulseaudio termux-api -y
```

Run the following script or add it to `~/.bashrc`

```bash
# start PulseAudio daemon
pulseaudio --start --load="module-native-protocol-tcp auth-ip-acl=127.0.0.1 auth-anonymous=1" --exit-idle-time=-1

# Start proot-distro
proot-distro login ubuntu
```

#### Proot-distro (Ubuntu)

```bash
apt install libasound2-dev portaudio19-dev pulseaudio
```

### Choosing the voice

The loaded module adds `speak` with zrb's default `SpeechConfig`, so `ZRB_LLM_SPEECH_BACKEND` and `ZRB_LLM_SPEECH_VOICE` decide the voice. `create_speak_tool` takes that `SpeechConfig`, and it speaks through the same backends as zrb's built-in speech: `auto` (Termux:API, `say` or `espeak-ng`), `openai`, `gemini`, a Pipecat voice like `kokoro` (needs `zrb[voice]`), or a backend object such as `Pyttsx3SpeechBackend`. Fields left out are read from `ZRB_LLM_SPEECH_*`.

To pin one in code, add the tool yourself and leave `zrb_extras.zrb_init` out of `ZRB_INIT_MODULES`, or `speak` is added twice:

```python
from zrb.builtin import llm_chat
from zrb.llm.speech import SpeechConfig
from zrb.llm.tool_call.tool_policy.auto_approve import auto_approve
from zrb_extras.llm.tool import create_speak_tool

llm_chat.append_tool(
    create_speak_tool(SpeechConfig(backend="openai", voice="alloy"))
)
llm_chat.prepend_tool_policy(auto_approve("speak"))
```

The agent can pick a `voice_name` and an `instruction` ("cheerful", "whisper") on each call. OpenAI's `gpt-4o-mini-tts` and Gemini follow the instruction; a backend passed as an object ignores both.

`fetch_youtube_transcript` (extra `[youtube]`) is another tool in the same package, which the loaded module already adds: `llm_chat.append_tool(fetch_youtube_transcript)` is how to add it yourself.

### pyttsx3 voices

pyttsx3 uses your system's TTS engine (espeak/espeak-ng on Linux; `sudo apt install espeak-ng` for better voices).

```python
from zrb_extras.llm.speech import Pyttsx3SpeechBackend
from zrb_extras.llm.speech.backend.pyttsx3 import list_available_voices

for voice in list_available_voices():
    print(f"{voice['id']}: {voice['name']}")

create_speak_tool(
    SpeechConfig(backend=Pyttsx3SpeechBackend(voice_name="english-us+m3", rate=150, volume=0.9))
)
```

# For maintainers

## Publish to pypi

To publish zrb-extras, you need to have a `Pypi` account:

- Log in or register to [https://pypi.org/](https://pypi.org/)
- Create an API token

You can also create a `TestPypi` account:

- Log in or register to [https://test.pypi.org/](https://test.pypi.org/)
- Create an API token

Once you have your API token, you need to configure poetry:

```
poetry config pypi-token.pypi <your-api-token>
```

To publish zrb-extras, you can do the following command:

```bash
poetry publish --build
```

## Updating version

You can update zrb-extras version by modifying the following section in `pyproject.toml`:

```toml
[project]
version = "0.0.2"
```

## Adding dependencies

To add zrb-extras dependencies, you can edit the following section in `pyproject.toml`:

```toml
[project]
dependencies = [
    "Jinja2==3.1.2",
    "jsons==1.6.3"
]
```

## Adding script

To make zrb-extras executable, you can edit the following section in `pyproject.toml`:

```toml
[project-scripts]
zrb-extras-hello = "zrb_extras.__main__:hello"
```

Now, whenever you run `zrb-extras-hello`, the `main` function on your `__main__.py` will be executed.
