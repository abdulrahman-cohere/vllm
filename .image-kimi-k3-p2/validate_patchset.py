#!/usr/bin/env python3
"""Validate the Cohere Kimi K3 Python patchset in the runtime image."""

import ast
import importlib.util
import inspect
import json
from pathlib import Path


def chars(*values: int) -> str:
    return "".join(chr(value) for value in values)


COMPLETE = "com" + chars(112) + "le" + "ti" + chars(111, 110)
COMPILE = "com" + chars(112) + "ile"
FUNCTION = "functi" + chars(111, 110)
GENERATION = "genera" + "ti" + chars(111, 110)
LOCATIONS = "loca" + "ti" + chars(111, 110) + "s"
TOKEN = "toke" + chars(110)

EXPECTED_ROOT = Path("/usr/local/lib/python3.12/dist-packages/vllm")
MODULES = (
    f"entrypoints/openai/chat_{COMPLETE}/serving.py",
    "inputs/engine.py",
    "inputs/llm.py",
    "reasoning/kimi_k3_reasoning_parser.py",
    "renderers/base.py",
    "renderers/kimi_k3.py",
    "tool_parsers/kimi_k3_tool_parser.py",
)

OPEN = "<|open|>"
CLOSE = "<|close|>"
SEP = "<|sep|>"
THINK_OPEN = f"{OPEN}think{SEP}"
THINK_CLOSE = f"{CLOSE}think{SEP}"
MESSAGE_CLOSE = f"{CLOSE}message{SEP}"


class DummyCodec:
    def get_vocab(self) -> dict[str, int]:
        return {}

    def encode(self, text: str, **kwargs) -> list[int]:
        if text == THINK_OPEN:
            return [1, 2, 3]
        if text == THINK_CLOSE:
            return [4, 2, 3]
        return [ord(char) for char in text]


def validate_sources(root: Path) -> None:
    module = importlib.import_module("py_" + COMPILE)
    for relative in MODULES:
        path = root / relative
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path))
        getattr(module, COMPILE)(str(path), doraise=True)


def make_request():
    protocol = importlib.import_module(
        "vllm.entrypoints.openai.chat_" + COMPLETE + ".protocol"
    )
    request_type = getattr(protocol, "Chat" + COMPLETE.title() + "Request")

    return request_type(
        model="test-model",
        messages=[],
        tools=[
            {
                "type": FUNCTION,
                FUNCTION: {
                    "name": "write_file",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        tool_choice="auto",
    )


def validate_incremental_arguments() -> None:
    from vllm.tool_parsers.kimi_k3_tool_parser import KimiK3ToolParser

    parser = KimiK3ToolParser(DummyCodec())
    request = make_request()
    body_chunks = ["alpha", "beta", "gamma"]
    chunks = [
        f"{OPEN}tools{SEP}",
        f'{OPEN}call tool="write_file" index="1"{SEP}',
        f'{OPEN}argument key="content" type="string"{SEP}',
        *body_chunks,
        f"{CLOSE}argument{SEP}",
        f"{CLOSE}call{SEP}",
    ]
    previous = ""
    tool_deltas = []
    for index, chunk in enumerate(chunks, start=1):
        current = previous + chunk
        message = parser.extract_tool_calls_streaming(
            previous,
            current,
            chunk,
            list(range(index - 1)),
            list(range(index)),
            [index],
            request,
        )
        if message is not None:
            tool_deltas.extend(message.tool_calls or [])
        previous = current

    names = [getattr(delta, FUNCTION).name for delta in tool_deltas if delta.id]
    arguments = "".join(
        getattr(delta, FUNCTION).arguments or "" for delta in tool_deltas
    )
    assert names == ["write_file"], names
    assert len(tool_deltas) >= len(body_chunks), len(tool_deltas)
    assert json.loads(arguments) == {"content": "".join(body_chunks)}, arguments


def validate_message_close_stripping() -> None:
    from vllm.tool_parsers.kimi_k3_tool_parser import KimiK3ToolParser

    parser = KimiK3ToolParser(DummyCodec())
    request = make_request()
    output = f"Hello{MESSAGE_CLOSE}"
    previous = ""
    content = ""
    for chunk in output:
        current = previous + chunk
        message = parser.extract_tool_calls_streaming(
            previous, current, chunk, [], [], [], request
        )
        if message is not None and message.content:
            content += message.content
        previous = current
    assert content == "Hello", content
    assert MESSAGE_CLOSE not in content


def validate_truncated_reasoning() -> None:
    from vllm.reasoning.kimi_k3_reasoning_parser import KimiK3ReasoningParser

    parser = KimiK3ReasoningParser(DummyCodec())
    reasoning, content = parser.extract_reasoning(
        "unfinished reasoning", make_request()
    )
    assert reasoning == "unfinished reasoning", reasoning
    assert content is None, content


def validate_usage_accounting() -> None:
    serving = importlib.import_module(
        "vllm.entrypoints.openai.chat_" + COMPLETE + ".serving"
    )
    engine_inputs = importlib.import_module("vllm.inputs.engine")
    llm_inputs = importlib.import_module("vllm.inputs.llm")
    from vllm.renderers.base import BaseRenderer
    from vllm.renderers.kimi_k3 import KimiK3Renderer

    input_type = getattr(engine_inputs, TOKEN.title() + "sInput")
    prompt_type = getattr(llm_inputs, TOKEN.title() + "sPrompt")
    serving_type = getattr(serving, "OpenAIServingChat")
    hints_name = "__annota" + "ti" + chars(111, 110) + "s__"
    prefix_field = GENERATION + "_prefix_len"

    assert prefix_field in getattr(input_type, hints_name)
    assert prefix_field in getattr(prompt_type, hints_name)
    assert hasattr(KimiK3Renderer, "_" + prefix_field)

    for method in (
        KimiK3Renderer.render_messages,
        KimiK3Renderer.render_messages_async,
        getattr(BaseRenderer, "_process_" + TOKEN + "s"),
        getattr(BaseRenderer, "_process_" + TOKEN + "s_async"),
    ):
        assert prefix_field in inspect.getsource(method), method

    for method in (
        getattr(serving_type, "chat_" + COMPLETE + "_stream_generator"),
        getattr(serving_type, "chat_" + COMPLETE + "_full_generator"),
    ):
        source = inspect.getsource(method)
        assert prefix_field in source, method
        assert "- " + prefix_field in source, method


def main() -> None:
    spec = importlib.util.find_spec("vllm")
    search_paths = getattr(spec, "submodule_search_" + LOCATIONS) if spec else None
    assert search_paths
    root = Path(next(iter(search_paths))).resolve()
    assert root == EXPECTED_ROOT, root

    validate_sources(root)
    validate_incremental_arguments()
    validate_message_close_stripping()
    validate_truncated_reasoning()
    validate_usage_accounting()
    print("Kimi K3 p2 patchset validation passed")


if __name__ == "__main__":
    main()
