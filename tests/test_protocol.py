from __future__ import annotations

from mbft.protocol import (
    ChatTokenizer,
    Protocol,
    assistant_spans,
    canon,
    crop_ids,
    parse_tool_calls,
)


def test_protocol_hash_stable_and_sensitive() -> None:
    a = Protocol()
    b = Protocol()
    assert a.hash() == b.hash()
    assert Protocol(max_len=100).hash() != a.hash()
    assert Protocol(parser_mode="tolerant").hash() != a.hash()


def test_protocol_from_yaml(tmp_path) -> None:
    path = tmp_path / "p.yaml"
    path.write_text("protocol:\n  max_len: 128\n  parser_mode: tolerant\n")
    p = Protocol.from_yaml(path)
    assert p.max_len == 128
    assert p.parser_mode == "tolerant"
    assert p.hash() == Protocol(max_len=128, parser_mode="tolerant").hash()


def test_strict_parser() -> None:
    text = 'thinking\n<tool_call>\n{"name": "read", "arguments": {"file_path": "/x"}}\n</tool_call>\n'
    calls = parse_tool_calls(text, "strict")
    assert calls == [{"name": "read", "arguments": {"file_path": "/x"}}]


def test_tolerant_parser_accepts_bare_json_before_result() -> None:
    text = 'Here: {"name": "bash", "arguments": {"command": "ls"}}\n<|tool_result|>error\n{"name": "bash", "arguments": {"command": "rm"}}'
    calls = parse_tool_calls(text, "tolerant")
    assert calls == [{"name": "bash", "arguments": {"command": "ls"}}]
    assert parse_tool_calls(text, "strict") == []


def test_crop_ids() -> None:
    ids = list(range(20))
    cropped, dropped = crop_ids(ids, 10, head=5, tail=5)
    assert cropped == [0, 1, 2, 3, 4, 15, 16, 17, 18, 19]
    assert dropped == 10
    assert crop_ids([1, 2], 10) == ([1, 2], 0)


def test_assistant_spans() -> None:
    text = "<|im_start|>assistant\nhello<|im_end|>\n<|im_start|>assistant\nbye<|im_end|>\n"
    spans = assistant_spans(text, "<|im_start|>assistant", "<|im_end|>")
    assert len(spans) == 2
    assert text[spans[0][0]:spans[0][1]] == "hello<|im_end|>"
    assert text[spans[1][0]:spans[1][1]] == "bye<|im_end|>"


def test_canon() -> None:
    assert canon({"b": 1, "a": 2}) == '{"a": 2, "b": 1}'


def test_render_ids_accepts_dict_results() -> None:
    class FakeTokenizer:
        eos_token_id = 2
        pad_token_id = 1

        def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False):
            return {"input_ids": [1, 2, 3]}

    tokenizer = ChatTokenizer("fake", tokenizer=FakeTokenizer())
    assert tokenizer.render_ids([{"role": "user", "content": "x"}]) == [1, 2, 3]


def test_render_ids_normalizes_messages_for_chat_template() -> None:
    captured = {}

    class FakeTokenizer:
        eos_token_id = 2
        pad_token_id = 1

        def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False):
            captured["messages"] = messages
            return {"input_ids": [1]}

    tokenizer = ChatTokenizer("fake", tokenizer=FakeTokenizer())
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "x", "name": "read", "arguments": {"file_path": "/x"}}]},
        {"role": "tool", "content": "ok"},
    ]
    tokenizer.render_ids(messages)
    rendered = captured["messages"]
    assert rendered[0]["content"] == ""
    assert rendered[0]["tool_calls"][0]["function"]["name"] == "read"
    assert rendered[0]["tool_calls"][0]["id"] == "x"
