import pytest

from tessera.judges import Completion, FunctionJudge, Judge, Message

MESSAGES: list[Message] = [{"role": "user", "content": "hi"}]


async def test_sync_function():
    judge = FunctionJudge(lambda messages: f"got {len(messages)}")
    out = await judge.complete(MESSAGES)
    assert out.text == "got 1"
    assert isinstance(judge, Judge)


async def test_async_function_with_options():
    seen = {}

    async def fn(messages, **options):
        seen.update(options)
        return Completion(text="YES", model="fake", prompt_tokens=3)

    out = await FunctionJudge(fn).complete(MESSAGES, temperature=0.0)
    assert out.text == "YES"
    assert out.prompt_tokens == 3
    assert seen == {"temperature": 0.0}


async def test_options_are_dropped_when_function_takes_none():
    out = await FunctionJudge(lambda messages: "ok").complete(MESSAGES, temperature=0.3)
    assert out.text == "ok"


async def test_none_is_an_error():
    with pytest.raises(TypeError):
        await FunctionJudge(lambda messages: None).complete(MESSAGES)
