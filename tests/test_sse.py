import json

from app.main import encode_sse


def test_sse_frame_is_parseable() -> None:
    frame = encode_sse("trace", {"kind": "agent_route", "message": "ok"})
    assert frame.startswith("event: trace\n")
    assert frame.endswith("\n\n")
    data_line = frame.splitlines()[1]
    assert json.loads(data_line.removeprefix("data: "))["message"] == "ok"

