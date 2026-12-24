"""One isolated completion; the parent can terminate the request process."""

import json
import sys
from pathlib import Path

from agent3d.planner import propose

if __name__ == "__main__":
    args = json.load(sys.stdin)
    args["images"] = [Path(p).read_bytes() for p in args.pop("paths")]
    try:
        print(json.dumps({"answer": propose(**args)}))
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        RuntimeError,
        IndexError,
        OSError,
    ) as exc:
        print(json.dumps({"error": str(exc)[-400:]}))
