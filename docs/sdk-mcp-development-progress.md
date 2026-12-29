# Agent3D SDK & MCP Development Progress

## Current Status

- **3.4.0** covers section 25. All 16 functional items and 6 synthetic scale checks passed. See the [benchmark results](sdk-mcp-test-results.md#streaming-340) for measurements and limits.
- **611 / 658** checklist items complete (92.9%).
- **18.15** awaits a timed full render with two million strands. **14.17** still requires two physical GPUs. Visual comparison of 3.3 volume materials also needs Colab L4.

## Completed Identifiers

- **v2.1.0 (45 items)**: Section 6 (`06.01`–`06.22`), Section 28 (`28.01`–`28.13`), Section 29 (`29.01`–`29.10`)
- **v2.2.0 (35 items)**: Section 2 (`02.01`–`02.24`), Section 27 (`27.01`–`27.11`)
- **v2.3.0 (40 items)**: Section 3 (`03.01`–`03.25`), Section 4 (`04.01`–`04.11`), Section 33 (`33.01`–`33.04`)
- **v2.4.0 (65 items)**: Section 5 (`05.01`–`05.24`), Section 7 (`07.01`–`07.41`)
- **v2.5.0 (43 items)**: Section 8 (`08.01`–`08.43`)
- **v2.6.0 (72 items)**: Section 9 (`09.01`–`09.17`), Section 10 (`10.01`–`10.18`), Section 11 (`11.01`–`11.20`), Section 13 (`13.01`–`13.17`)
- **v2.7.0 (67 items)**: Section 12 (38), Section 14 (29). Physical acceptance of 14.17 remains open.
- **v2.8.0 (47 items)**: Section 16 (`16.01`–`16.23`), Section 17 (`17.01`–`17.24`)
- **v2.9.0 (46 items)**: Section 19 (`19.01`–`19.32`), Section 20 (`20.01`–`20.14`)
- **v3.0.0 (54 items)**: Section 23 (`23.01`–`23.26`), Section 24 (`24.01`–`24.14`), Section 26 (`26.01`–`26.14`)
- **v3.1.0 (28 items)**: Section 15 (`15.01`–`15.23`), Section 29 (`29.11`–`29.15`)
- **v3.2.0 (32 items)** — `18.01`–`18.14`, `18.16`–`18.17`, `22.01`–`22.16`.
- **v3.3.0 (15 items)** — `21.01`–`21.15`.
- **v3.4.0 (22 items)** — `25.01`–`25.22`.

## Remaining Work

The version table currently ends at 3.4. The checklist still includes visual acceptance, autonomous scene improvement and LLM context use in sections 30–32.

## Reproduction Commands

```bash
.venv/bin/python -m unittest tests.test_v34_streaming -v
.venv/bin/python tests/benchmark_streaming.py
```
