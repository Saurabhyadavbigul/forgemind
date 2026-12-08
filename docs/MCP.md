# ForgeMind MCP server

`forgemind/mcp_server.py` exposes ForgeMind's maintenance tools to any MCP client, such as Claude Code or Claude Desktop. A client can search the plant manuals, SOPs and maintenance logs with citations, check a defect type, and create **draft** work orders.

The server runs the same tool code as the agent and the API (`forgemind/tools/registry.py`). It uses the official MCP Python SDK v2 (`mcp>=2.3`, `MCPServer` API) over **stdio**.

## What it does

- **Five tools.** Typed inputs (generated from the tools' Pydantic input models) and typed outputs (`outputSchema` and `structuredContent`). A short text summary with the citations goes alongside.
- **Citations.** Search passages carry `[n]`, the citation and the `chunk_id`. Log rows carry their log id and source file. Work orders carry the cited sources.
- **Errors.** A tool error is a result with `isError: true` and a readable message, such as bad arguments, an unknown label, a citation that was never returned, or the daily demo limit. The server does not crash.
- **No approval over MCP.** There is no tool that confirms or rejects a work order. A person does that in the ForgeMind UI (Troubleshoot tab) or the API (`POST /agent/{id}/decide`).
- **Evidence is per server session.** `draft_work_order` may cite only `chunk_id`s that `search_manuals` or `lookup_maintenance_logs` returned earlier in the same session. `[n]` numbers stay the same for the whole session.
- **Clean stdout.** stdout carries only protocol frames, and every log line goes to stderr.
- **Fast start.** The server answers the handshake immediately and loads the models and index once, in a background thread. It logs the warm-up time to stderr. The first tool call waits for the warm-up: about 75 s cold on this machine's HDD with the bge models, and much less once the files are in the OS cache.
- **Demo limits.** On a public demo (`FM_PUBLIC_DEMO=1`), tools that may call the LLM take one unit of the same daily limit as `/ask`. This applies to `search_manuals`, which translates Hinglish or Hindi queries.
- **Settings.** The server uses the same settings as the app: `.env` in the project folder, and the `FM_*` variables. English queries make no LLM call. A Hinglish or Hindi query makes one translation call to the configured LLM.

## Tools

| Tool | Read-only | What it returns |
|---|---|---|
| `search_manuals` | yes | numbered passages with citation, chunk_id and score, plus `confidence` and `below_threshold` |
| `lookup_maintenance_logs` | yes | past incidents (log id, date, equipment, root cause, action); **synthetic demo data** |
| `detect_defect` | yes | checks a NEU defect label and returns the SOP search hint (label only: no images over MCP) |
| `get_work_order` | yes | a work order with its status (`draft` / `confirmed` / `rejected`) and sources |
| `draft_work_order` | writes a draft | a **DRAFT** work order (`needs_confirmation: true`), plus warnings such as an uncited cause that was dropped |

### Examples

**`search_manuals`**. `source_type` takes any of `manual`, `sop`, `log`. `equipment_type` takes any of `motor`, `pump`, `compressed_air`, `safety`, `defect`, `other`.

```json
{"query": "pump cavitation crackling noise", "k": 3, "source_type": ["manual"]}
```
```json
{"passages": [{"n": 1, "chunk_id": "doe_pumps.pdf::73",
               "citation": "Improving Pumping System Performance ..., p.24 - Cavitation and Internal Recirculation",
               "text": "Cavitation is a damaging condition that erodes pump impellers ...", "score": 0.9975,
               "source_type": "manual", "equipment_type": "pump"}],
 "confidence": 0.9975, "below_threshold": false, "language": "en",
 "searched_as": ["pump cavitation crackling noise"]}
```

**`lookup_maintenance_logs`**

```json
{"equipment": "pump", "symptom": "crackling noise", "limit": 1}
```
```json
{"records": [{"log_id": "ML-0033", "date": "2026-11-06", "equipment": "Cooling water pump", "area": "Pump house",
              "symptom": "crackling noise, low discharge pressure",
              "root_cause": "suction strainer clogged causing cavitation",
              "action": "strainer cleaned, NPSH margin restored", "downtime_hours": 3.2,
              "note": "synthetic record for demo", "n": 1, "chunk_id": "maintenance_logs.csv::32"}],
 "total_matches": 29, "synthetic": true, "source": "maintenance_logs.csv"}
```

**`detect_defect`**

```json
{"defect_label": "scratches"}
```
```json
{"available": false, "label": "scratches", "confidence": 1.0, "area_pct": null, "source": "manual",
 "query_hint": "scratches defect guides table rolls action",
 "known_labels": ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]}
```

**`draft_work_order`**. The `chunk_ids` must come from earlier results in this session:

```json
{"equipment": "Cooling water pump", "symptom": "crackling noise, low discharge pressure", "priority": "high",
 "steps": ["Clean the suction strainer", "Check NPSH margin against the pump curve"],
 "safety_steps": ["Isolate and lock out the pump motor before opening the strainer"],
 "likely_causes": [{"cause": "Clogged suction strainer", "chunk_ids": ["doe_pumps.pdf::73"]}],
 "open_questions": ["Is the suction valve fully open?"],
 "citation_chunk_ids": ["doe_pumps.pdf::73", "maintenance_logs.csv::32"]}
```
```json
{"work_order": {"id": "WO-20261208-fd84fc", "status": "draft", "lockout_required": true,
                "citations": [{"chunk_id": "doe_pumps.pdf::73", "citation": "Improving Pumping System ..."}],
                "likely_causes": [{"cause": "Clogged suction strainer", "citations": ["..."]}], "...": "..."},
 "needs_confirmation": true, "warnings": []}
```

**`get_work_order`**

```json
{"work_order_id": "WO-20261208-fd84fc"}
```

**Error example.** This is what the client receives as an `isError` result:

```text
Error: cites chunks that no tool returned in this request: ['never-returned']. Search first and cite only returned chunk_ids.
```

## Setup

Requirements: the project venv, with `pip install -r requirements.txt` (which includes `mcp>=2.3,<3`), and a built index (`python scripts/build_index.py`).

All paths below are this machine's: project `D:\ForgeMind\forgemind`, venv python `D:\ForgeMind\forgemind\.venv\Scripts\python.exe`. Change them if yours differ. The project is not installed as a package, so the config sets `PYTHONPATH` to the project folder. The server then starts from any working directory.

### (a) Claude Code in VS Code

The VS Code extension ships the `claude` CLI inside the extension folder. Your user folder has **two spaces** in `SAURABH  YADAV`, so quote the path in PowerShell:

```powershell
cd D:\ForgeMind\forgemind
& "C:\Users\SAURABH  YADAV\.vscode\extensions\anthropic.claude-code-2.1.337-win32-x64\resources\native-binary\claude.exe" `
  mcp add --scope local forgemind -e "PYTHONPATH=D:\ForgeMind\forgemind" `
  -- "D:\ForgeMind\forgemind\.venv\Scripts\python.exe" -m forgemind.mcp_server
```

- `--scope local` stores the entry in `C:\Users\SAURABH  YADAV\.claude.json`, for this project only. Nothing goes into the repo.
- The extension version in the path changes when the extension updates. Find the current one with `dir "$env:USERPROFILE\.vscode\extensions\anthropic.claude-code-*"`.

To share the server with the project instead, put a `.mcp.json` file in the project root. JSON needs every backslash doubled:

```json
{
  "mcpServers": {
    "forgemind": {
      "type": "stdio",
      "command": "D:\\ForgeMind\\forgemind\\.venv\\Scripts\\python.exe",
      "args": ["-m", "forgemind.mcp_server"],
      "env": {"PYTHONPATH": "D:\\ForgeMind\\forgemind"}
    }
  }
}
```

**Check that it is connected:**

- In the Claude Code chat, type `/mcp`. `forgemind` should show as connected, with 5 tools.
- Or run `& "<path to claude.exe>" mcp get forgemind` (or `mcp list`). It should print `Status: √ Connected`.
- New servers load when a session starts. If `forgemind` does not appear, start a new Claude Code conversation, or run **Developer: Reload Window** in VS Code.

### (b) Claude Desktop on Windows

1. Open the config file from Claude Desktop under **Settings → Developer → Edit Config**. It is usually `C:\Users\SAURABH  YADAV\AppData\Roaming\Claude\claude_desktop_config.json`.
2. Add the server. Keep the double backslashes. If a path ever contains your user folder, write the two spaces exactly, for example `"C:\\Users\\SAURABH  YADAV\\..."`:

```json
{
  "mcpServers": {
    "forgemind": {
      "command": "D:\\ForgeMind\\forgemind\\.venv\\Scripts\\python.exe",
      "args": ["-m", "forgemind.mcp_server"],
      "env": {"PYTHONPATH": "D:\\ForgeMind\\forgemind"}
    }
  }
}
```

3. Quit Claude Desktop fully (from the tray icon) and start it again. The tools icon in the chat box should list the ForgeMind tools.
4. Server logs, including the warm-up time, are in `C:\Users\SAURABH  YADAV\AppData\Roaming\Claude\logs\mcp-server-forgemind.log`.

### Troubleshooting

- **The first call takes a while.** The server is loading models; the stderr log shows `ForgeMind warm-up done in N s` when it is ready.
- **`ModuleNotFoundError: forgemind`.** `PYTHONPATH` is missing or points to the wrong folder.
- **`ModuleNotFoundError: mcp`.** Run `D:\ForgeMind\forgemind\.venv\Scripts\python.exe -m pip install "mcp>=2.3,<3"`.
- **Run it by hand.** `python -m forgemind.mcp_server` from the project folder should log the warm-up to the console and then wait for input. Stop it with Ctrl+C.

## Try it

Paste these into Claude Code or Claude Desktop once `forgemind` is connected:

1. *"Use the forgemind tools: our cooling water pump makes a crackling noise and the discharge pressure is low. Search the manuals and the maintenance logs, and give me the likely causes with [n] citations."*
2. *"Search only SOPs (source_type sop) for the lockout / tagout steps before opening a motor terminal box, and list them in order with citations."*
3. *"Based on what you found, create a draft work order for the cooling water pump with safety steps first, likely causes with their chunk_ids and open questions. Then read it back with get_work_order and tell me its status."* (It stays **draft**: confirm or reject it in the ForgeMind Troubleshoot tab.)

## Tests

`tests/test_mcp_server.py` starts `python -m forgemind.mcp_server` as a real subprocess, with a Python MCP client over stdio and offline settings (no network). It checks:

- the tool list and the input/output schemas;
- `search_manuals` with a filter, plus the citations in the text;
- a draft that stays `draft`, cites only returned chunks and drops an uncited cause;
- `get_work_order`, `lookup_maintenance_logs` and `detect_defect`;
- error results for bad arguments, unknown labels, a citation that was never returned, and a non-existent confirm tool;
- that the warm-up is logged to stderr;
- that **no non-protocol line ever reached stdout**: every stdout line is parsed and recorded;
- that the public-demo daily limit blocks a second `search_manuals` but not a log lookup.
