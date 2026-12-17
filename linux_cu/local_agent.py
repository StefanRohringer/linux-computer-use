#!/usr/bin/env python3
"""
Fast Local Vision + Tool-Calling Computer-Use Agent for Ollama & llama.cpp (`llama-server`).

Connects local models (e.g., `qwen3.5:9b` or `qwen3.5:4b` on a local GPU) directly to the
`linux-computer-use` MCP stdio server (`tools/mcp_antigravity.sh`):
  - Uses Ollama's native `/api/chat` with REAL `"think": false` & `keep_alive: "30m"` so Qwen3.5
    responds in ~0.4-1.2 s/turn instead of burning 300 hidden thinking tokens!
  - Supports OpenAI `/v1/chat/completions` automatically for `llama-server` (`:8080`).
  - Guards against duplicate consecutive `desktop_inspect` loops and flushes stdin after tool runs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import termios
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

SYSTEM_PROMPT = (
    "Du bist ein blitzschneller, praeziser lokaler Linux-Desktop-Agent (X11/QWERTZ) mit direktem "
    "MCP-Zugriff auf den Rechner.\n"
    "Wichtige Regeln:\n"
    "1. Zum Oeffnen lokaler Linux-Programme nutze IMMER `app_launch(command=...)` (z.B. 'gnome-sudoku', "
    "'gnome-calculator', 'libreoffice --writer', 'nautilus', 'firefox'). Oeffne NICHT Firefox/Browser, "
    "wenn der Nutzer ein lokales Linux-Programm verlangt!\n"
    "2. Nur fuer Webseiten/Google nutze direkt `open_url(url='https://www.google.com/search?q=...')`.\n"
    "3. Tippe NIEMALS Programmnamen blind ins eigene Terminal und schliesse NIEMALS das Terminal mit alt+f4!\n"
    "4. Buendle mehrere Maus-/Tastatur-Schritte in EINEM Aufruf von `desktop_run_steps` "
    "(inkl. `click`, `type`, `hotkey`, `wait_change`, `jepa_click`). Die Maus faehrt dabei automatisch sichtbar.\n"
    "5. Schreibe NIEMALS 'Ich werde jetzt...' oder 'Ich warte kurz...' ohne ein Tool aufzurufen – "
    "rufe das naechste Tool SOFORT auf! Beende erst mit Text, wenn das Endziel wirklich erreicht ist."
)


class McpStdioClient:
    """Minimal zero-dependency JSON-RPC 2.0 MCP client over stdio."""

    def __init__(self, launcher_path: str) -> None:
        self.launcher_path = launcher_path
        self._req_id = 0
        self.proc = subprocess.Popen(
            [launcher_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._initialize()

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _send(self, payload: Dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def _recv_response(self, expected_id: int) -> Dict[str, Any]:
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"MCP server closed unexpectedly. stderr={err.strip()}")
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            if msg.get("id") == expected_id:
                if "error" in msg:
                    raise RuntimeError(f"MCP error: {msg['error']}")
                return msg["result"]

    def _initialize(self) -> None:
        rid = self._next_id()
        self._send(
            {
                "jsonrpc": "2.0",
                "id": rid,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "linux-cu-local-agent", "version": "1.1.0"},
                },
            }
        )
        self._recv_response(rid)
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def list_tools(self) -> List[Dict[str, Any]]:
        rid = self._next_id()
        self._send({"jsonrpc": "2.0", "id": rid, "method": "tools/list", "params": {}})
        res = self._recv_response(rid)
        return list(res.get("tools", []))

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        rid = self._next_id()
        self._send(
            {
                "jsonrpc": "2.0",
                "id": rid,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments or {}},
            }
        )
        return self._recv_response(rid)

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def mcp_tools_to_openai(mcp_tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for t in mcp_tools:
        schema = t.get("inputSchema") or {"type": "object", "properties": {}}
        out.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": (t.get("description") or "").strip(),
                    "parameters": schema,
                },
            }
        )
    return out


def http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 120.0) -> Dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def detect_backend(explicit_url: Optional[str]) -> Tuple[str, str, List[str]]:
    """
    Detect backend mode:
      - Returns (mode, base_url, models) where mode is 'ollama' (native /api/chat with REAL think=false!)
        or 'openai' (for llama-server /v1/chat/completions).
    """
    if explicit_url:
        u = explicit_url.rstrip("/")
        # Check if explicit URL points to Ollama
        root = u[:-3] if u.endswith("/v1") else u
        try:
            tags = http_json(f"{root}/api/tags", timeout=2.5)
            models = [m.get("name", "") for m in tags.get("models", []) if m.get("name")]
            return "ollama", root, models
        except Exception:
            v1 = u if u.endswith("/v1") else f"{u}/v1"
            res = http_json(f"{v1}/models", timeout=3.0)
            models = [m.get("id", "") for m in res.get("data", []) if m.get("id")]
            return "openai", v1, models

    # Auto-probe Ollama native API first (11434)
    try:
        tags = http_json("http://127.0.0.1:11434/api/tags", timeout=2.5)
        models = [m.get("name", "") for m in tags.get("models", []) if m.get("name")]
        return "ollama", "http://127.0.0.1:11434", models
    except Exception:
        pass

    # Fallback: llama-server (8080)
    try:
        res = http_json("http://127.0.0.1:8080/v1/models", timeout=2.5)
        models = [m.get("id", "") for m in res.get("data", []) if m.get("id")]
        return "openai", "http://127.0.0.1:8080/v1", models
    except Exception as exc:
        raise RuntimeError(
            "Kein lokaler Ollama- (11434) oder llama-server-Endpunkt (8080) erreichbar.\n"
            f"Fehler: {exc}"
        ) from exc


def pick_default_model(models: List[str], explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    for pref in ("qwen3.5:4b", "qwen3.5:9b", "qwen3.5", "qwen2.5vl", "qwen2.5:7b", "qwen"):
        for m in models:
            if pref in m.lower():
                return m
    if models:
        return models[0]
    raise RuntimeError("Kein Modell auf dem lokalen Server gefunden. Bitte --model angeben.")


def parse_inline_tool_calls(content: str) -> List[Dict[str, Any]]:
    """Fallback parser if a local quant emits `<tool_call>{...}</tool_call>` in text."""
    calls: List[Dict[str, Any]] = []
    for idx, match in enumerate(re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.S)):
        try:
            obj = json.loads(match.group(1))
            if "name" in obj:
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                calls.append({"id": f"inline_{idx}", "name": obj["name"], "arguments": args})
        except Exception:
            continue
    return calls


def prune_old_images(messages: List[Dict[str, Any]], mode: str, keep_last: int = 1) -> None:
    """Keep only the newest `keep_last` screenshots so 8 GiB VRAM stays fast and never overflows."""
    if mode == "ollama":
        img_idxs = [i for i, m in enumerate(messages) if m.get("images")]
        for idx in img_idxs[:-keep_last] if keep_last > 0 else img_idxs:
            messages[idx] = {
                "role": messages[idx].get("role", "user"),
                "content": "[Aelterer Screenshot entfernt]",
            }
    else:
        img_idxs = [
            i
            for i, m in enumerate(messages)
            if m.get("role") == "user"
            and isinstance(m.get("content"), list)
            and any(p.get("type") == "image_url" for p in m["content"])
        ]
        for idx in img_idxs[:-keep_last] if keep_last > 0 else img_idxs:
            messages[idx] = {"role": "user", "content": "[Aelterer Screenshot entfernt]"}


def _flush_stdin() -> None:
    try:
        if sys.stdin.isatty():
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        pass


def _call_llm(
    mode: str,
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    openai_tools: List[Dict[str, Any]],
    enable_thinking: bool,
    temperature: float = 0.1,
) -> Tuple[str, List[Dict[str, Any]], float, float]:
    """
    Returns `(content_text, normalized_tool_calls, elapsed_ms, tok_per_sec)`.
    Each normalized tool call is `{"id": str, "name": str, "arguments": dict}`.
    """
    t0 = time.perf_counter()
    if mode == "ollama":
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": openai_tools,
            "stream": False,
            "think": bool(enable_thinking),
            "keep_alive": "30m",
            "options": {
                "temperature": temperature,
                "num_ctx": 8192 if enable_thinking else 4096,
                "num_predict": 2048 if enable_thinking else 384,
            },
        }
        resp = http_json(f"{base_url}/api/chat", payload=payload, timeout=180.0)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        msg = resp.get("message") or {}
        content = (msg.get("content") or "").strip()
        raw_tcs = msg.get("tool_calls") or []
        norm_tcs: List[Dict[str, Any]] = []
        for idx, tc in enumerate(raw_tcs):
            fn = tc.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args)
            norm_tcs.append({"id": tc.get("id", f"call_{idx}"), "name": fn["name"], "arguments": args})
        eval_cnt = int(resp.get("eval_count") or 0)
        eval_ns = int(resp.get("eval_duration") or 0)
        tps = (eval_cnt / (eval_ns / 1e9)) if (eval_cnt > 0 and eval_ns > 0) else 0.0
        return content, norm_tcs, dt_ms, tps

    # OpenAI-compatible mode (`llama-server`)
    payload = {
        "model": model,
        "messages": messages,
        "tools": openai_tools,
        "tool_choice": "auto",
        "temperature": 0.1,
        "max_tokens": 384,
    }
    if not enable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    resp = http_json(f"{base_url}/chat/completions", payload=payload, timeout=180.0)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    msg = resp["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    norm_tcs = []
    for idx, tc in enumerate(msg.get("tool_calls") or []):
        fn = tc["function"]
        raw_args = fn.get("arguments", "{}")
        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
        norm_tcs.append({"id": tc.get("id", f"call_{idx}"), "name": fn["name"], "arguments": args})
    comp_tok = int((resp.get("usage") or {}).get("completion_tokens") or 0)
    tps = (comp_tok / (dt_ms / 1000.0)) if (comp_tok > 0 and dt_ms > 0) else 0.0
    return content, norm_tcs, dt_ms, tps


def run_task(
    mode: str,
    base_url: str,
    model: str,
    mcp: McpStdioClient,
    openai_tools: List[Dict[str, Any]],
    user_task: str,
    max_turns: int = 10,
    use_vision: bool = True,
    enable_thinking: bool = False,
) -> str:
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_task},
    ]
    last_inspect_sig: Optional[str] = None
    active_win_hint: Optional[str] = None
    nudges = 0
    PROMISE_PHRASES = (
        "ich werde",
        "ich warte",
        "als naechstes",
        "als nächstes",
        "weitermachen",
        "pruefe dann",
        "prüfe dann",
        "klicke nun",
        "beginnen wir",
    )

    for turn in range(1, max_turns + 1):
        prune_old_images(messages, mode=mode, keep_last=1)
        content_text = ""
        tool_calls: List[Dict[str, Any]] = []
        dt_ms = 0.0
        tps = 0.0
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            temp = 0.1 if attempt == 0 else (0.35 if attempt == 1 else 0.55)
            try:
                content_text, tool_calls, dt_ms, tps = _call_llm(
                    mode, base_url, model, messages, openai_tools, enable_thinking, temperature=temp
                )
                last_exc = None
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if use_vision and ("image" in body.lower() or "vision" in body.lower() or "mmproj" in body.lower()):
                    print("[WARN] Server lehnt Bilder ab (kein Vision/mmproj) -> Text/Hitbox-Modus.")
                    use_vision = False
                    prune_old_images(messages, mode=mode, keep_last=0)
                    last_exc = exc
                    continue
                if exc.code == 500 and ("xml" in body.lower() or "syntax" in body.lower() or "parse" in body.lower()):
                    print(f"[WARN] Ollama XML-Tool-Parser-Schluckauf (Versuch {attempt + 1}/3) -> automatischer Retry...")
                    last_exc = RuntimeError(f"LLM HTTP 500: {body}")
                    continue
                raise RuntimeError(f"LLM HTTP {exc.code}: {body}") from exc
        if last_exc is not None:
            raise last_exc

        if not tool_calls and content_text and "<tool_call>" in content_text:
            tool_calls = parse_inline_tool_calls(content_text)

        # Store assistant turn in backend-appropriate format
        if mode == "ollama":
            a_msg: Dict[str, Any] = {"role": "assistant", "content": content_text}
            if tool_calls:
                a_msg["tool_calls"] = [
                    {"function": {"name": tc["name"], "arguments": tc["arguments"]}} for tc in tool_calls
                ]
            messages.append(a_msg)
        else:
            a_msg = {"role": "assistant", "content": content_text}
            if tool_calls:
                a_msg["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                        },
                    }
                    for tc in tool_calls
                ]
            messages.append(a_msg)

        if not tool_calls:
            low_txt = content_text.lower()
            if nudges < 3 and turn < max_turns and any(p in low_txt for p in PROMISE_PHRASES):
                nudges += 1
                print(f"[Turn {turn} | {dt_ms:.0f} ms | {tps:.1f} tok/s] [Auto-Continue #{nudges}] Modell hat Schritt nur angekuendigt -> stoße Tool-Ausfuehrung an...")
                messages.append(
                    {
                        "role": "user",
                        "content": "Kuendige es nicht nur an – fuehre den naechsten Schritt JETZT direkt mit einem MCP-Tool-Aufruf aus!",
                    }
                )
                continue
            print(f"[Turn {turn} | {dt_ms:.0f} ms | {tps:.1f} tok/s] Fertig.")
            return content_text

        for tc in tool_calls:
            tname = tc["name"]
            args = dict(tc["arguments"] or {})
            # Auto-crop empty desktop_inspect({}) to the most recently launched/focused window for crisp 1:1 HD view!
            if tname == "desktop_inspect" and not args.get("window_query") and active_win_hint:
                args["window_query"] = active_win_hint
            print(f"[Turn {turn} | {dt_ms:.0f} ms | {tps:.1f} tok/s] -> MCP {tname}({json.dumps(args, ensure_ascii=False)})")

            if tname == "desktop_inspect":
                sig = json.dumps(args, sort_keys=True)
                if sig == last_inspect_sig:
                    guard_txt = (
                        "STOPP: Du hast exakt diesen Screenshot gerade schon erhalten. "
                        "Nutze entweder desktop_inspect(window_query='Firefox') fuer eine scharfe Fenster-Ansicht "
                        "oder fuehre jetzt direkt einen Klick/Aktion aus!"
                    )
                    print("   <- [Loop-Guard] Identisches desktop_inspect blockiert.")
                    if mode == "ollama":
                        messages.append({"role": "tool", "name": tname, "content": guard_txt})
                    else:
                        messages.append({"role": "tool", "tool_call_id": tc["id"], "name": tname, "content": guard_txt})
                    continue
                last_inspect_sig = sig
            else:
                last_inspect_sig = None

            t_mcp = time.perf_counter()
            result = mcp.call_tool(tname, args)
            mcp_ms = (time.perf_counter() - t_mcp) * 1000.0

            texts: List[str] = []
            images: List[Tuple[str, str]] = []
            for item in result.get("content", []):
                if item.get("type") == "text":
                    texts.append(item.get("text", ""))
                elif item.get("type") == "image":
                    mime = item.get("mimeType") or item.get("mime_type") or "image/jpeg"
                    images.append((mime, item.get("data", "")))

            tool_text = "\n".join(texts).strip() or "(ok)"
            print(f"   <- MCP OK in {mcp_ms:.0f} ms | {len(images)} img | {tool_text.splitlines()[0][:110]}")

            # Track latest launched/focused window ID for crisp 1:1 window cropping on next desktop_inspect
            if tname in ("app_launch", "open_url", "window_focus"):
                m_wid = re.search(r"0x[0-9a-fA-F]+", tool_text)
                if m_wid:
                    active_win_hint = m_wid.group(0)

            if mode == "ollama":
                messages.append({"role": "tool", "name": tname, "content": tool_text})
                if use_vision and images:
                    messages.append(
                        {
                            "role": "user",
                            "content": f"[Live-Screenshot nach {tname}. Fuehre jetzt die naechste Aktion aus oder beende.]",
                            "images": [b64 for _, b64 in images[:2]],
                        }
                    )
            else:
                messages.append({"role": "tool", "tool_call_id": tc["id"], "name": tname, "content": tool_text})
                if use_vision and images:
                    parts: List[Dict[str, Any]] = [
                        {"type": "text", "text": f"[Live-Screenshot nach {tname}]"}
                    ]
                    for mime, b64 in images[:2]:
                        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
                    messages.append({"role": "user", "content": parts})

    return "Maximale Anzahl Zuege erreicht."


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Schneller lokaler Ollama / llama-server Computer-Use Agent mit CUDA-JEPA MCP"
    )
    parser.add_argument("task", nargs="*", help="Auftrag (leer lassen fuer interaktiven Chat)")
    parser.add_argument("--url", default=None, help="Backend URL (Default: Auto Ollama:11434 / llama-server:8080)")
    parser.add_argument("--model", default=None, help="Modellname, z.B. qwen3.5:9b oder qwen3.5:4b")
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--no-vision", action="store_true", help="Nur Fenster-Hitboxen/Text ohne Bilder")
    parser.add_argument("--think", action="store_true", help="Thinking-Tokens aktivieren (langsamer)")
    args = parser.parse_args()

    mode, base_url, avail_models = detect_backend(args.url)
    model = pick_default_model(avail_models, args.model)
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    launcher = os.path.join(root_dir, "tools", "mcp_antigravity.sh")

    print(f"[Local Agent] Backend : {base_url} (mode={mode})")
    print(f"[Local Agent] Model   : {model} (Vision={'OFF' if args.no_vision else 'ON'}, Think={'ON' if args.think else 'OFF'})")
    mcp = McpStdioClient(launcher)
    try:
        mcp_tools = mcp.list_tools()
        openai_tools = mcp_tools_to_openai(mcp_tools)
        print(f"[Local Agent] MCP     : {len(openai_tools)} Tools bereit ({', '.join(t['name'] for t in mcp_tools)})")

        if args.task:
            prompt = " ".join(args.task).strip()
            answer = run_task(
                mode,
                base_url,
                model,
                mcp,
                openai_tools,
                prompt,
                max_turns=args.max_turns,
                use_vision=not args.no_vision,
                enable_thinking=args.think,
            )
            print("\n" + answer)
            return 0

        print("\nInteraktiver Modus gestartet (Tippe 'exit' zum Beenden; Maus in Ecke (0,0) = Not-Stopp):")
        while True:
            _flush_stdin()
            try:
                line = input("\nLinux-KI> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line or line.lower() in ("exit", "quit", "q"):
                break
            try:
                answer = run_task(
                    mode,
                    base_url,
                    model,
                    mcp,
                    openai_tools,
                    line,
                    max_turns=args.max_turns,
                    use_vision=not args.no_vision,
                    enable_thinking=args.think,
                )
                print("\n" + answer)
            except Exception as exc:
                print(f"\n[Fehler im Auftrag] {exc}\n(Session bleibt aktiv – du kannst direkt weiter tippen.)")
        return 0
    finally:
        mcp.close()


if __name__ == "__main__":
    sys.exit(main())
