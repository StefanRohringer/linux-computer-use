"""
Model Context Protocol (MCP) Stdio Server for Linux Computer-Use in Antigravity (Gemini) & Local LLMs.

Exposes:
  - Fast JPEG Dual-View Overview + 1:1 Sub-Region Fovea Magnifier + X11 Window Hitboxes
  - Visible smooth-glide mouse (`3t^2 - 2t^3`) & German QWERTZ keyboard control
  - Single-turn `desktop_run_steps` batching (including JEPA `wait_change`, `wait_stable`, `jepa_click`)
  - CUDA FP16 Platonic JEPA (`DINOv2-S/14` + `16x16` Spatial Patch Localization):
      `jepa_remember_target`, `jepa_find_and_click`, `jepa_targets`
"""

from __future__ import annotations

import base64
import glob
import os
import re
import shlex
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServer
import mcp.types as types

from .platonic_vision import PlatonicVisionEngine
from .x11_driver import X11Controller

ContentBlock = Union[types.TextContent, types.ImageContent]

mcp = _MCPServer("linux-computer-use")

_ctrl: Optional[X11Controller] = None
_platonic: Optional[PlatonicVisionEngine] = None


def _get_ctrl() -> X11Controller:
    global _ctrl
    if _ctrl is None or getattr(_ctrl, "dpy", None) is None:
        _ctrl = X11Controller(failsafe=True)
    return _ctrl


def _get_platonic() -> PlatonicVisionEngine:
    global _platonic
    if _platonic is None:
        _platonic = PlatonicVisionEngine()
    return _platonic


def _format_windows_summary(ctrl: X11Controller, max_items: int = 18) -> str:
    wins = ctrl.list_windows()
    if not wins:
        return "Windows: (none reported by wmctrl)"
    lines = [f"Windows ({len(wins)} open):"]
    for w in wins[:max_items]:
        cx = w.x + w.w // 2
        cy = w.y + w.h // 2
        lines.append(
            f"  - {w.win_id} [{w.x},{w.y} {w.w}x{w.h} center=({cx},{cy})] ({w.wm_class}) {w.title}"
        )
    return "\n".join(lines)


def _grab_search_region(ctrl: X11Controller, window_query: Optional[str]) -> Tuple[Any, int, int]:
    """Grab either a matched X11 window rectangle or the full screen."""
    if window_query:
        q = window_query.strip().lower()
        for w in ctrl.list_windows():
            if q in w.win_id.lower() or q in w.title.lower() or q in w.wm_class.lower():
                img = ctrl.grab_region(w.x, w.y, w.w, w.h)
                return img, w.x, w.y
    return ctrl.grab_raw_screen(), 0, 0


def _jepa_wait_change(
    ctrl: X11Controller,
    timeout_ms: int = 2500,
    threshold: float = 0.025,
    poll_ms: int = 35,
) -> str:
    prh = _get_platonic()
    if not prh.ready:
        time.sleep(min(0.4, timeout_ms / 1000.0))
        return "wait_change(JEPA offline -> 400 ms fallback)"
    z0, _ = prh.encode_pil(ctrl.grab_raw_screen())
    t0 = time.perf_counter()
    deadline = t0 + max(0.1, min(15.0, timeout_ms / 1000.0))
    last_d = 0.0
    polls = 0
    while time.perf_counter() < deadline:
        time.sleep(max(0.015, poll_ms / 1000.0))
        polls += 1
        d, _, _ = prh.screen_change_distance(z0, ctrl.grab_raw_screen())
        last_d = d
        if d >= threshold:
            dt = (time.perf_counter() - t0) * 1000.0
            return f"wait_change(CHANGED dist={d:.4f} in {dt:.0f} ms, {polls} JEPA polls)"
    dt = (time.perf_counter() - t0) * 1000.0
    return f"wait_change(timeout {dt:.0f} ms, max_dist={last_d:.4f})"


def _jepa_wait_stable(
    ctrl: X11Controller,
    timeout_ms: int = 2500,
    stable_ms: int = 200,
    threshold: float = 0.008,
) -> str:
    prh = _get_platonic()
    if not prh.ready:
        time.sleep(min(0.3, stable_ms / 1000.0))
        return "wait_stable(JEPA offline -> fallback)"
    z_prev, _ = prh.encode_pil(ctrl.grab_raw_screen())
    t0 = time.perf_counter()
    deadline = t0 + max(0.2, min(15.0, timeout_ms / 1000.0))
    stable_since: Optional[float] = None
    while time.perf_counter() < deadline:
        time.sleep(0.04)
        d, z_now, _ = prh.screen_change_distance(z_prev, ctrl.grab_raw_screen())
        z_prev = z_now
        now = time.perf_counter()
        if d <= threshold:
            if stable_since is None:
                stable_since = now
            elif (now - stable_since) * 1000.0 >= stable_ms:
                return f"wait_stable(STABLE dist={d:.4f} in {(now - t0) * 1000.0:.0f} ms)"
        else:
            stable_since = None
    return f"wait_stable(timeout {(time.perf_counter() - t0) * 1000.0:.0f} ms)"


@mcp.tool()
def desktop_inspect(
    window_query: Optional[str] = None,
    fovea_x: Optional[int] = None,
    fovea_y: Optional[int] = None,
    include_fovea: bool = False,
    fovea_size: int = 320,
    include_platonic: bool = False,
) -> List[ContentBlock]:
    """
    Fast live Linux X11 desktop capture (single-pass JPEG):
      - Pass `window_query="Firefox"` (recommended on multi-monitor setups!) to capture ONLY that
        window at crisp 1280x720 HD resolution with REAL screen-space coordinate ticks (100px step)!
      - Omit `window_query` for the full desktop overview.
      - Set `include_fovea=True` or `fovea_x`/`fovea_y` for a 1:1 native-pixel magnifier crop.
    Always pass REAL screen coordinates `(0..screen_w-1, 0..screen_h-1)` to mouse tools!
    """
    ctrl = _get_ctrl()
    want_fovea = bool(include_fovea or fovea_x is not None or fovea_y is not None or include_platonic)
    region_rect = None
    matched_label = "Full Desktop"
    if window_query:
        q = window_query.strip().lower()
        for w in ctrl.list_windows():
            if q in w.win_id.lower() or q in w.title.lower() or q in w.wm_class.lower():
                region_rect = (w.x, w.y, w.w, w.h)
                matched_label = f"Window '{w.title}' [{w.x},{w.y} {w.w}x{w.h}]"
                break

    t0 = time.perf_counter()
    cap = ctrl.capture_dual_view(
        fovea_x=fovea_x,
        fovea_y=fovea_y,
        fovea_size=fovea_size,
        max_overview_width=1280,
        draw_overlay=True,
        include_fovea=want_fovea,
        img_format="JPEG",
        save_to_disk=False,
        region_rect=region_rect,
    )
    cap_ms = (time.perf_counter() - t0) * 1000.0
    sw, sh = int(cap["screen_w"]), int(cap["screen_h"])
    rx0, ry0, rw, rh = cap["region_rect"]
    mx, my = int(cap["mouse_x"]), int(cap["mouse_y"])
    fx, fy = cap["fovea_center"]
    ox, oy = cap["fovea_origin"]
    fsize = int(cap["fovea_size"])

    lines = [
        f"Display: {ctrl.display_name} | Screen: {sw}x{sh} | Captured: {matched_label} (origin={rx0},{ry0} size={rw}x{rh}) | {cap_ms:.1f} ms",
        f"Cursor : ({mx}, {my}) | Ticks on image show REAL screen coordinates!"
        + (f" | 1:1 Fovea: origin=({ox},{oy}) size={fsize}x{fsize} center=({fx},{fy})" if want_fovea else ""),
        _format_windows_summary(ctrl),
    ]

    if include_platonic and cap["fovea_image"] is not None:
        prh = _get_platonic()
        if prh.ready:
            top_f, ms = prh.classify_topk(cap["fovea_image"], top_k=2)
            tags = " | ".join(f"{lbl} (cos={sc:+.3f})" for sc, lbl in top_f)
            lines.append(f"Platonic JEPA ({prh.device.type} {ms:.1f} ms): {tags}")

    out: List[ContentBlock] = [
        types.TextContent(type="text", text="\n".join(lines)),
        types.ImageContent(
            type="image",
            data=base64.b64encode(cap["overview_png_bytes"]).decode("ascii"),
            mimeType=str(cap["overview_mime"]),
        ),
    ]
    if want_fovea and cap["fovea_png_bytes"]:
        out.append(
            types.ImageContent(
                type="image",
                data=base64.b64encode(cap["fovea_png_bytes"]).decode("ascii"),
                mimeType=str(cap["fovea_mime"]),
            )
        )
    return out


@mcp.tool()
def jepa_remember_target(name: str, x: int, y: int, box_size: int = 128) -> str:
    """
    Save a UI button, icon, or input field centered at real screen pixel `(x, y)` into the
    persistent Platonic JEPA Target Bank (~5 ms on a CUDA GPU). Afterwards, `jepa_find_and_click`
    or `{"op": "jepa_click", "target": name}` finds and clicks it in ~15 ms without needing a screenshot!
    """
    ctrl = _get_ctrl()
    prh = _get_platonic()
    if not prh.ready:
        raise RuntimeError("Platonic JEPA bundle (PLATONIC.BIN) is not loaded.")
    sz = max(64, min(320, int(box_size)))
    half = sz // 2
    sw, sh = ctrl.screen_size()
    rx = max(0, min(sw - sz, int(x) - half))
    ry = max(0, min(sh - sz, int(y) - half))
    crop = ctrl.grab_region(rx, ry, sz, sz)
    res = prh.remember_target(name, crop, box_size=sz)
    return (
        f"Saved JEPA target '{res['name']}' from ({x},{y}) [{sz}x{sz}] in {res['encode_ms']} ms "
        f"on {prh.device.type} ({prh.device_name})."
    )


@mcp.tool()
def jepa_find_and_click(
    target: str,
    click: bool = True,
    button: str = "left",
    clicks: int = 1,
    window_query: Optional[str] = None,
    min_score: float = 0.50,
    duration_ms: int = 110,
) -> str:
    """
    Locate a previously remembered UI target anywhere on screen (or inside `window_query`) using
    CUDA FP16 DINOv2-S/14 16x16 coarse-to-fine spatial patch matching (~10-18 ms, zero LLM turn!),
    then smoothly glide the visible cursor to it and click if `score >= min_score`.
    """
    ctrl = _get_ctrl()
    prh = _get_platonic()
    if not prh.ready:
        raise RuntimeError("Platonic JEPA bundle (PLATONIC.BIN) is not loaded.")
    img, ox, oy = _grab_search_region(ctrl, window_query)
    hit = prh.locate_target_in_image(target, img, origin_x=ox, origin_y=oy, fovea_refine=True)
    if hit["score"] < min_score:
        return (
            f"JEPA target '{target}' below min_score ({hit['score']:.3f} < {min_score:.3f}) "
            f"best=({hit['x']},{hit['y']}) in {hit['ms']} ms on {hit['device']}. Not clicked."
        )
    if click:
        tx, ty = ctrl.click(hit["x"], hit["y"], button=button, clicks=clicks, glide=True, duration_ms=duration_ms)
        return (
            f"JEPA FOUND '{target}' score={hit['score']:.3f} in {hit['ms']} ms ({hit['device']}) "
            f"-> glided & clicked {button} x{clicks} at ({tx},{ty})."
        )
    tx, ty = ctrl.glide_to(hit["x"], hit["y"], duration_ms=duration_ms)
    return f"JEPA FOUND '{target}' score={hit['score']:.3f} in {hit['ms']} ms ({hit['device']}) -> moved to ({tx},{ty})."


@mcp.tool()
def jepa_targets() -> str:
    """Show active Platonic JEPA hardware acceleration (CUDA/CPU), latency, and all saved UI targets."""
    prh = _get_platonic()
    if not prh.ready:
        return "Platonic JEPA: NOT LOADED (PLATONIC.BIN missing)."
    tlist = prh.list_targets()
    names = ", ".join(f"{t['name']}({t['box_size']}px)" for t in tlist) if tlist else "(none yet)"
    return (
        f"Platonic JEPA: READY | Device: {prh.device.type} ({prh.device_name}, {prh.dtype}) | "
        f"Last encode: {prh.last_ms:.1f} ms | SHA: {prh.sha_prefix}\n"
        f"Saved UI targets ({len(tlist)}): {names}"
    )


@mcp.tool()
def desktop_run_steps(
    steps: List[Dict[str, Any]],
    inspect_after: str = "overview",
    default_glide_ms: int = 110,
) -> List[ContentBlock]:
    """
    Execute a whole multi-step mouse, keyboard & JEPA reflex workflow in ONE single MCP round-trip
    while keeping every cursor flight smoothly visible (`3t^2 - 2t^3`).

    Supported step objects in `steps`:
      - {"op": "focus", "query": "Firefox"}
      - {"op": "move", "x": 640, "y": 400, "duration_ms": 110}
      - {"op": "click", "x": 640, "y": 400, "button": "left", "clicks": 1, "duration_ms": 110}
      - {"op": "drag", "start_x": 100, "start_y": 100, "end_x": 400, "end_y": 300, "duration_ms": 180}
      - {"op": "scroll", "direction": "down", "ticks": 4, "x": 640, "y": 400}
      - {"op": "type", "text": "Hallo Welt!", "press_enter": true, "delay_ms": 4}
      - {"op": "hotkey", "combo": "ctrl+l"}
      - {"op": "wait", "ms": 150}
      - {"op": "wait_change", "timeout_ms": 2500, "threshold": 0.025}  (CUDA JEPA screen-change reflex!)
      - {"op": "wait_stable", "timeout_ms": 2500, "stable_ms": 200}    (CUDA JEPA animation-done reflex!)
      - {"op": "jepa_click", "target": "calc_7", "button": "left", "window_query": null, "min_score": 0.50}

    `inspect_after`: "overview" (default, fast single JPEG), "fovea" (~1 ms 1:1 crop around final cursor),
    "both" (overview + 1:1 fovea), or "none".
    """
    ctrl = _get_ctrl()
    t0 = time.perf_counter()
    log: List[str] = []

    for idx, step in enumerate(steps[:32], start=1):
        op = str(step.get("op", "")).strip().lower()
        if op in ("focus", "window_focus"):
            msg = ctrl.focus_window(str(step.get("query", "")))
            log.append(f"{idx}. focus -> {msg}")
        elif op in ("launch", "app_launch"):
            msg = app_launch(str(step.get("command", "")), wait_window_ms=int(step.get("wait_window_ms", 2500)))
            log.append(f"{idx}. launch -> {msg}")
        elif op == "open_url":
            msg = open_url(str(step.get("url", "")), browser=str(step.get("browser", "firefox")))
            log.append(f"{idx}. open_url -> {msg}")
        elif op in ("move", "mouse_move"):
            dur = int(step.get("duration_ms", default_glide_ms))
            tx, ty = ctrl.glide_to(int(step["x"]), int(step["y"]), duration_ms=dur)
            log.append(f"{idx}. move -> ({tx},{ty})")
        elif op in ("click", "mouse_click"):
            dur = int(step.get("duration_ms", default_glide_ms))
            x = int(step["x"]) if "x" in step and step["x"] is not None else None
            y = int(step["y"]) if "y" in step and step["y"] is not None else None
            btn = str(step.get("button", "left"))
            cnt = int(step.get("clicks", 1))
            tx, ty = ctrl.click(x=x, y=y, button=btn, clicks=cnt, glide=True, duration_ms=dur)
            log.append(f"{idx}. click({btn} x{cnt}) -> ({tx},{ty})")
        elif op in ("drag", "mouse_drag"):
            dur = int(step.get("duration_ms", max(120, default_glide_ms)))
            s_pt, e_pt = ctrl.drag(
                int(step["start_x"]),
                int(step["start_y"]),
                int(step["end_x"]),
                int(step["end_y"]),
                button=str(step.get("button", "left")),
                duration_ms=dur,
            )
            log.append(f"{idx}. drag {s_pt}->{e_pt}")
        elif op in ("scroll", "mouse_scroll"):
            x = int(step["x"]) if "x" in step and step["x"] is not None else None
            y = int(step["y"]) if "y" in step and step["y"] is not None else None
            tx, ty = ctrl.scroll(
                ticks=int(step.get("ticks", 4)),
                direction=str(step.get("direction", "down")),
                x=x,
                y=y,
            )
            log.append(f"{idx}. scroll({step.get('direction', 'down')}) @ ({tx},{ty})")
        elif op in ("type", "keyboard_type"):
            n = ctrl.type_text(
                str(step.get("text", "")),
                delay_ms=int(step.get("delay_ms", 4)),
                press_enter=bool(step.get("press_enter", False)),
            )
            log.append(f"{idx}. type({n} chars)")
        elif op in ("hotkey", "keyboard_hotkey"):
            fired = ctrl.hotkey(str(step.get("combo", "")))
            log.append(f"{idx}. hotkey({fired})")
        elif op == "wait":
            ms = max(0, min(5000, int(step.get("ms", 120))))
            time.sleep(ms / 1000.0)
            log.append(f"{idx}. wait({ms} ms)")
        elif op == "wait_change":
            msg = _jepa_wait_change(
                ctrl,
                timeout_ms=int(step.get("timeout_ms", 2500)),
                threshold=float(step.get("threshold", 0.025)),
            )
            log.append(f"{idx}. {msg}")
        elif op == "wait_stable":
            msg = _jepa_wait_stable(
                ctrl,
                timeout_ms=int(step.get("timeout_ms", 2500)),
                stable_ms=int(step.get("stable_ms", 200)),
                threshold=float(step.get("threshold", 0.008)),
            )
            log.append(f"{idx}. {msg}")
        elif op == "jepa_click":
            prh = _get_platonic()
            img, ox, oy = _grab_search_region(ctrl, step.get("window_query"))
            hit = prh.locate_target_in_image(str(step["target"]), img, origin_x=ox, origin_y=oy, fovea_refine=True)
            min_sc = float(step.get("min_score", 0.50))
            if hit["score"] < min_sc:
                log.append(f"{idx}. jepa_click('{step['target']}') MISS score={hit['score']:.3f} < {min_sc:.3f}")
                break
            dur = int(step.get("duration_ms", default_glide_ms))
            tx, ty = ctrl.click(
                hit["x"],
                hit["y"],
                button=str(step.get("button", "left")),
                clicks=int(step.get("clicks", 1)),
                glide=True,
                duration_ms=dur,
            )
            log.append(f"{idx}. jepa_click('{step['target']}', score={hit['score']:.3f}, {hit['ms']} ms) -> ({tx},{ty})")
        else:
            raise ValueError(f"Step #{idx}: unknown op '{op}'.")

    total_ms = (time.perf_counter() - t0) * 1000.0
    mode = (inspect_after or "none").strip().lower()
    summary = f"Executed {len(log)} step(s) in {total_ms:.0f} ms:\n" + "\n".join(log)

    if mode == "none":
        return [types.TextContent(type="text", text=summary)]

    time.sleep(0.06)
    mx, my = ctrl.pointer_position()
    if mode == "fovea":
        fv = ctrl.capture_fovea_fast(fovea_x=mx, fovea_y=my, fovea_size=320, img_format="JPEG")
        return [
            types.TextContent(type="text", text=summary + f"\nFinal cursor: ({mx},{my})"),
            types.ImageContent(
                type="image",
                data=base64.b64encode(fv["fovea_bytes"]).decode("ascii"),
                mimeType=str(fv["fovea_mime"]),
            ),
        ]

    want_fovea = mode == "both"
    cap = ctrl.capture_dual_view(
        fovea_x=mx,
        fovea_y=my,
        include_fovea=want_fovea,
        max_overview_width=1280,
        img_format="JPEG",
        save_to_disk=False,
    )
    out: List[ContentBlock] = [
        types.TextContent(
            type="text",
            text=summary + f"\nFinal cursor: ({mx},{my}) | Screen: {cap['screen_w']}x{cap['screen_h']}",
        ),
        types.ImageContent(
            type="image",
            data=base64.b64encode(cap["overview_png_bytes"]).decode("ascii"),
            mimeType=str(cap["overview_mime"]),
        ),
    ]
    if want_fovea and cap["fovea_png_bytes"]:
        out.append(
            types.ImageContent(
                type="image",
                data=base64.b64encode(cap["fovea_png_bytes"]).decode("ascii"),
                mimeType=str(cap["fovea_mime"]),
            )
        )
    return out


@mcp.tool()
def mouse_move(x: int, y: int, duration_ms: int = 110) -> str:
    """
    Smoothly glide the visible Linux mouse cursor to screen pixel `(x, y)` using Open OS
    cubic ease-in-out (`3*t^2 - 2*t^3`). Move physical mouse to `(0, 0)` top-left to abort.
    """
    ctrl = _get_ctrl()
    tx, ty = ctrl.glide_to(x, y, duration_ms=duration_ms)
    return f"Glided cursor to ({tx}, {ty})."


@mcp.tool()
def mouse_click(
    x: Optional[int] = None,
    y: Optional[int] = None,
    button: str = "left",
    clicks: int = 1,
    duration_ms: int = 110,
    return_fovea_after: bool = False,
) -> List[ContentBlock]:
    """
    Smoothly glide to screen pixel `(x, y)` (or stay at current cursor if omitted) and click
    `button` ('left', 'right', 'middle') `clicks` times (1=single, 2=double-click).
    Set `return_fovea_after=True` to attach a ~1 ms 1:1 Fovea crop around the clicked point.
    """
    ctrl = _get_ctrl()
    tx, ty = ctrl.click(
        x=x,
        y=y,
        button=button,
        clicks=clicks,
        glide=True,
        duration_ms=duration_ms,
    )
    msg = f"Clicked {button} x{clicks} at ({tx}, {ty})."
    if not return_fovea_after:
        return [types.TextContent(type="text", text=msg)]

    time.sleep(0.06)
    fv = ctrl.capture_fovea_fast(fovea_x=tx, fovea_y=ty, fovea_size=320, img_format="JPEG")
    return [
        types.TextContent(type="text", text=f"{msg} Post-click 1:1 Fovea around ({tx}, {ty}):"),
        types.ImageContent(
            type="image",
            data=base64.b64encode(fv["fovea_bytes"]).decode("ascii"),
            mimeType=str(fv["fovea_mime"]),
        ),
    ]


@mcp.tool()
def mouse_drag(
    start_x: int,
    start_y: int,
    end_x: int,
    end_y: int,
    button: str = "left",
    duration_ms: int = 180,
) -> str:
    """Smoothly glide to `(start_x, start_y)`, hold `button`, drag visibly to `(end_x, end_y)`, and release."""
    ctrl = _get_ctrl()
    s_pt, e_pt = ctrl.drag(start_x, start_y, end_x, end_y, button=button, duration_ms=duration_ms)
    return f"Dragged ({button}) from {s_pt} to {e_pt}."


@mcp.tool()
def mouse_scroll(
    ticks: int = 4,
    direction: str = "down",
    x: Optional[int] = None,
    y: Optional[int] = None,
) -> str:
    """Scroll the mouse wheel ('down', 'up', 'left', 'right') by `ticks`, optionally gliding to `(x, y)` first."""
    ctrl = _get_ctrl()
    tx, ty = ctrl.scroll(ticks=ticks, direction=direction, x=x, y=y)
    return f"Scrolled {direction} by {ticks} tick(s) at ({tx}, {ty})."


@mcp.tool()
def keyboard_type(text: str, press_enter: bool = False, delay_ms: int = 4) -> str:
    """
    Type UTF-8 / German QWERTZ text (supports Umlauts äöüßÄÖÜ€, @{}[]\\|~, punctuation) into
    the currently focused X11 window. Set `press_enter=True` to press Return at the end.
    """
    ctrl = _get_ctrl()
    n = ctrl.type_text(text, delay_ms=delay_ms, press_enter=press_enter)
    suffix = " + Return" if press_enter else ""
    return f"Typed {n} character(s){suffix}."


@mcp.tool()
def keyboard_hotkey(combo: str) -> str:
    """
    Send a keyboard key or shortcut combination to X11, e.g.:
    'Return', 'Escape', 'BackSpace', 'Tab', 'ctrl+c', 'ctrl+v', 'ctrl+l', 'ctrl+t', 'ctrl+w',
    'alt+Tab', 'ctrl+shift+t', 'Super_L'.
    """
    ctrl = _get_ctrl()
    fired = ctrl.hotkey(combo)
    return f"Pressed hotkey '{fired}'."


def _resolve_linux_command(command: str) -> List[str]:
    """
    Dynamically resolve an application query against PATH and standard FreeDesktop `.desktop`
    entries (`/usr/share/applications` and `~/.local/share/applications`) with zero hardcoded aliases.
    """
    cmd_str = command.strip()
    if not cmd_str:
        raise ValueError("Empty command.")
    argv = shlex.split(cmd_str)
    exe = argv[0]
    if shutil.which(exe):
        return argv

    low = exe.lower()
    word_pat = re.compile(rf"(?<![a-z0-9]){re.escape(low)}(?![a-z0-9])")
    desktop_dirs = [
        os.path.expanduser("~/.local/share/applications"),
        "/usr/local/share/applications",
        "/usr/share/applications",
        "/var/lib/snapd/desktop/applications",
        "/var/lib/flatpak/exports/share/applications",
    ]

    best_score = 0
    best_parts: Optional[List[str]] = None

    for ddir in desktop_dirs:
        if not os.path.isdir(ddir):
            continue
        for dpath in sorted(glob.glob(os.path.join(ddir, "*.desktop"))):
            try:
                with open(dpath, "r", encoding="utf-8", errors="ignore") as f:
                    lines = f.read().splitlines()
            except OSError:
                continue
            in_entry = False
            no_display = False
            exec_line = ""
            score = 0
            fname_low = os.path.basename(dpath).lower()
            if word_pat.search(fname_low):
                score = max(score, 45)

            for ln in lines:
                s = ln.strip()
                if not s or s.startswith("#"):
                    continue
                if s.startswith("["):
                    in_entry = s == "[Desktop Entry]"
                    continue
                if not in_entry or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                v_low = v.strip().lower()
                if k == "NoDisplay" and v_low == "true":
                    no_display = True
                elif k == "Exec" and not exec_line:
                    exec_line = v.strip()
                elif k in ("Name", "Name[de]"):
                    if v_low == low:
                        score = max(score, 100)
                    elif word_pat.search(v_low):
                        score = max(score, 85)
                elif k in ("GenericName", "GenericName[de]"):
                    if v_low == low:
                        score = max(score, 75)
                    elif word_pat.search(v_low):
                        score = max(score, 65)
                elif k in ("Keywords", "Keywords[de]"):
                    tokens = [t.strip() for t in v_low.replace(",", ";").split(";") if t.strip()]
                    if low in tokens:
                        score = max(score, 70)
                    elif any(word_pat.search(t) for t in tokens):
                        score = max(score, 50)

            if no_display or score <= best_score or not exec_line:
                continue
            try:
                parts = [p for p in shlex.split(exec_line) if not p.startswith("%")]
            except ValueError:
                continue
            # Skip `env VAR=VAL` wrapper if present when checking executable
            check_idx = 0
            if parts and parts[0] == "env":
                check_idx = 1
                while check_idx < len(parts) and "=" in parts[check_idx]:
                    check_idx += 1
            if check_idx < len(parts) and shutil.which(parts[check_idx]):
                best_score = score
                best_parts = parts

    if best_parts is not None:
        return best_parts + argv[1:]

    raise FileNotFoundError(
        f"No installed Linux executable or .desktop application matched '{exe}'."
    )


@mcp.tool()
def app_launch(command: str, wait_window_ms: int = 2500) -> str:
    """
    Launch a Linux desktop application directly on the active X11 DISPLAY.
    Dynamically discovers executables via PATH and FreeDesktop `.desktop` entries.
    Waits until the window opens and returns its `[x, y, w, h]` hitbox!
    """
    ctrl = _get_ctrl()
    argv = _resolve_linux_command(command)
    resolved_str = " ".join(shlex.quote(a) for a in argv)
    before_ids = {w.win_id for w in ctrl.list_windows()}

    env = dict(os.environ, DISPLAY=ctrl.display_name)
    if ctrl.xauthority:
        env["XAUTHORITY"] = ctrl.xauthority
    proc = subprocess.Popen(
        argv,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )

    deadline = time.perf_counter() + max(0.2, min(8.0, wait_window_ms / 1000.0))
    new_win = None
    while time.perf_counter() < deadline:
        time.sleep(0.12)
        for w in ctrl.list_windows():
            if w.win_id not in before_ids:
                new_win = w
                break
        if new_win is not None:
            break

    if new_win is not None:
        ctrl.focus_window(new_win.win_id)
        cx, cy = new_win.x + new_win.w // 2, new_win.y + new_win.h // 2
        return (
            f"Launched '{resolved_str}' (pid={proc.pid}) -> Window {new_win.win_id} '{new_win.title}' "
            f"[{new_win.x},{new_win.y} {new_win.w}x{new_win.h} center=({cx},{cy})]"
        )
    base_name = os.path.basename(argv[0])
    focus_msg = ctrl.focus_window(base_name)
    return f"Launched '{resolved_str}' (pid={proc.pid}). {focus_msg}"


@mcp.tool()
def open_url(url: str, browser: str = "firefox") -> str:
    """
    Open a web URL (http:// or https://) directly in the requested browser (or system default via
    xdg-open if unavailable) on the active Linux desktop, e.g. 'https://www.google.com/search?q=laptop'.
    Brings the browser window to the foreground.
    """
    clean = url.strip()
    if not clean:
        raise ValueError("Empty URL.")
    if "://" in clean:
        pass
    elif re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:(?!\d+(?:[/?#]|$))", clean):
        raise ValueError("Only http:// and https:// URLs are allowed.")
    else:
        clean = "https://" + clean
    low_url = clean.lower()
    if not (low_url.startswith("http://") or low_url.startswith("https://")):
        raise ValueError("Only http:// and https:// URLs are allowed.")
    bcmd = browser.strip() or "firefox"
    if not shutil.which(bcmd.split()[0]):
        if shutil.which("xdg-open"):
            bcmd = "xdg-open"
    return app_launch(f"{bcmd} {shlex.quote(clean)}", wait_window_ms=2500)


@mcp.tool()
def window_list() -> str:
    """List all visible X11 desktop windows with their exact `[x, y, w, h]` coordinates and center points."""
    ctrl = _get_ctrl()
    sw, sh = ctrl.screen_size()
    mx, my = ctrl.pointer_position()
    return f"Screen: {sw}x{sh} | Cursor: ({mx}, {my})\n" + _format_windows_summary(ctrl, max_items=40)


@mcp.tool()
def window_focus(query: str) -> str:
    """Bring an X11 window to the foreground by partial title, WM class, or hex window ID (e.g. '0x03200007')."""
    ctrl = _get_ctrl()
    return ctrl.focus_window(query)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
