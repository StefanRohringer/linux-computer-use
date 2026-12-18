from __future__ import annotations

import io
import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from linux_cu import local_agent, mcp_server
from linux_cu.x11_driver import (
    CHAR_KEYSYM_NUM,
    FailSafeTriggered,
    WindowInfo,
    X11Controller,
    detect_x11_env,
)


def _make_stub_controller(width: int = 1280, height: int = 720, ptr=(500, 300), failsafe: bool = True) -> X11Controller:
    """Create an X11Controller instance without connecting to a live X11 server."""
    ctrl = object.__new__(X11Controller)
    ctrl.failsafe = failsafe
    ctrl.display_name = ":99"
    ctrl.xauthority = None
    ctrl.screen = 0
    ctrl.root = 1
    ctrl.dpy = object()
    ctrl.kc_shift = 50
    ctrl.kc_altgr = 108
    ctrl._scratch_keycode = 250
    ctrl._keysym_to_binding = {}
    ctrl.x11 = MagicMock()
    ctrl.xtst = MagicMock()
    ctrl.screen_size = lambda: (width, height)  # type: ignore[method-assign]
    ctrl.pointer_position = lambda: ptr  # type: ignore[method-assign]
    return ctrl


# --- X11Driver pure logic ---

def test_detect_x11_env_prefers_display_env(monkeypatch):
    monkeypatch.setenv("DISPLAY", ":42")
    monkeypatch.delenv("XAUTHORITY", raising=False)
    disp, _ = detect_x11_env()
    assert disp == ":42"


def test_clamp_xy_bounds():
    ctrl = _make_stub_controller(1920, 1080)
    assert ctrl.clamp_xy(-10, -5) == (0, 0)
    assert ctrl.clamp_xy(2500, 1400) == (1919, 1079)
    assert ctrl.clamp_xy(640, 480) == (640, 480)


@pytest.mark.parametrize("pos", [(0, 0), (1, 2), (2, 0), (2, 2)])
def test_failsafe_triggers_in_top_left_corner(pos):
    ctrl = _make_stub_controller(ptr=pos, failsafe=True)
    with pytest.raises(FailSafeTriggered):
        ctrl._check_failsafe()


@pytest.mark.parametrize("pos", [(3, 0), (0, 3), (100, 100)])
def test_failsafe_does_not_trigger_outside_corner(pos):
    ctrl = _make_stub_controller(ptr=pos, failsafe=True)
    ctrl._check_failsafe()


def test_failsafe_disabled_allows_origin():
    ctrl = _make_stub_controller(ptr=(0, 0), failsafe=False)
    ctrl._check_failsafe()


def test_glide_to_avoids_failsafe_corner_and_eases():
    ctrl = _make_stub_controller(1280, 720, ptr=(400, 300), failsafe=True)
    tx, ty = ctrl.glide_to(0, 0, duration_ms=0)
    assert tx == X11Controller.FAILSAFE_CORNER_PX + 1
    assert ty == X11Controller.FAILSAFE_CORNER_PX + 1
    assert ctrl.xtst.XTestFakeMotionEvent.called


def test_glide_to_uses_cubic_ease_steps():
    ctrl = _make_stub_controller(1280, 720, ptr=(100, 100), failsafe=True)
    tx, ty = ctrl.glide_to(600, 400, duration_ms=5)
    assert (tx, ty) == (600, 400)
    calls = ctrl.xtst.XTestFakeMotionEvent.call_args_list
    assert len(calls) >= 14
    xs = [c.args[2] for c in calls]
    assert xs == sorted(xs)
    assert xs[-1] == 600


def test_char_to_keysym_candidates():
    ctrl = _make_stub_controller()
    assert ctrl._char_to_keysym_candidates("\n")[0] == CHAR_KEYSYM_NUM["\n"]
    assert ctrl._char_to_keysym_candidates("€")[0] == 0x20AC
    assert ctrl._char_to_keysym_candidates("ä") == [ord("ä"), 0x01000000 | ord("ä")]
    assert ctrl._char_to_keysym_candidates("A") == [ord("A"), 0x01000000 | ord("A")]
    # Non-Latin-1 Unicode falls back to UCS keysym
    assert ctrl._char_to_keysym_candidates("✓") == [0x01000000 | ord("✓")]


def test_modifiers_for_level():
    ctrl = _make_stub_controller()
    assert ctrl._modifiers_for_level(0) == []
    assert ctrl._modifiers_for_level(1) == [50]
    assert ctrl._modifiers_for_level(2) == [108]
    assert ctrl._modifiers_for_level(3) == [50, 108]


def test_encode_image_jpeg_and_png():
    img = Image.new("RGB", (64, 48), color=(20, 120, 200))
    jbytes, jmime = X11Controller._encode_image(img, fmt="JPEG", quality=80)
    pbytes, pmime = X11Controller._encode_image(img, fmt="PNG")
    assert jmime == "image/jpeg" and jbytes[:2] == b"\xff\xd8"
    assert pmime == "image/png" and pbytes[:4] == b"\x89PNG"
    assert Image.open(io.BytesIO(pbytes)).size == (64, 48)


def test_hotkey_rejects_empty_and_handles_literal_dash():
    ctrl = _make_stub_controller()
    ctrl._resolve_key_token = lambda tok: (42, [])  # type: ignore[method-assign]
    assert ctrl.hotkey("-") == "-"
    assert ctrl.hotkey("ctrl+shift+t") == "ctrl+shift+t"
    with pytest.raises(ValueError):
        ctrl.hotkey("   ")


def test_click_and_scroll_validate_inputs():
    ctrl = _make_stub_controller()
    with pytest.raises(ValueError):
        ctrl.click(button="invalid")
    with pytest.raises(ValueError):
        ctrl.scroll(direction="diagonal")


# --- MCP server helpers ---

@pytest.mark.parametrize("bad_url", ["", "   ", "file:///etc/passwd", "javascript:alert(1)", "JAVASCRIPT:alert(1)", "data:text/html,<h1>x</h1>", "ftp://example.com"])
def test_open_url_rejects_unsafe_or_empty_urls(bad_url):
    with pytest.raises(ValueError):
        mcp_server.open_url(bad_url)


def test_open_url_prepends_https_when_missing():
    with patch.object(mcp_server, "app_launch", return_value="ok") as mock_launch, \
         patch.object(mcp_server.shutil, "which", return_value="/usr/bin/firefox"):
        assert mcp_server.open_url("example.com/test") == "ok"
    called_cmd = mock_launch.call_args.args[0]
    assert "https://example.com/test" in called_cmd


def test_format_windows_summary_empty_and_populated():
    ctrl = MagicMock()
    ctrl.list_windows.return_value = []
    assert "none reported by wmctrl" in mcp_server._format_windows_summary(ctrl)

    ctrl.list_windows.return_value = [
        WindowInfo("0x01", 0, 100, 200, 800, 600, "Term", "Terminal")
    ]
    out = mcp_server._format_windows_summary(ctrl)
    assert "0x01" in out
    assert "center=(500,500)" in out


def test_resolve_linux_command_empty_and_path(monkeypatch):
    with pytest.raises(ValueError):
        mcp_server._resolve_linux_command("   ")
    assert mcp_server._resolve_linux_command("python3 --version")[0] == "python3"


def test_resolve_linux_command_desktop_entry(tmp_path, monkeypatch):
    app_dir = tmp_path / "apps"
    app_dir.mkdir()
    desktop = app_dir / "mycalc.desktop"
    desktop.write_text(
        "[Desktop Entry]\nName=SuperCalc\nName[de]=Rechner\nExec=env FOO=1 python3 %u\nNoDisplay=false\n",
        encoding="utf-8",
    )
    hidden = app_dir / "hidden.desktop"
    hidden.write_text(
        "[Desktop Entry]\nName=Rechner\nExec=python3\nNoDisplay=true\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(mcp_server.shutil, "which", lambda exe: "/usr/bin/python3" if exe == "python3" else None)
    monkeypatch.setattr(mcp_server.os.path, "expanduser", lambda p: str(app_dir) if ".local/share/applications" in p else p)
    monkeypatch.setattr(mcp_server.os.path, "isdir", lambda p: p == str(app_dir))
    assert mcp_server._resolve_linux_command("rechner") == ["env", "FOO=1", "python3"]


# --- Local agent pure helpers ---

def test_mcp_tools_to_openai_converts_schema():
    res = local_agent.mcp_tools_to_openai([
        {"name": "mouse_move", "description": "  Move mouse  ", "inputSchema": {"type": "object", "properties": {"x": {"type": "integer"}}}},
    ])
    assert len(res) == 1
    assert res[0]["type"] == "function"
    assert res[0]["function"]["name"] == "mouse_move"
    assert res[0]["function"]["description"] == "Move mouse"


def test_pick_default_model_prefers_qwen():
    assert local_agent.pick_default_model(["llama3:8b", "qwen3.5:9b", "qwen3.5:4b"], None) == "qwen3.5:4b"
    assert local_agent.pick_default_model(["llama3:8b"], "custom") == "custom"
    with pytest.raises(RuntimeError):
        local_agent.pick_default_model([], None)


def test_parse_inline_tool_calls_handles_valid_and_invalid():
    text = (
        'thinking... <tool_call>{"name": "mouse_click", "arguments": {"x": 10, "y": 20}}</tool_call>\n'
        '<tool_call>{broken json}</tool_call>\n'
        '<tool_call>{"name": "window_list", "arguments": "{}"}</tool_call>'
    )
    calls = local_agent.parse_inline_tool_calls(text)
    assert len(calls) == 2
    assert calls[0] == {"id": "inline_0", "name": "mouse_click", "arguments": {"x": 10, "y": 20}}
    assert calls[1] == {"id": "inline_2", "name": "window_list", "arguments": {}}


def test_prune_old_images_ollama_and_openai():
    ollama_msgs = [
        {"role": "user", "content": "img1", "images": ["a"]},
        {"role": "user", "content": "img2", "images": ["b"]},
    ]
    local_agent.prune_old_images(ollama_msgs, mode="ollama", keep_last=1)
    assert "images" not in ollama_msgs[0]
    assert ollama_msgs[1]["images"] == ["b"]

    openai_msgs = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:a"}}]},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:b"}}]},
    ]
    local_agent.prune_old_images(openai_msgs, mode="openai", keep_last=1)
    assert isinstance(openai_msgs[0]["content"], str)
    assert isinstance(openai_msgs[1]["content"], list)


def test_open_url_allows_host_with_port():
    with patch.object(mcp_server, "app_launch", return_value="ok") as mock_launch, \
         patch.object(mcp_server.shutil, "which", return_value="/usr/bin/firefox"):
        assert mcp_server.open_url("localhost:8080/status") == "ok"
    assert "https://localhost:8080/status" in mock_launch.call_args.args[0]
