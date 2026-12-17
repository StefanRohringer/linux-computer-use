"""
Native Zero-Dependency Linux X11 + XTest Mouse, Keyboard & Dual-View Fovea Driver.

Exported and adapted from Open OS (`arch/x86_64/fb_gui.c` & `arch/x86_64/mouse.c`):
  - Smooth visible cubic ease-in-out cursor glide (`3*t^2 - 2*t^3`) via `libXtst.so.6`
  - Layout-aware XKB keyboard typing (supports German QWERTZ, Shift, AltGr / ISO_Level3_Shift,
    Umlauts äöüßÄÖÜ€, symbols @{}[]\\|~, and multi-modifier hotkeys like ctrl+shift+t)
  - Fast direct `XGetImage` framebuffer capture with Dual-View Overview + 1:1 Pixel Fovea Magnifier
  - Exact X11 window hitbox discovery (`[x, y, w, h]`) and window focusing
  - Top-left `(0, 0)` emergency fail-safe corner abort
"""

from __future__ import annotations

import ctypes
import ctypes.util
import glob
import io
import os
import pwd
import subprocess
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

# X11 constants
ALL_PLANES = 0xFFFFFFFFFFFFFFFF
ZPIXMAP = 2

BUTTON_MAP = {
    "left": 1,
    "middle": 2,
    "right": 3,
    "scroll_up": 4,
    "scroll_down": 5,
    "scroll_left": 6,
    "scroll_right": 7,
}

# Common named X11 KeySyms for hotkeys and special keys
NAMED_KEYSYMS: Dict[str, str] = {
    "enter": "Return",
    "return": "Return",
    "ret": "Return",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "space": "space",
    "backspace": "BackSpace",
    "bs": "BackSpace",
    "delete": "Delete",
    "del": "Delete",
    "insert": "Insert",
    "home": "Home",
    "end": "End",
    "pageup": "Prior",
    "pgup": "Prior",
    "pagedown": "Next",
    "pgdn": "Next",
    "up": "Up",
    "down": "Down",
    "left": "Left",
    "right": "Right",
    "ctrl": "Control_L",
    "control": "Control_L",
    "ctrl_l": "Control_L",
    "ctrl_r": "Control_R",
    "alt": "Alt_L",
    "alt_l": "Alt_L",
    "alt_r": "ISO_Level3_Shift",
    "altgr": "ISO_Level3_Shift",
    "shift": "Shift_L",
    "shift_l": "Shift_L",
    "shift_r": "Shift_R",
    "super": "Super_L",
    "win": "Super_L",
    "meta": "Super_L",
    "super_l": "Super_L",
    "super_r": "Super_R",
    "capslock": "Caps_Lock",
    "print": "Print",
    **{f"f{i}": f"F{i}" for i in range(1, 13)},
}

# Explicit ASCII / Latin-1 / German symbol -> X11 KeySym table
CHAR_KEYSYM_NUM: Dict[str, int] = {
    "\n": 0xFF0D,  # Return
    "\r": 0xFF0D,
    "\t": 0xFF09,  # Tab
    "\b": 0xFF08,  # BackSpace
    "€": 0x20AC,   # EuroSign (also checked via 0x010020AC)
}


class XImage(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("xoffset", ctypes.c_int),
        ("format", ctypes.c_int),
        ("data", ctypes.c_void_p),
        ("byte_order", ctypes.c_int),
        ("bitmap_unit", ctypes.c_int),
        ("bitmap_bit_order", ctypes.c_int),
        ("bitmap_pad", ctypes.c_int),
        ("depth", ctypes.c_int),
        ("bytes_per_line", ctypes.c_int),
        ("bits_per_pixel", ctypes.c_int),
        ("red_mask", ctypes.c_ulong),
        ("green_mask", ctypes.c_ulong),
        ("blue_mask", ctypes.c_ulong),
    ]


@dataclass
class WindowInfo:
    win_id: str
    desktop: int
    x: int
    y: int
    w: int
    h: int
    wm_class: str
    title: str


class FailSafeTriggered(RuntimeError):
    """Raised when the physical cursor is moved into the top-left (0, 0) fail-safe corner."""


def detect_x11_env() -> Tuple[str, Optional[str]]:
    """Auto-discover active X11 DISPLAY and XAUTHORITY for background MCP server processes."""
    disp = os.environ.get("DISPLAY")
    if not disp:
        socks = sorted(glob.glob("/tmp/.X11-unix/X*"))
        if socks:
            num = os.path.basename(socks[0])[1:]
            disp = f":{num}"
        else:
            disp = ":0"

    xauth = os.environ.get("XAUTHORITY")
    if not xauth or not os.path.exists(xauth):
        uid = os.getuid()
        home = pwd.getpwuid(uid).pw_dir
        candidates = [
            os.path.join(home, ".Xauthority"),
            f"/run/user/{uid}/gdm/Xauthority",
            *sorted(glob.glob(f"/run/user/{uid}/.mutter-Xwaylandauth.*")),
            *sorted(glob.glob(f"/run/user/{uid}/xauth_*")),
        ]
        xauth = next((p for p in candidates if os.path.exists(p)), None)

    return disp, xauth


class X11Controller:
    """Direct X11 + XTest controller with smooth Open OS cursor glide and Dual-View Fovea capture."""

    FAILSAFE_CORNER_PX = 2

    def __init__(self, failsafe: bool = True) -> None:
        self.failsafe = failsafe
        self.display_name, self.xauthority = detect_x11_env()
        if self.xauthority:
            os.environ["XAUTHORITY"] = self.xauthority
        os.environ["DISPLAY"] = self.display_name

        self.x11 = ctypes.CDLL("libX11.so.6")
        self.xtst = ctypes.CDLL("libXtst.so.6")
        self._configure_signatures()

        self.dpy = self.x11.XOpenDisplay(self.display_name.encode("utf-8"))
        if not self.dpy:
            raise RuntimeError(
                f"Cannot open X11 display '{self.display_name}' (XAUTHORITY={self.xauthority})."
            )
        self.screen = self.x11.XDefaultScreen(self.dpy)
        self.root = self.x11.XRootWindow(self.dpy, self.screen)
        self._scratch_keycode: Optional[int] = None
        self._rebuild_keymap_cache()

    def _configure_signatures(self) -> None:
        self.x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        self.x11.XOpenDisplay.restype = ctypes.c_void_p
        self.x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        self.x11.XCloseDisplay.restype = ctypes.c_int
        self.x11.XDefaultScreen.argtypes = [ctypes.c_void_p]
        self.x11.XDefaultScreen.restype = ctypes.c_int
        self.x11.XRootWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.x11.XRootWindow.restype = ctypes.c_ulong
        self.x11.XDisplayWidth.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.x11.XDisplayWidth.restype = ctypes.c_int
        self.x11.XDisplayHeight.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.x11.XDisplayHeight.restype = ctypes.c_int
        self.x11.XFlush.argtypes = [ctypes.c_void_p]
        self.x11.XFlush.restype = ctypes.c_int
        self.x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.x11.XSync.restype = ctypes.c_int

        self.x11.XQueryPointer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint),
        ]
        self.x11.XQueryPointer.restype = ctypes.c_int

        self.x11.XGetImage.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_ulong,
            ctypes.c_int,
        ]
        self.x11.XGetImage.restype = ctypes.POINTER(XImage)
        self.x11.XDestroyImage.argtypes = [ctypes.POINTER(XImage)]
        self.x11.XDestroyImage.restype = ctypes.c_int

        self.x11.XStringToKeysym.argtypes = [ctypes.c_char_p]
        self.x11.XStringToKeysym.restype = ctypes.c_ulong
        self.x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        self.x11.XKeysymToKeycode.restype = ctypes.c_uint
        self.x11.XkbKeycodeToKeysym.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.x11.XkbKeycodeToKeysym.restype = ctypes.c_ulong
        self.x11.XDisplayKeycodes.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        self.x11.XDisplayKeycodes.restype = ctypes.c_int
        self.x11.XChangeKeyboardMapping.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.c_int,
        ]
        self.x11.XChangeKeyboardMapping.restype = ctypes.c_int

        self.xtst.XTestFakeMotionEvent.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_ulong,
        ]
        self.xtst.XTestFakeMotionEvent.restype = ctypes.c_int
        self.xtst.XTestFakeButtonEvent.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_ulong,
        ]
        self.xtst.XTestFakeButtonEvent.restype = ctypes.c_int
        self.xtst.XTestFakeKeyEvent.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_ulong,
        ]
        self.xtst.XTestFakeKeyEvent.restype = ctypes.c_int

    def close(self) -> None:
        if getattr(self, "dpy", None):
            self.x11.XCloseDisplay(self.dpy)
            self.dpy = None

    def screen_size(self) -> Tuple[int, int]:
        w = int(self.x11.XDisplayWidth(self.dpy, self.screen))
        h = int(self.x11.XDisplayHeight(self.dpy, self.screen))
        return w, h

    def pointer_position(self) -> Tuple[int, int]:
        root_ret = ctypes.c_ulong()
        child_ret = ctypes.c_ulong()
        rx = ctypes.c_int()
        ry = ctypes.c_int()
        wx = ctypes.c_int()
        wy = ctypes.c_int()
        mask = ctypes.c_uint()
        self.x11.XQueryPointer(
            self.dpy,
            self.root,
            ctypes.byref(root_ret),
            ctypes.byref(child_ret),
            ctypes.byref(rx),
            ctypes.byref(ry),
            ctypes.byref(wx),
            ctypes.byref(wy),
            ctypes.byref(mask),
        )
        return int(rx.value), int(ry.value)

    def _check_failsafe(self) -> None:
        if not self.failsafe:
            return
        mx, my = self.pointer_position()
        if mx <= self.FAILSAFE_CORNER_PX and my <= self.FAILSAFE_CORNER_PX:
            raise FailSafeTriggered(
                f"Emergency Fail-Safe triggered: cursor is in top-left corner ({mx}, {my})."
            )

    def clamp_xy(self, x: int, y: int) -> Tuple[int, int]:
        w, h = self.screen_size()
        cx = max(0, min(w - 1, int(x)))
        cy = max(0, min(h - 1, int(y)))
        return cx, cy

    def glide_to(self, target_x: int, target_y: int, duration_ms: int = 110) -> Tuple[int, int]:
        """
        Smooth cubic ease-in-out cursor glide (`3*t^2 - 2*t^3`) exported from Open OS `fb_gui.c`.
        Visibly moves the real Linux desktop cursor step-by-step to `(target_x, target_y)`.
        """
        self._check_failsafe()
        tx, ty = self.clamp_xy(target_x, target_y)
        if self.failsafe and tx <= self.FAILSAFE_CORNER_PX and ty <= self.FAILSAFE_CORNER_PX:
            tx = max(tx, self.FAILSAFE_CORNER_PX + 1)
            ty = max(ty, self.FAILSAFE_CORNER_PX + 1)

        x0, y0 = self.pointer_position()
        dx = tx - x0
        dy = ty - y0
        dist = abs(dx) + abs(dy)

        if duration_ms <= 0 or dist <= 2:
            self.xtst.XTestFakeMotionEvent(self.dpy, self.screen, tx, ty, 0)
            self.x11.XFlush(self.dpy)
            return tx, ty

        steps = 14 if dist > 120 else (10 if dist > 30 else 6)
        step_sleep = max(0.004, (duration_ms / 1000.0) / steps)

        for s in range(1, steps + 1):
            if s > 1:
                self._check_failsafe()
            t = s / float(steps)
            ease = t * t * (3.0 - 2.0 * t)
            cx = int(round(x0 + dx * ease))
            cy = int(round(y0 + dy * ease))
            self.xtst.XTestFakeMotionEvent(self.dpy, self.screen, cx, cy, 0)
            self.x11.XFlush(self.dpy)
            time.sleep(step_sleep)

        self.xtst.XTestFakeMotionEvent(self.dpy, self.screen, tx, ty, 0)
        self.x11.XFlush(self.dpy)
        return tx, ty

    def click(
        self,
        x: Optional[int] = None,
        y: Optional[int] = None,
        button: str = "left",
        clicks: int = 1,
        glide: bool = True,
        duration_ms: int = 110,
    ) -> Tuple[int, int]:
        btn = BUTTON_MAP.get(button.lower())
        if btn is None:
            raise ValueError(f"Unsupported mouse button '{button}'. Choose left, middle, or right.")

        if x is not None and y is not None:
            tx, ty = self.glide_to(x, y, duration_ms=duration_ms if glide else 0)
        else:
            self._check_failsafe()
            tx, ty = self.pointer_position()

        count = max(1, min(3, int(clicks)))
        for i in range(count):
            self.xtst.XTestFakeButtonEvent(self.dpy, btn, 1, 0)
            self.x11.XFlush(self.dpy)
            time.sleep(0.015)
            self.xtst.XTestFakeButtonEvent(self.dpy, btn, 0, 0)
            self.x11.XFlush(self.dpy)
            if i + 1 < count:
                time.sleep(0.045)
        return tx, ty

    def drag(
        self,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        button: str = "left",
        duration_ms: int = 180,
    ) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        btn = BUTTON_MAP.get(button.lower(), 1)
        sx, sy = self.glide_to(start_x, start_y, duration_ms=100)
        time.sleep(0.02)
        self.xtst.XTestFakeButtonEvent(self.dpy, btn, 1, 0)
        self.x11.XFlush(self.dpy)
        time.sleep(0.025)
        try:
            ex, ey = self.glide_to(end_x, end_y, duration_ms=max(80, duration_ms))
            time.sleep(0.02)
        finally:
            self.xtst.XTestFakeButtonEvent(self.dpy, btn, 0, 0)
            self.x11.XFlush(self.dpy)
        return (sx, sy), (ex, ey)

    def scroll(
        self,
        ticks: int = 3,
        direction: str = "down",
        x: Optional[int] = None,
        y: Optional[int] = None,
    ) -> Tuple[int, int]:
        dir_map = {"up": 4, "down": 5, "left": 6, "right": 7}
        btn = dir_map.get(direction.lower())
        if btn is None:
            raise ValueError(f"Invalid scroll direction '{direction}' (use up/down/left/right).")
        if x is not None and y is not None:
            tx, ty = self.glide_to(x, y, duration_ms=100)
        else:
            self._check_failsafe()
            tx, ty = self.pointer_position()

        for _ in range(max(1, min(50, abs(int(ticks))))):
            self.xtst.XTestFakeButtonEvent(self.dpy, btn, 1, 0)
            self.xtst.XTestFakeButtonEvent(self.dpy, btn, 0, 0)
            self.x11.XFlush(self.dpy)
            time.sleep(0.010)
        return tx, ty

    # --- Layout-aware XKB Keyboard Engine (QWERTZ + Shift + AltGr + Scratch Remap) ---

    def _rebuild_keymap_cache(self) -> None:
        min_kc = ctypes.c_int()
        max_kc = ctypes.c_int()
        self.x11.XDisplayKeycodes(self.dpy, ctypes.byref(min_kc), ctypes.byref(max_kc))
        lo = max(8, int(min_kc.value))
        hi = min(255, int(max_kc.value))

        self.kc_shift = int(self.x11.XKeysymToKeycode(self.dpy, self.x11.XStringToKeysym(b"Shift_L")))
        self.kc_altgr = int(
            self.x11.XKeysymToKeycode(self.dpy, self.x11.XStringToKeysym(b"ISO_Level3_Shift"))
        )
        if self.kc_altgr == 0:
            self.kc_altgr = int(
                self.x11.XKeysymToKeycode(self.dpy, self.x11.XStringToKeysym(b"Mode_switch"))
            )

        # Map keysym -> (keycode, level) preferring lowest modifier level (0: none, 1: Shift, 2: AltGr, 3: Shift+AltGr)
        self._keysym_to_binding: Dict[int, Tuple[int, int]] = {}
        empty_kcs: List[int] = []
        for kc in range(lo, hi + 1):
            any_sym = False
            for lvl in range(4):
                sym = int(self.x11.XkbKeycodeToKeysym(self.dpy, kc, 0, lvl))
                if sym != 0:
                    any_sym = True
                    prev = self._keysym_to_binding.get(sym)
                    if prev is None or lvl < prev[1]:
                        self._keysym_to_binding[sym] = (kc, lvl)
            if not any_sym:
                empty_kcs.append(kc)

        if empty_kcs:
            self._scratch_keycode = empty_kcs[-1]

    def _modifiers_for_level(self, level: int) -> List[int]:
        mods: List[int] = []
        if level in (1, 3) and self.kc_shift:
            mods.append(self.kc_shift)
        if level in (2, 3) and self.kc_altgr:
            mods.append(self.kc_altgr)
        return mods

    def _char_to_keysym_candidates(self, ch: str) -> List[int]:
        if ch in CHAR_KEYSYM_NUM:
            sym = CHAR_KEYSYM_NUM[ch]
            return [sym, 0x01000000 | ord(ch)]
        cp = ord(ch)
        if 0x20 <= cp <= 0x7E or 0xA0 <= cp <= 0xFF:
            return [cp, 0x01000000 | cp]
        return [0x01000000 | cp]

    def _tap_keycode_with_mods(self, keycode: int, mod_keycodes: List[int], hold_s: float = 0.004) -> None:
        for mk in mod_keycodes:
            self.xtst.XTestFakeKeyEvent(self.dpy, mk, 1, 0)
        if mod_keycodes:
            self.x11.XFlush(self.dpy)
            time.sleep(0.002)

        self.xtst.XTestFakeKeyEvent(self.dpy, keycode, 1, 0)
        self.x11.XFlush(self.dpy)
        time.sleep(hold_s)
        self.xtst.XTestFakeKeyEvent(self.dpy, keycode, 0, 0)

        for mk in reversed(mod_keycodes):
            self.xtst.XTestFakeKeyEvent(self.dpy, mk, 0, 0)
        self.x11.XFlush(self.dpy)

    def type_text(self, text: str, delay_ms: int = 4, press_enter: bool = False) -> int:
        """Type arbitrary UTF-8 / German QWERTZ text cleanly via live XKB level lookup + scratch remap."""
        self._check_failsafe()
        typed = 0
        gap = max(0.002, delay_ms / 1000.0)

        for ch in text:
            self._check_failsafe()
            candidates = self._char_to_keysym_candidates(ch)
            binding = next(
                (self._keysym_to_binding[s] for s in candidates if s in self._keysym_to_binding),
                None,
            )
            if binding is not None:
                kc, lvl = binding
                self._tap_keycode_with_mods(kc, self._modifiers_for_level(lvl))
                typed += 1
            elif self._scratch_keycode is not None:
                sym_val = ctypes.c_ulong(candidates[-1])
                self.x11.XChangeKeyboardMapping(
                    self.dpy, self._scratch_keycode, 1, ctypes.byref(sym_val), 1
                )
                self.x11.XSync(self.dpy, 0)
                time.sleep(0.008)
                self._tap_keycode_with_mods(self._scratch_keycode, [])
                typed += 1
            time.sleep(gap)

        if press_enter:
            self.hotkey("Return")
        return typed

    def _resolve_key_token(self, token: str) -> Tuple[int, List[int]]:
        tok = token.strip()
        low = tok.lower()
        sym_name = NAMED_KEYSYMS.get(low, tok)
        sym = int(self.x11.XStringToKeysym(sym_name.encode("utf-8")))
        if sym == 0 and len(tok) == 1:
            for cand in self._char_to_keysym_candidates(tok):
                if cand in self._keysym_to_binding:
                    kc, lvl = self._keysym_to_binding[cand]
                    return kc, self._modifiers_for_level(lvl)
            sym = ord(tok.lower())

        if sym in self._keysym_to_binding:
            kc, lvl = self._keysym_to_binding[sym]
            # For explicit hotkey combos like "ctrl+c", keep plain base key unless Shift/AltGr needed
            return kc, self._modifiers_for_level(lvl)

        kc = int(self.x11.XKeysymToKeycode(self.dpy, sym))
        if kc == 0:
            raise ValueError(f"Unknown X11 key '{token}'.")
        return kc, []

    def hotkey(self, combo: str) -> str:
        """Execute a key or shortcut combination such as 'ctrl+c', 'ctrl+shift+t', 'alt+Tab', 'Return'."""
        self._check_failsafe()
        parts = [p.strip() for p in combo.replace("-", "+").split("+") if p.strip()]
        if "+" not in combo and "-" in combo and combo.strip() == "-":
            parts = ["-"]
        elif "+" in combo:
            parts = [p.strip() for p in combo.split("+") if p.strip()]
        if not parts:
            raise ValueError("Empty key combination.")

        mod_kcs: List[int] = []
        for mod_tok in parts[:-1]:
            kc, _ = self._resolve_key_token(mod_tok)
            mod_kcs.append(kc)

        main_kc, extra_mods = self._resolve_key_token(parts[-1])
        for em in extra_mods:
            if em not in mod_kcs:
                mod_kcs.append(em)

        self._tap_keycode_with_mods(main_kc, mod_kcs, hold_s=0.018)
        return "+".join(parts)

    # --- Direct X11 Screen Capture + Fast Sub-Region Fovea Magnifier (JPEG/PNG) ---

    def grab_region(self, x: int, y: int, w: int, h: int) -> Image.Image:
        """Grab an arbitrary rectangle directly via XGetImage (sub-millisecond for 320x320 Fovea!)."""
        sw, sh = self.screen_size()
        rx = max(0, min(sw - 1, int(x)))
        ry = max(0, min(sh - 1, int(y)))
        rw = max(1, min(sw - rx, int(w)))
        rh = max(1, min(sh - ry, int(h)))
        ximg_p = self.x11.XGetImage(self.dpy, self.root, rx, ry, rw, rh, ALL_PLANES, ZPIXMAP)
        if not ximg_p:
            raise RuntimeError(f"XGetImage failed on region ({rx},{ry} {rw}x{rh}).")
        try:
            ximg = ximg_p.contents
            bpl = int(ximg.bytes_per_line)
            buf = ctypes.string_at(ximg.data, bpl * rh)
            return Image.frombuffer("RGB", (rw, rh), buf, "raw", "BGRX", bpl, 1).copy()
        finally:
            self.x11.XDestroyImage(ximg_p)

    def grab_raw_screen(self) -> Image.Image:
        sw, sh = self.screen_size()
        return self.grab_region(0, 0, sw, sh)

    @staticmethod
    def _encode_image(img: Image.Image, fmt: str = "JPEG", quality: int = 80) -> Tuple[bytes, str]:
        buf = io.BytesIO()
        if fmt.upper() == "JPEG":
            img.save(buf, format="JPEG", quality=quality)
            return buf.getvalue(), "image/jpeg"
        img.save(buf, format="PNG", compress_level=1)
        return buf.getvalue(), "image/png"

    def capture_fovea_fast(
        self,
        fovea_x: Optional[int] = None,
        fovea_y: Optional[int] = None,
        fovea_size: int = 320,
        draw_overlay: bool = True,
        img_format: str = "JPEG",
    ) -> Dict[str, object]:
        """Ultra-fast (~3 ms) 1:1 native-pixel Fovea capture without grabbing the full screen."""
        sw, sh = self.screen_size()
        mx, my = self.pointer_position()
        fx = mx if fovea_x is None else max(0, min(sw - 1, int(fovea_x)))
        fy = my if fovea_y is None else max(0, min(sh - 1, int(fovea_y)))
        fsize = max(128, min(640, int(fovea_size)))
        half = fsize // 2
        x0 = max(0, min(sw - fsize, fx - half))
        y0 = max(0, min(sh - fsize, fy - half))
        fovea = self.grab_region(x0, y0, fsize, fsize)

        if draw_overlay:
            fd = ImageDraw.Draw(fovea)
            rx = fx - x0
            ry = fy - y0
            fd.ellipse((rx - 9, ry - 9, rx + 9, ry + 9), outline=(0, 255, 180), width=2)
            fd.line((rx - 15, ry, rx - 4, ry), fill=(0, 255, 180), width=2)
            fd.line((rx + 4, ry, rx + 15, ry), fill=(0, 255, 180), width=2)
            fd.line((rx, ry - 15, rx, ry - 4), fill=(0, 255, 180), width=2)
            fd.line((rx, ry + 4, rx, ry + 15), fill=(0, 255, 180), width=2)

        fbytes, fmime = self._encode_image(fovea, fmt=img_format, quality=84)
        return {
            "screen_w": sw,
            "screen_h": sh,
            "mouse_x": mx,
            "mouse_y": my,
            "fovea_center": (fx, fy),
            "fovea_origin": (x0, y0),
            "fovea_size": fsize,
            "fovea_image": fovea,
            "fovea_bytes": fbytes,
            "fovea_mime": fmime,
        }

    def capture_dual_view(
        self,
        fovea_x: Optional[int] = None,
        fovea_y: Optional[int] = None,
        fovea_size: int = 320,
        max_overview_width: int = 1280,
        draw_overlay: bool = True,
        out_dir: str = "/tmp/linux_cu",
        include_fovea: bool = True,
        img_format: str = "JPEG",
        save_to_disk: bool = True,
        region_rect: Optional[Tuple[int, int, int, int]] = None,
    ) -> Dict[str, object]:
        """
        Capture Open OS Dual-View using fast single-pass JPEG encoding:
          1. Overview image (full desktop OR focused window `region_rect=(rx,ry,rw,rh)` at crisp HD
             resolution with REAL screen-space coordinate ticks!)
          2. Optional 1:1 Fovea Magnifier (`fovea_size x fovea_size` native unscaled pixels)
        """
        full_w, full_h = self.screen_size()
        if region_rect is not None:
            rx0 = max(0, min(full_w - 64, int(region_rect[0])))
            ry0 = max(0, min(full_h - 64, int(region_rect[1])))
            rw = max(64, min(full_w - rx0, int(region_rect[2])))
            rh = max(64, min(full_h - ry0, int(region_rect[3])))
            raw = self.grab_region(rx0, ry0, rw, rh)
        else:
            rx0, ry0, rw, rh = 0, 0, full_w, full_h
            raw = self.grab_raw_screen()

        sw, sh = raw.size
        mx, my = self.pointer_position()
        fx = mx if fovea_x is None else max(0, min(full_w - 1, int(fovea_x)))
        fy = my if fovea_y is None else max(0, min(full_h - 1, int(fovea_y)))

        fsize = max(128, min(640, int(fovea_size)))
        half = fsize // 2
        x0 = max(0, min(full_w - fsize, fx - half))
        y0 = max(0, min(full_h - fsize, fy - half))

        fovea = None
        fv_bytes = b""
        fv_mime = "image/jpeg"
        if include_fovea:
            if rx0 <= x0 and ry0 <= y0 and (x0 + fsize) <= (rx0 + rw) and (y0 + fsize) <= (ry0 + rh):
                fovea = raw.crop((x0 - rx0, y0 - ry0, x0 - rx0 + fsize, y0 - ry0 + fsize)).copy()
            else:
                fovea = self.grab_region(x0, y0, fsize, fsize)
            if draw_overlay:
                fd = ImageDraw.Draw(fovea)
                lx = fx - x0
                ly = fy - y0
                fd.ellipse((lx - 9, ly - 9, lx + 9, ly + 9), outline=(0, 255, 180), width=2)
                fd.line((lx - 15, ly, lx - 4, ly), fill=(0, 255, 180), width=2)
                fd.line((lx + 4, ly, lx + 15, ly), fill=(0, 255, 180), width=2)
                fd.line((lx, ly - 15, lx, ly - 4), fill=(0, 255, 180), width=2)
                fd.line((lx, ly + 4, lx, ly + 15), fill=(0, 255, 180), width=2)
            fv_bytes, fv_mime = self._encode_image(fovea, fmt=img_format, quality=84)

        if max_overview_width > 0 and sw > max_overview_width:
            scale = max_overview_width / float(sw)
            new_h = int(round(sh * scale))
            bilinear = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
            overview_scaled = raw.resize((max_overview_width, new_h), bilinear)
        else:
            scale = 1.0
            overview_scaled = raw.copy()

        if draw_overlay:
            od = ImageDraw.Draw(overview_scaled)
            step = 100 if sw <= 2100 else 200
            first_x = ((rx0 + step - 1) // step) * step
            for gx in range(first_x, rx0 + sw, step):
                sx = int(round((gx - rx0) * scale))
                od.line((sx, 0, sx, 10), fill=(0, 220, 255), width=1)
                od.text((sx + 2, 1), str(gx), fill=(0, 240, 255))
            first_y = ((ry0 + step - 1) // step) * step
            for gy in range(first_y, ry0 + sh, step):
                sy = int(round((gy - ry0) * scale))
                od.line((0, sy, 10, sy), fill=(0, 220, 255), width=1)
                od.text((12, sy - 5), str(gy), fill=(0, 240, 255))
            if include_fovea:
                od.rectangle(
                    (
                        int(round((x0 - rx0) * scale)),
                        int(round((y0 - ry0) * scale)),
                        int(round((x0 - rx0 + fsize) * scale)),
                        int(round((y0 - ry0 + fsize) * scale)),
                    ),
                    outline=(0, 255, 180),
                    width=2,
                )
            if rx0 <= mx < rx0 + sw and ry0 <= my < ry0 + sh:
                smx, smy = int(round((mx - rx0) * scale)), int(round((my - ry0) * scale))
                od.ellipse((smx - 7, smy - 7, smx + 7, smy + 7), outline=(255, 70, 90), width=2)
                od.line((smx - 11, smy, smx + 11, smy), fill=(255, 70, 90), width=2)
                od.line((smx, smy - 11, smx, smy + 11), fill=(255, 70, 90), width=2)

        ov_bytes, ov_mime = self._encode_image(overview_scaled, fmt=img_format, quality=82)
        ext = "jpg" if ov_mime == "image/jpeg" else "png"
        overview_path = os.path.join(out_dir, f"screen_overview.{ext}")
        fovea_path = os.path.join(out_dir, f"screen_fovea_1to1.{ext}")
        if save_to_disk:
            os.makedirs(out_dir, exist_ok=True)
            with open(overview_path, "wb") as f:
                f.write(ov_bytes)
            if include_fovea:
                with open(fovea_path, "wb") as f:
                    f.write(fv_bytes)

        return {
            "screen_w": full_w,
            "screen_h": full_h,
            "region_rect": (rx0, ry0, sw, sh),
            "mouse_x": mx,
            "mouse_y": my,
            "fovea_center": (fx, fy),
            "fovea_origin": (x0, y0),
            "fovea_size": fsize,
            "raw_image": raw,
            "fovea_image": fovea,
            "overview_path": overview_path,
            "fovea_path": fovea_path if include_fovea else "",
            "overview_png_bytes": ov_bytes,
            "fovea_png_bytes": fv_bytes,
            "overview_mime": ov_mime,
            "fovea_mime": fv_mime,
        }

    # --- X11 Window Hitbox Discovery & Focusing ---

    def list_windows(self) -> List[WindowInfo]:
        """Return visible desktop windows with exact `[x, y, w, h]` screen coordinates."""
        env = dict(os.environ, DISPLAY=self.display_name)
        if self.xauthority:
            env["XAUTHORITY"] = self.xauthority
        try:
            proc = subprocess.run(
                ["wmctrl", "-lGx"],
                capture_output=True,
                text=True,
                timeout=3.0,
                env=env,
                check=False,
            )
        except FileNotFoundError:
            return []

        windows: List[WindowInfo] = []
        for line in proc.stdout.splitlines():
            parts = line.split(None, 8)
            if len(parts) < 8:
                continue
            wid = parts[0]
            try:
                desk = int(parts[1])
                x, y, w, h = int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
            except ValueError:
                continue
            wm_cls = parts[6]
            title = parts[8] if len(parts) >= 9 else ""
            if w <= 1 or h <= 1:
                continue
            windows.append(
                WindowInfo(
                    win_id=wid,
                    desktop=desk,
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    wm_class=wm_cls,
                    title=title,
                )
            )
        return windows

    def focus_window(self, query: str) -> str:
        """Raise and focus an X11 window by partial title, class, or hex window ID."""
        env = dict(os.environ, DISPLAY=self.display_name)
        if self.xauthority:
            env["XAUTHORITY"] = self.xauthority
        q = query.strip()
        if not q:
            raise ValueError("Empty window query.")

        flag = "-ia" if q.lower().startswith("0x") else "-a"
        subprocess.run(["wmctrl", flag, q], env=env, timeout=3.0, check=False)
        time.sleep(0.08)
        for win in self.list_windows():
            if q.lower() in win.win_id.lower() or q.lower() in win.title.lower() or q.lower() in win.wm_class.lower():
                return f"Focused {win.win_id} '{win.title}' [{win.x},{win.y} {win.w}x{win.h}]"
        return f"Requested focus for '{q}'"
