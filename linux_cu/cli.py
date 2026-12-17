#!/usr/bin/env python3
"""Command-line interface for Linux Computer-Use (X11/XTest + Dual-View Fovea + Platonic Vision)."""

from __future__ import annotations

import argparse
import json
import sys

from .platonic_vision import PlatonicVisionEngine
from .x11_driver import X11Controller


def main() -> int:
    parser = argparse.ArgumentParser(description="Linux Computer-Use CLI (exported from Open OS)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show X11 display, resolution, cursor position, and PRH1 status")

    p_ins = sub.add_parser("inspect", help="Capture Dual-View overview + 1:1 Fovea PNGs")
    p_ins.add_argument("--x", type=int, default=None)
    p_ins.add_argument("--y", type=int, default=None)
    p_ins.add_argument("--fovea-size", type=int, default=320)
    p_ins.add_argument("--out-dir", default="/tmp/linux_cu")
    p_ins.add_argument("--platonic", action="store_true")

    p_mv = sub.add_parser("move", help="Smoothly glide mouse cursor to (x, y)")
    p_mv.add_argument("x", type=int)
    p_mv.add_argument("y", type=int)
    p_mv.add_argument("--ms", type=int, default=220)

    p_ck = sub.add_parser("click", help="Smoothly glide to (x, y) and click")
    p_ck.add_argument("x", type=int, nargs="?", default=None)
    p_ck.add_argument("y", type=int, nargs="?", default=None)
    p_ck.add_argument("--button", default="left", choices=["left", "middle", "right"])
    p_ck.add_argument("--clicks", type=int, default=1)
    p_ck.add_argument("--ms", type=int, default=220)

    p_dr = sub.add_parser("drag", help="Smoothly drag from (x1, y1) to (x2, y2)")
    p_dr.add_argument("x1", type=int)
    p_dr.add_argument("y1", type=int)
    p_dr.add_argument("x2", type=int)
    p_dr.add_argument("y2", type=int)
    p_dr.add_argument("--button", default="left")
    p_dr.add_argument("--ms", type=int, default=340)

    p_sc = sub.add_parser("scroll", help="Scroll mouse wheel")
    p_sc.add_argument("direction", choices=["up", "down", "left", "right"])
    p_sc.add_argument("ticks", type=int, nargs="?", default=4)
    p_sc.add_argument("--x", type=int, default=None)
    p_sc.add_argument("--y", type=int, default=None)

    p_ty = sub.add_parser("type", help="Type UTF-8 / German QWERTZ text")
    p_ty.add_argument("text")
    p_ty.add_argument("--enter", action="store_true")
    p_ty.add_argument("--delay-ms", type=int, default=12)

    p_hk = sub.add_parser("hotkey", help="Press key or hotkey combo (e.g. ctrl+c, Return)")
    p_hk.add_argument("combo")

    sub.add_parser("windows", help="List open X11 windows and [x, y, w, h] hitboxes")

    p_fo = sub.add_parser("focus", help="Focus X11 window by title, class, or hex ID")
    p_fo.add_argument("query")

    args = parser.parse_args()
    ctrl = X11Controller(failsafe=True)
    try:
        if args.cmd == "status":
            sw, sh = ctrl.screen_size()
            mx, my = ctrl.pointer_position()
            prh = PlatonicVisionEngine()
            info = {
                "display": ctrl.display_name,
                "screen": [sw, sh],
                "cursor": [mx, my],
                "windows": len(ctrl.list_windows()),
                "platonic_prh1_ready": prh.ready,
                "platonic_bundle": prh.bundle_path,
            }
            print(json.dumps(info, indent=2, ensure_ascii=False))
        elif args.cmd == "inspect":
            cap = ctrl.capture_dual_view(
                fovea_x=args.x,
                fovea_y=args.y,
                fovea_size=args.fovea_size,
                out_dir=args.out_dir,
            )
            res = {
                "screen": [cap["screen_w"], cap["screen_h"]],
                "cursor": [cap["mouse_x"], cap["mouse_y"]],
                "fovea_center": list(cap["fovea_center"]),
                "overview_path": cap["overview_path"],
                "fovea_path": cap["fovea_path"],
            }
            if args.platonic:
                prh = PlatonicVisionEngine()
                if prh.ready:
                    top, ms = prh.classify_topk(cap["fovea_image"], top_k=3)
                    res["platonic_ms"] = round(ms, 1)
                    res["platonic_top"] = [{"cosine": round(c, 4), "label": l} for c, l in top]
            print(json.dumps(res, indent=2, ensure_ascii=False))
        elif args.cmd == "move":
            tx, ty = ctrl.glide_to(args.x, args.y, duration_ms=args.ms)
            print(f"Moved cursor to ({tx}, {ty})")
        elif args.cmd == "click":
            tx, ty = ctrl.click(args.x, args.y, button=args.button, clicks=args.clicks, duration_ms=args.ms)
            print(f"Clicked {args.button} x{args.clicks} at ({tx}, {ty})")
        elif args.cmd == "drag":
            s_pt, e_pt = ctrl.drag(args.x1, args.y1, args.x2, args.y2, button=args.button, duration_ms=args.ms)
            print(f"Dragged {args.button} from {s_pt} to {e_pt}")
        elif args.cmd == "scroll":
            tx, ty = ctrl.scroll(ticks=args.ticks, direction=args.direction, x=args.x, y=args.y)
            print(f"Scrolled {args.direction} x{args.ticks} at ({tx}, {ty})")
        elif args.cmd == "type":
            n = ctrl.type_text(args.text, delay_ms=args.delay_ms, press_enter=args.enter)
            print(f"Typed {n} character(s)")
        elif args.cmd == "hotkey":
            fired = ctrl.hotkey(args.combo)
            print(f"Hotkey {fired}")
        elif args.cmd == "windows":
            for w in ctrl.list_windows():
                print(f"{w.win_id}  [{w.x},{w.y} {w.w}x{w.h}]  ({w.wm_class})  {w.title}")
        elif args.cmd == "focus":
            print(ctrl.focus_window(args.query))
        return 0
    finally:
        ctrl.close()


if __name__ == "__main__":
    sys.exit(main())
