---
name: linux-computer-use
description: Steuert den lokalen Linux-X11-Desktop mit sichtbarer Mausfahrt, Klicks, Drag-and-Drop, Scrollrad, deutscher QWERTZ-Tastatur, Fenster-Hitboxen und optionaler CUDA-JEPA Vision (DINOv2-S/14 16x16 Patch-Lokalisation + Dual-View-Fovea). Aktivieren, wenn der Nutzer möchte, dass der Agent den Linux-Rechner, Programme, Fenster, Maus oder Tastatur direkt bedient oder den Desktop anschaut.
---

# Linux Computer-Use Workflow (Dual-View Fovea + Sichtbare Mausfahrt)

Nutze die MCP-Tools des Servers `linux-computer-use`, um den echten Linux-Desktop schnell, sichtbar und mit minimalen KI-Runden zu bedienen:

## 1. Programme & Webseiten direkt öffnen + Bildschirm schauen
1. Zum Öffnen von Programmen oder Webseiten nutze direkt **`app_launch(command="firefox")`** oder **`open_url(url="https://www.google.com/search?q=...")`** (sofort, ohne Hotkeys zu raten und ohne ins Terminal zu tippen!).
2. Rufe vor dem ersten Klick **`desktop_inspect()`** auf (schnelles Übersicht-JPEG + echte Auflösung + Fenster-Hitboxen `[x, y, w, h]`).
3. Für winzige Buttons optional `desktop_inspect(fovea_x=..., fovea_y=..., include_fovea=True)` (`1:1`-Lupe).
4. Übergib an alle Maus-Tools **immer echte Bildschirmkoordinaten** (`0..screen_w-1`, `0..screen_h-1`).

## 2. Optional: CUDA-JEPA Reflexe (~5–15 ms auf einer CUDA-GPU, 0 extra KI-Runden)
Falls `PLATONIC.BIN` + PyTorch installiert sind:
- **`jepa_remember_target(name, x, y)`**: Merkt sich einen wiederkehrenden Button/Icon/Eingabefeld als 384-D DINOv2-JEPA-Signatur.
- **`jepa_find_and_click(target)`**: Findet das gemerkte UI-Element per `16×16` Grob-zu-Fein-Patch-Suche in ~10–18 ms wieder (selbst nach Fenster-Verschiebung!), fährt sichtbar die Maus dorthin und klickt **ohne Screenshot-Upload**.
- **JEPA-Reflexe direkt in `desktop_run_steps`**:
  - `{"op": "wait_change", "timeout_ms": 2500}` – wartet lokal per 384-D JEPA-Kosinusdistanz, bis sich nach einem Klick/App-Start der Bildschirm ändert, und macht sofort weiter!
  - `{"op": "wait_stable", "timeout_ms": 2500}` – wartet lokal, bis Animationen/Laden fertig sind.
  - `{"op": "jepa_click", "target": "..."}` – findet & klickt gemerkte Buttons mitten in einer Kette!

## 3. Tempo-Regel: Mehrere Schritte IMMER in `desktop_run_steps` bündeln!
- Bündle zusammengehörige Aktionen (`focus`, `click`, `wait_change`, `type`, `hotkey`, `jepa_click`) in **EINEN** Aufruf von `desktop_run_steps`.
- Die Maus fährt bei jedem Schritt sichtbar und weich (`3t² − 2t³`, `110 ms`) über den Monitor.

## 4. Sicherheit & Not-Stopp
- Maus in die linke obere Ecke **`(0, 0)`** ziehen löst sofort den Fail-Safe aus.
- Niemals ungefragt Passwörter tippen oder destruktive Lösch-/Kaufaktionen ohne ausdrückliche Freigabe ausführen.
