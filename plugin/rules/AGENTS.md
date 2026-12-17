# Linux Computer-Use Sicherheitsregeln

- Wenn du den lokalen Linux-Desktop über `linux-computer-use` steuerst, rufe vor Klicks `desktop_inspect` oder `window_list` auf, statt Bildschirmkoordinaten blind zu raten.
- Übergib an Maus-Tools stets reale X11-Bildschirmkoordinaten (`0..screen_w-1`, `0..screen_h-1`).
- Respektiere den Not-Stopp in der oberen linken Bildschirmecke `(0, 0)`: Wenn `FailSafeTriggered` gemeldet wird, halte sofort an und frage den Nutzer.
- Tippe keine Passwörter, Zugangsdaten oder destruktiven System-/Löschaktionen ohne ausdrücklichen Auftrag des Nutzers.
