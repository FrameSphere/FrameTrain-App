#!/usr/bin/env python3
"""Download und Erststart der ausgelieferten App pruefen.

    python scripts/erststart_test.py <installer> [--plugins a,b] [--out ordner]
    python scripts/erststart_test.py --app <programm> ...   # schon installiert

Laeuft auf frischen GitHub-Rechnern (.github/workflows/erststart-test.yml):
 1. Installer ausfuehren (.dmg, -setup.exe, .AppImage, .deb)
 2. App starten, auf die Oberflaeche warten, Bildschirmfoto machen,
    frametrain://open ueber das System aufrufen (nur Hinweis, wenn es scheitert)
 3. Einrichtung wie beim Erststart (--setup-check): System-Check, Pakete
    installieren, alles importieren
 4. App noch einmal starten: ueberlebt sie den Zustand nach der Einrichtung?

Installiert Programme und Pakete — nicht fuer den eigenen Rechner gedacht.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

READY_LINE = "[App] Oberflaeche geladen"


def log(msg):
    print(msg, flush=True)


def warn(msg):
    # GitHub zeigt das als gelben Hinweis am Lauf
    log(f"::warning::{msg}" if os.environ.get("GITHUB_ACTIONS") else f"WARNUNG: {msg}")


def run(*cmd, **kw):
    log("$ " + " ".join(map(str, cmd)))
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


# ── Installieren ─────────────────────────────────────────────────────

def install_dmg(path, work):
    mount = work / "dmg"
    mount.mkdir()
    run("hdiutil", "attach", path, "-nobrowse", "-readonly", "-mountpoint", mount)
    try:
        source = next(mount.glob("*.app"))
        app = Path("/Applications") / source.name
        if app.exists():
            sys.exit(f"{app} ist schon installiert — wird nicht ueberschrieben.")
        run("ditto", source, app)
    finally:
        run("hdiutil", "detach", mount)
    signed = subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)],
                            capture_output=True, text=True)
    if signed.returncode:
        warn("Mac-Signatur ungueltig: nach dem Download blockiert Gatekeeper die App. "
             + signed.stderr.strip().replace("\n", " "))
    return next((app / "Contents" / "MacOS").iterdir())


def install_exe(path, work):
    signature = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         f"(Get-AuthenticodeSignature -LiteralPath '{path}').Status"],
        capture_output=True, text=True).stdout.strip()
    if signature != "Valid":
        warn(f"Windows-Installer nicht gueltig signiert ({signature}): SmartScreen warnt.")
    run(path, "/S", timeout=300)
    base = Path(os.environ["LOCALAPPDATA"]) / "FrameTrain"
    programs = [p for p in base.glob("*.exe") if "uninstall" not in p.name.lower()]
    if len(programs) != 1:
        sys.exit(f"Programm nach der Installation nicht gefunden: {base}: {programs}")
    return programs[0]


def install_appimage(path, work):
    app = work / path.name
    shutil.copy(path, app)
    app.chmod(0o755)
    return app


def install_deb(path, work):
    run("sudo", "apt-get", "install", "-y", path)
    package = run("dpkg-deb", "-f", path, "Package", capture_output=True, text=True).stdout.strip()
    files = run("dpkg", "-L", package, capture_output=True, text=True).stdout.split("\n")
    return Path(next(f for f in files if f.startswith("/usr/bin/")))


INSTALLERS = {".dmg": install_dmg, ".exe": install_exe, ".appimage": install_appimage, ".deb": install_deb}


# ── Starten ──────────────────────────────────────────────────────────

def screenshot(target):
    if sys.platform == "darwin":
        cmd = ["screencapture", "-x", str(target)]
    elif sys.platform == "win32":
        cmd = ["powershell", "-NoProfile", "-Command",
               "Add-Type -AssemblyName System.Windows.Forms,System.Drawing;"
               "$b=[System.Windows.Forms.Screen]::PrimaryScreen.Bounds;"
               "$i=New-Object System.Drawing.Bitmap $b.Width,$b.Height;"
               "[System.Drawing.Graphics]::FromImage($i).CopyFromScreen($b.Location,[System.Drawing.Point]::Empty,$b.Size);"
               f"$i.Save('{target}')"]
    else:
        cmd = ["import", "-window", "root", str(target)]
    try:
        subprocess.run(cmd, check=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        warn(f"Bildschirmfoto fehlgeschlagen: {e}")


def stop(proc):
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.terminate()
    try:
        proc.wait(15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def check_link(log_file):
    """Kennt das System frametrain:// und kommt der Link in der laufenden App an?"""
    url = "frametrain://open"
    try:
        if sys.platform == "win32":
            os.startfile(url)
        else:
            subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", url], check=True, timeout=30)
        end = time.time() + 20
        while time.time() < end:
            if b"[Link] Open" in log_file.read_bytes():
                log("   Link frametrain://open angekommen")
                return
            time.sleep(0.5)
        warn(f"{url} kam nicht in der laufenden App an")
    except (OSError, subprocess.SubprocessError) as e:
        warn(f"{url} laesst sich nicht oeffnen: {e}")


def start_app(program, out, name, timeout, settle):
    """Startet die Oberflaeche. Gibt eine Fehlermeldung zurueck oder None."""
    log(f"== App starten ({name})")
    ready = threading.Event()
    env = dict(os.environ, RUST_BACKTRACE="1")
    proc = subprocess.Popen([str(program)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def reader():
        with open(out / f"{name}.log", "wb") as f:
            for line in proc.stdout:
                f.write(line)
                f.flush()
                if READY_LINE.encode() in line:
                    ready.set()

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    try:
        end = time.time() + timeout
        while time.time() < end and not ready.is_set() and proc.poll() is None:
            time.sleep(0.5)
        if ready.is_set():
            time.sleep(settle)  # erst zeichnen lassen; faengt auch spaete Abstuerze
        screenshot(out / f"{name}.png")
        if proc.poll() is not None:
            return f"App hat sich beendet (Code {proc.returncode}), siehe {name}.log"
        if not ready.is_set():
            return f"Oberflaeche nach {timeout}s nicht geladen, siehe {name}.log und {name}.png"
        log("   Oberflaeche geladen, App laeuft")
        check_link(out / f"{name}.log")
        if proc.poll() is not None:
            return f"App hat sich nach dem Link beendet (Code {proc.returncode}), siehe {name}.log"
        return None
    finally:
        if proc.poll() is None:
            stop(proc)
        thread.join(5)


# ── Einrichtung ──────────────────────────────────────────────────────

def setup(program, out, plugins, timeout):
    log("== Einrichtung (--setup-check)")
    report = out / "einrichtung.json"
    report.unlink(missing_ok=True)
    try:
        with open(out / "einrichtung.log", "wb") as f:
            code = subprocess.run([str(program), "--setup-check", str(report), "--plugins", plugins],
                                  stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        return [f"Einrichtung nach {timeout // 60} Minuten nicht fertig, siehe einrichtung.log"]
    if not report.exists():
        return [f"Kein Bericht (Code {code}), siehe einrichtung.log"]
    data = json.loads(report.read_text(encoding="utf-8"))
    log(json.dumps(data, indent=2, ensure_ascii=False))
    problems = list(data["problems"])
    if data["keyring_error"]:
        problems.append("Schluesselbund speichert nicht, die Anmeldung ginge verloren: " + data["keyring_error"])
    if code != (0 if data["ok"] else 1):
        problems.append(f"Exit-Code {code} passt nicht zum Bericht")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("installer", nargs="?", type=Path)
    ap.add_argument("--app", type=Path, help="Programm statt Installer")
    ap.add_argument("--plugins", default="seq_classification,yolo")
    ap.add_argument("--out", type=Path, default=Path("erststart-ergebnis"))
    ap.add_argument("--skip-gui", action="store_true")
    ap.add_argument("--start-timeout", type=int, default=120)
    ap.add_argument("--settle", type=int, default=10)
    ap.add_argument("--setup-timeout", type=int, default=45 * 60)
    a = ap.parse_args()
    if bool(a.installer) == bool(a.app):
        ap.error("Entweder einen Installer oder --app angeben")

    # In der Windows-Konsole ist cp1252 voreingestellt
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    if a.app:
        program = a.app.resolve()
    else:
        installer = a.installer.resolve()
        work = out / "arbeit"
        work.mkdir(exist_ok=True)
        program = INSTALLERS[installer.suffix.lower()](installer, work)
    log(f"== Programm: {program}")

    problems = []
    if not a.skip_gui:
        problems.append(start_app(program, out, "1-erster-start", a.start_timeout, a.settle))
    problems += setup(program, out, a.plugins, a.setup_timeout)
    if not a.skip_gui:
        problems.append(start_app(program, out, "2-nach-einrichtung", a.start_timeout, a.settle))
    problems = [p for p in problems if p]
    for p in problems:
        log(("::error::" if os.environ.get("GITHUB_ACTIONS") else "FEHLER: ") + p.replace("\n", " "))
    log("== " + ("FEHLGESCHLAGEN" if problems else "BESTANDEN"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
