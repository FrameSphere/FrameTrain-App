// Auswahl des Python-Interpreters — eine Stelle fuer die ganze App.
//
// Bisher lag dieselbe Suche viermal im Code (Training, Dev-Training, Tests,
// Labor) und der Erststart nahm zusaetzlich einfach das erste `python3` aus dem
// PATH. Auf einem Rechner mit mehreren Interpretern hiess das: die Einrichtung
// installiert die Pakete in Interpreter A, trainiert wird aber mit B.
//
// Regeln:
//  - Unterstuetzt ist Python 3.10 bis 3.13. torch, transformers 5, peft,
//    accelerate, datasets und sentence-transformers verlangen >= 3.10; 3.9 bekaeme
//    nur alte Versionen, gegen die die Plugins nie getestet wurden.
//  - Unter den unterstuetzten gewinnt einer mit funktionierendem torch, sonst
//    die hoechste Version. Ein altes 3.9 mit torch schlaegt KEIN neues 3.12 —
//    sonst bliebe die App nach "bitte Python 3.12 installieren" beim alten.
//  - Eine Mac-App aus dem Finder hat einen kurzen PATH (ohne Homebrew). Darum
//    werden die ueblichen Installationsorte direkt abgesucht: Homebrew,
//    python.org (/Library/Frameworks), unter Windows der py-Starter und
//    %LOCALAPPDATA%\Programs\Python.
//  - /usr/bin/python3 ist auf einem Mac ohne Entwicklerwerkzeuge nur ein
//    Platzhalter, der beim Aufruf einen Installationsdialog oeffnet. Er wird nur
//    gefragt, wenn die Command Line Tools wirklich da sind.
//  - Pakete landen in einer eigenen virtuellen Umgebung (~/.frametrain/
//    python-env). Homebrew, Ubuntu ab 23.04 und Debian 12 verweigern pip im
//    System-Python (PEP 668). Ist sie fertig eingerichtet, gewinnt sie immer.
//  - Wer schon ein eigenes Python mit torch hat, in das pip installieren darf,
//    behaelt es: kein erneuter Download von mehreren Gigabyte nach dem Update.

use std::path::{Path, PathBuf};
use std::process::Command;
use crate::command_ext::NoWindow;

/// Kleinste unterstuetzte Version.
pub const MIN_SUPPORTED: (u32, u32) = (3, 10);
/// Groesste getestete Version. Neuere werden genommen, aber erst danach.
pub const MAX_TESTED: (u32, u32) = (3, 13);

/// Version aus der Ausgabe von `python --version` ("Python 3.11.1").
pub fn parse_version(s: &str) -> Option<(u32, u32, u32)> {
    let parts: Vec<&str> = s.split_whitespace().collect();
    if parts.len() < 2 { return None; }
    let nums: Vec<&str> = parts[1].split('.').collect();
    if nums.len() < 2 { return None; }
    let major = nums[0].parse::<u32>().ok()?;
    let minor = nums[1].parse::<u32>().ok()?;
    let patch = nums.get(2)
        .and_then(|p| p.trim_end_matches(|c: char| !c.is_ascii_digit()).parse::<u32>().ok())
        .unwrap_or(0);
    Some((major, minor, patch))
}

/// Liegt die Version im unterstuetzten Bereich (>= 3.10)?
pub fn is_supported(v: (u32, u32, u32)) -> bool {
    v.0 == 3 && (v.0, v.1) >= MIN_SUPPORTED
}

#[derive(Clone, Debug)]
struct Candidate {
    path: String,
    version: (u32, u32, u32),
}

fn version_of(cmd: &str) -> Option<(u32, u32, u32)> {
    let out = Command::new(cmd).no_window().arg("--version").output().ok()?;
    if !out.status.success() { return None; }
    // Aeltere Versionen schreiben nach stderr statt stdout
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    parse_version(&combined)
}

/// Auf dem Mac: sind die Command Line Tools (oder Xcode) installiert? Ohne sie
/// ist /usr/bin/python3 nur der Platzhalter mit Installationsdialog.
fn macos_clt_present() -> bool {
    std::path::Path::new("/Library/Developer/CommandLineTools/usr/bin/python3").exists()
        || std::path::Path::new("/Applications/Xcode.app").exists()
}

/// Pfade aus `py -0p` (" -V:3.12 *   C:\Program Files\Python312\python.exe").
/// Der Pfad beginnt beim Laufwerksbuchstaben und darf Leerzeichen enthalten.
fn parse_py_launcher(out: &str) -> Vec<String> {
    out.lines()
        .filter_map(|line| {
            let pos = line.find(":\\")?;
            if pos == 0 { return None; }
            let p = line[pos - 1..].trim();
            p.to_lowercase().ends_with(".exe").then(|| p.to_string())
        })
        .collect()
}

/// Alle Pfade, die als Interpreter in Frage kommen (noch ohne Versionspruefung).
fn candidate_paths() -> Vec<String> {
    let mut paths: Vec<String> = Vec::new();
    let names = ["python3.13", "python3.12", "python3.11", "python3.10", "python3"];

    if cfg!(target_os = "windows") {
        // py-Starter: listet alle installierten Interpreter mit Pfad ("-V:3.12 *  C:\...\python.exe")
        if let Ok(out) = Command::new("py").no_window().arg("-0p").output() {
            paths.extend(parse_py_launcher(&String::from_utf8_lossy(&out.stdout)));
        }
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            let base = std::path::Path::new(&local).join("Programs").join("Python");
            if let Ok(entries) = std::fs::read_dir(&base) {
                for e in entries.flatten() {
                    let exe = e.path().join("python.exe");
                    if exe.exists() { paths.push(exe.to_string_lossy().to_string()); }
                }
            }
        }
        paths.push("python".to_string());
        paths.push("python3".to_string());
        return paths;
    }

    let clt = !cfg!(target_os = "macos") || macos_clt_present();
    let mut bases: Vec<String> = vec!["/opt/homebrew/bin".into(), "/usr/local/bin".into()];
    // python.org-Installer: /Library/Frameworks/Python.framework/Versions/3.x/bin
    if cfg!(target_os = "macos") {
        if let Ok(entries) = std::fs::read_dir("/Library/Frameworks/Python.framework/Versions") {
            let mut vers: Vec<String> = entries.flatten()
                .map(|e| e.path().join("bin").to_string_lossy().to_string())
                .collect();
            vers.sort();
            bases.extend(vers);
        }
    }
    if clt { bases.push("/usr/bin".into()); }
    for base in &bases {
        for name in &names {
            paths.push(format!("{}/{}", base, name));
        }
    }
    // Zuletzt, was der PATH hergibt (Linux, pyenv, conda). "python3" aus einem
    // Finder-PATH waere auf dem Mac wieder /usr/bin/python3 — nur mit CLT.
    if clt {
        paths.push("python3".to_string());
        paths.push("python".to_string());
    }
    paths
}

fn candidates() -> Vec<Candidate> {
    let mut found: Vec<Candidate> = Vec::new();
    for p in candidate_paths() {
        // Nicht existierende absolute Pfade gar nicht erst starten.
        if p.contains('/') || p.contains('\\') {
            if !std::path::Path::new(&p).exists() { continue; }
        }
        if let Some(v) = version_of(&p) {
            found.push(Candidate { path: p, version: v });
        }
    }
    // Nur echte Duplikate (Symlink auf dieselbe Binaerdatei) entfernen — Version
    // allein reicht nicht: /opt/homebrew und /usr/local koennen dieselbe Version
    // mit unterschiedlichen site-packages haben (nur eine davon hat torch).
    let mut seen: Vec<std::path::PathBuf> = Vec::new();
    found.retain(|c| {
        let key = std::fs::canonicalize(&c.path).unwrap_or_else(|_| std::path::PathBuf::from(&c.path));
        if seen.contains(&key) { false } else { seen.push(key); true }
    });
    found
}

/// Reihenfolge der Kandidaten: unterstuetzt und getestet (3.10-3.13, hoechste
/// zuerst), dann neuere als getestet, dann zu alte.
fn rank(list: &mut Vec<Candidate>) {
    list.sort_by_key(|c| {
        let mm = (c.version.0, c.version.1);
        let group = if !is_supported(c.version) { 2 } else if mm > MAX_TESTED { 1 } else { 0 };
        (group, std::cmp::Reverse(c.version))
    });
}

/// Auswahlregel ohne Prozessstarts — `has_torch` wird nur fuer unterstuetzte
/// Kandidaten gefragt. Getrennt, damit sie testbar ist.
fn choose(mut list: Vec<Candidate>, has_torch: &dyn Fn(&str) -> bool) -> Option<Candidate> {
    rank(&mut list);
    if let Some(c) = list.iter().filter(|c| is_supported(c.version)).find(|c| has_torch(&c.path)) {
        return Some(c.clone());
    }
    list.into_iter().next()
}

fn torch_works(path: &str) -> bool {
    // torch + torchvision/torchaudio (falls installiert) muessen zusammenpassen
    let torch_check = "import torch\nfor _m in ('torchvision', 'torchaudio'):\n    try:\n        __import__(_m)\n    except ImportError:\n        pass";
    let ok = Command::new(path).no_window().args(["-c", torch_check]).output()
        .map(|o| o.status.success()).unwrap_or(false);
    if ok { return true; }
    let bare = Command::new(path).no_window().args(["-c", "import torch"]).output()
        .map(|o| o.status.success()).unwrap_or(false);
    if bare {
        println!("[Python] torchvision/torchaudio defekt oder inkompatibel bei {} — Fix: {} -m pip install --upgrade torch torchvision torchaudio", path, path);
    }
    bare
}

fn fallback() -> String {
    if cfg!(target_os = "windows") { "python".to_string() } else { "python3".to_string() }
}

pub fn resolve_python() -> String {
    if let Some(p) = managed_python() { return p; }
    choose(candidates(), &torch_works).map(|c| c.path).unwrap_or_else(fallback)
}

// ── Eigene Umgebung der App ──────────────────────────────────────────

/// Liegt in der Umgebung, sobald eine Installation ganz durchgelaufen ist.
/// Vorher nutzt die App sie nicht: bricht der Download ab, soll ein bis dahin
/// funktionierendes Python nicht durch eine halbe Umgebung ersetzt sein.
const READY_MARKER: &str = ".frametrain-ready";

/// Im Home statt im App-Datenordner: dessen Pfad enthaelt auf dem Mac ein
/// Leerzeichen, und unter Windows sind die Pfade in torch schon lang genug.
pub fn managed_env_dir() -> Option<PathBuf> {
    let dir = if crate::database::is_preview_build() { ".frametrain-preview" } else { ".frametrain" };
    dirs::home_dir().map(|h| h.join(dir).join("python-env"))
}

fn env_python(dir: &Path) -> PathBuf {
    if cfg!(target_os = "windows") { dir.join("Scripts").join("python.exe") } else { dir.join("bin").join("python") }
}

/// (major, minor) aus der pyvenv.cfg ("version = 3.12.4").
fn cfg_version(cfg: &str) -> Option<(u32, u32)> {
    cfg.lines().find_map(|l| {
        let (key, value) = l.split_once('=')?;
        if !key.trim().eq_ignore_ascii_case("version") { return None; }
        parse_version(&format!("Python {}", value.trim())).map(|v| (v.0, v.1))
    })
}

/// Interpreter der Umgebung, falls er laeuft. Zeigt ihr Basis-Python nach einem
/// System-Update auf eine andere Version, findet es die Pakete unter
/// lib/python3.x nicht mehr — dann gilt sie als kaputt und wird neu angelegt.
fn usable_env(dir: &Path) -> Option<(String, (u32, u32, u32))> {
    let cfg = std::fs::read_to_string(dir.join("pyvenv.cfg")).ok()?;
    let python = env_python(dir).to_string_lossy().to_string();
    let v = version_of(&python)?;
    (is_supported(v) && cfg_version(&cfg) == Some((v.0, v.1))).then_some((python, v))
}

fn managed_python() -> Option<String> {
    let dir = managed_env_dir()?;
    if !dir.join(READY_MARKER).exists() { return None; }
    usable_env(&dir).map(|(p, _)| p)
}

/// Gehoert dieser Interpreter zur Umgebung der App?
pub fn is_managed(python: &str) -> bool {
    managed_env_dir().map_or(false, |d| Path::new(python).starts_with(d))
}

/// Nach vollstaendiger Installation: ab jetzt nutzt die App die Umgebung.
pub fn mark_env_ready() -> Result<(), String> {
    let dir = managed_env_dir().ok_or("Home-Verzeichnis nicht gefunden")?;
    std::fs::write(dir.join(READY_MARKER), "").map_err(|e| format!("Python-Umgebung: {}", e))
}

/// Was ein Interpreter zum Einrichten mitbringt.
#[derive(Clone, Copy, Debug, Default, serde::Deserialize)]
struct Traits {
    /// venv UND ensurepip vorhanden (Debian/Ubuntu liefern sie getrennt aus)
    venv: bool,
    pip: bool,
    /// pip wuerde ablehnen (PEP 668)
    managed: bool,
}

fn traits_of(python: &str) -> Option<Traits> {
    let script = "import sys, os, json, sysconfig, importlib.util as u\n\
        has = lambda *m: all(u.find_spec(x) is not None for x in m)\n\
        print('FT_PY ' + json.dumps({'venv': has('venv', 'ensurepip'), 'pip': has('pip'), \
        'managed': sys.prefix == sys.base_prefix and os.path.exists(os.path.join(sysconfig.get_path('stdlib'), 'EXTERNALLY-MANAGED'))}))";
    let out = Command::new(python).no_window().args(["-c", script]).output().ok()?;
    String::from_utf8_lossy(&out.stdout).lines()
        .find_map(|l| l.strip_prefix("FT_PY "))
        .and_then(|j| serde_json::from_str(j).ok())
}

/// Wohin die Pakete installiert werden.
#[derive(Clone, Debug, PartialEq)]
pub struct InstallTarget {
    /// Interpreter, der installiert — bei `create_env` das Basis-Python.
    pub python: String,
    pub version: (u32, u32, u32),
    pub create_env: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TargetError {
    NoPython,
    TooOld((u32, u32, u32)),
    /// Python passt, aber venv/ensurepip fehlen.
    NoVenv { python: String, version: (u32, u32, u32) },
}

/// Regel ohne Prozessstarts, damit sie testbar ist.
fn choose_target(
    mut list: Vec<Candidate>,
    has_torch: &dyn Fn(&str) -> bool,
    traits: &dyn Fn(&str) -> Option<Traits>,
) -> Result<InstallTarget, TargetError> {
    rank(&mut list);
    let supported: Vec<(&Candidate, Traits)> = list.iter()
        .filter(|c| is_supported(c.version))
        .map(|c| (c, traits(&c.path).unwrap_or_default()))
        .collect();
    let target = |c: &Candidate, create_env| InstallTarget { python: c.path.clone(), version: c.version, create_env };
    // Bestehende Einrichtung im eigenen Python weiterverwenden
    if let Some((c, _)) = supported.iter().find(|(c, t)| t.pip && !t.managed && has_torch(&c.path)) {
        return Ok(target(c, false));
    }
    if let Some((c, _)) = supported.iter().find(|(_, t)| t.venv) {
        return Ok(target(c, true));
    }
    match (supported.first(), list.first()) {
        (Some((c, _)), _) => Err(TargetError::NoVenv { python: c.path.clone(), version: c.version }),
        (None, Some(c)) => Err(TargetError::TooOld(c.version)),
        (None, None) => Err(TargetError::NoPython),
    }
}

pub fn install_target() -> Result<InstallTarget, TargetError> {
    // Auch eine angefangene Umgebung weiterbenutzen: nach einem abgebrochenen
    // Download muss sonst alles noch einmal geladen werden.
    if let Some((python, version)) = managed_env_dir().and_then(|d| usable_env(&d)) {
        if traits_of(&python).map_or(false, |t| t.pip) {
            return Ok(InstallTarget { python, version, create_env: false });
        }
    }
    choose_target(candidates(), &torch_works, &traits_of)
}

/// Legt die Umgebung an und gibt ihren Interpreter zurueck.
pub fn create_env(base: &str) -> Result<String, String> {
    let dir = managed_env_dir().ok_or("Home-Verzeichnis nicht gefunden")?;
    if let Some(parent) = dir.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {}", parent.display(), e))?;
    }
    // --clear raeumt eine kaputte oder halb angelegte Umgebung weg.
    let out = Command::new(base).no_window()
        .args(["-m", "venv", "--clear"]).arg(&dir)
        .output().map_err(|e| format!("{}: {}", base, e))?;
    if !out.status.success() {
        let text = format!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        return Err(lines[lines.len().saturating_sub(4)..].join(" | "));
    }
    usable_env(&dir).map(|(p, _)| p)
        .ok_or_else(|| format!("Python in {} startet nicht", dir.display()))
}

/// Wie `resolve_python`, zusaetzlich die Versionsnummer ("3.11.1") des
/// gewaehlten Interpreters — fuer den System-Check beim Erststart.
pub fn resolve_python_with_version() -> (Option<String>, Option<String>) {
    let path = resolve_python();
    let version = version_of(&path).map(|(a, b, c)| format!("{}.{}.{}", a, b, c));
    if version.is_none() {
        // Interpreter laesst sich nicht starten
        return (None, None);
    }
    (Some(path), version)
}

/// Wie man ein passendes Python bekommt — je Betriebssystem.
pub fn install_hint() -> String {
    if cfg!(target_os = "macos") {
        "Installiere Python 3.12 von https://www.python.org/downloads/macos/ (oder mit Homebrew: brew install python@3.12) und starte FrameTrain neu.".to_string()
    } else if cfg!(target_os = "windows") {
        "Installiere Python 3.12 von https://www.python.org/downloads/windows/ (Haken bei \"Add python.exe to PATH\" setzen) und starte FrameTrain neu.".to_string()
    } else {
        // python3 statt python3.12: Ubuntu 22.04 und Debian 12 haben kein Paket
        // python3.12, ihr python3 (3.10 bzw. 3.11) reicht aber aus.
        "Installiere Python 3.10 bis 3.13 über die Paketverwaltung (Ubuntu/Debian: sudo apt install python3 python3-venv) und starte FrameTrain neu.".to_string()
    }
}

/// Python ist da, aber ohne venv/ensurepip.
pub fn venv_hint(version: (u32, u32, u32)) -> String {
    if cfg!(target_os = "linux") {
        format!("Führe im Terminal aus: sudo apt install python{}.{}-venv (andere Distributionen: das Paket mit venv und ensurepip) und klicke dann auf \"Erneut prüfen\".", version.0, version.1)
    } else {
        install_hint()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(path: &str, v: (u32, u32, u32)) -> Candidate { Candidate { path: path.into(), version: v } }

    #[test]
    fn neues_python_schlaegt_altes_mit_torch() {
        // Genau der Fall "altes 3.9 hat torch, Nutzer installiert auf Hinweis 3.12"
        let list = vec![c("/usr/bin/python3", (3, 9, 6)), c("/usr/local/bin/python3.12", (3, 12, 4))];
        let torch = |p: &str| p == "/usr/bin/python3";
        assert_eq!(choose(list, &torch).unwrap().path, "/usr/local/bin/python3.12");
    }

    #[test]
    fn torch_entscheidet_unter_den_unterstuetzten() {
        let list = vec![c("a3.13", (3, 13, 0)), c("b3.11", (3, 11, 1))];
        let torch = |p: &str| p == "b3.11";
        assert_eq!(choose(list, &torch).unwrap().path, "b3.11");
    }

    #[test]
    fn getestete_version_vor_neuerer() {
        let list = vec![c("neu", (3, 14, 0)), c("getestet", (3, 12, 0))];
        assert_eq!(choose(list, &|_| false).unwrap().path, "getestet");
    }

    #[test]
    fn nur_zu_altes_python_wird_trotzdem_gemeldet() {
        // Der System-Check braucht einen Pfad, um "zu alt" sagen zu koennen.
        let list = vec![c("/usr/bin/python3", (3, 9, 6))];
        let chosen = choose(list, &|_| true).unwrap();
        assert!(!is_supported(chosen.version));
    }

    #[test]
    fn py_starter_mit_leerzeichen_im_pfad() {
        let out = " -V:3.12 *        C:\\Program Files\\Python312\\python.exe\n -V:3.10          C:\\Users\\k\\AppData\\Local\\Programs\\Python\\Python310\\python.exe\n";
        assert_eq!(parse_py_launcher(out), vec![
            "C:\\Program Files\\Python312\\python.exe".to_string(),
            "C:\\Users\\k\\AppData\\Local\\Programs\\Python\\Python310\\python.exe".to_string(),
        ]);
    }

    #[test]
    fn versionsausgabe() {
        assert_eq!(parse_version("Python 3.12.1"), Some((3, 12, 1)));
        assert_eq!(parse_version("Python 3.13.0rc1"), Some((3, 13, 0)));
        assert!(is_supported((3, 10, 0)) && !is_supported((3, 9, 18)));
    }

    // ── Eigene Umgebung ──

    const FREE: Traits = Traits { venv: true, pip: true, managed: false };
    const PEP668: Traits = Traits { venv: true, pip: true, managed: true };

    #[test]
    fn frischer_rechner_bekommt_eine_eigene_umgebung() {
        for t in [FREE, PEP668] {
            let got = choose_target(vec![c("py3.12", (3, 12, 4))], &|_| false, &|_| Some(t)).unwrap();
            assert_eq!(got, InstallTarget { python: "py3.12".into(), version: (3, 12, 4), create_env: true });
        }
    }

    #[test]
    fn bestehendes_torch_bleibt_wo_es_ist() {
        let list = vec![c("neu3.13", (3, 13, 0)), c("mein3.11", (3, 11, 1))];
        let got = choose_target(list, &|p| p == "mein3.11", &|_| Some(FREE)).unwrap();
        assert_eq!((got.python.as_str(), got.create_env), ("mein3.11", false));
    }

    #[test]
    fn gesperrtes_python_mit_torch_braucht_trotzdem_eine_umgebung() {
        let got = choose_target(vec![c("arch", (3, 13, 0))], &|_| true, &|_| Some(PEP668)).unwrap();
        assert!(got.create_env);
    }

    #[test]
    fn python_ohne_venv_wird_uebersprungen_oder_gemeldet() {
        let no_venv = Traits { venv: false, pip: true, managed: true };
        let traits = |p: &str| Some(if p == "ohne" { no_venv } else { FREE });
        let list = vec![c("ohne", (3, 13, 0)), c("mit", (3, 12, 0))];
        assert_eq!(choose_target(list, &|_| false, &traits).unwrap().python, "mit");
        assert_eq!(choose_target(vec![c("ohne", (3, 12, 3))], &|_| false, &traits),
            Err(TargetError::NoVenv { python: "ohne".into(), version: (3, 12, 3) }));
    }

    #[test]
    fn zu_altes_und_fehlendes_python() {
        assert_eq!(choose_target(vec![c("alt", (3, 9, 6))], &|_| true, &|_| Some(FREE)), Err(TargetError::TooOld((3, 9, 6))));
        assert_eq!(choose_target(vec![], &|_| true, &|_| None), Err(TargetError::NoPython));
    }

    #[test]
    fn version_aus_pyvenv_cfg() {
        assert_eq!(cfg_version("home = /usr/bin\ninclude-system-site-packages = false\nversion = 3.12.4\n"), Some((3, 12)));
        assert_eq!(cfg_version("home = /usr/bin\n"), None);
    }
}
