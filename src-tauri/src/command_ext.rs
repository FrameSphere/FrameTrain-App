// command_ext.rs
// Verhindert unter Windows das Aufblitzen eines Konsolenfensters bei jedem
// Subprozess. std::process::Command oeffnet auf Windows fuer JEDEN Aufruf
// (python, pip, nvidia-smi, taskkill, ...) ein schwarzes cmd-Fenster, solange
// nicht CREATE_NO_WINDOW gesetzt ist. Genau das liess die Installation und den
// laufenden Betrieb "sketchy" wirken: staendig aufpoppende Terminalfenster.
//
// Auf Nicht-Windows-Plattformen ist `.no_window()` ein reiner No-Op, sodass
// derselbe Aufrufcode ueberall unveraendert bleibt.

use std::process::Command;

pub trait NoWindow {
    /// Bereitet einen Subprozess fuer alle Plattformen vor:
    ///  - Windows: CREATE_NO_WINDOW, damit kein Konsolenfenster aufblitzt.
    ///  - ueberall: Umgebung ohne PYTHONHOME und ohne die Pfade des AppImage
    ///    (siehe `strip_env`). Haengt bewusst hier, weil jeder Aufruf im Backend
    ///    ohnehin ueber `.no_window()` laeuft und so keiner vergessen wird.
    fn no_window(&mut self) -> &mut Self;
}

impl NoWindow for Command {
    fn no_window(&mut self) -> &mut Self {
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            self.creation_flags(CREATE_NO_WINDOW);
        }
        // Die Python-Skripte liegen im signierten App-Paket. Legt Python dort
        // __pycache__ an, passt die Signatur nicht mehr zum Inhalt. Vorhandene
        // .pyc der installierten Pakete liest es weiterhin.
        #[cfg(target_os = "macos")]
        self.env("PYTHONDONTWRITEBYTECODE", "1");
        let appdir = std::env::var("APPDIR").ok();
        // vars_os statt vars: vars() bricht bei nicht-UTF-8-Werten ab.
        let vars = std::env::vars_os()
            .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)));
        for (key, value) in strip_env(vars, appdir.as_deref()) {
            match value {
                Some(v) => self.env(key, v),
                None => self.env_remove(key),
            };
        }
        self
    }
}

/// Welche Variablen ein Subprozess anders sehen muss als die App selbst.
/// `None` = entfernen, `Some` = neuer Wert.
///
/// Der Starter des AppImage setzt PYTHONHOME, PYTHONPATH, LD_LIBRARY_PATH, PATH
/// u. a. auf den Ordner, in dem das AppImage eingehaengt ist. Die App braucht
/// das fuer ihre Webansicht, fremde Programme nicht: Mit PYTHONHOME auf einem
/// Ordner ohne Python bricht jedes Python beim Start ab ("No module named
/// 'encodings'"), nur `--version` klappt noch. Aus dem Erststart kam man so
/// nicht heraus.
///
/// PYTHONHOME faellt immer weg: es passt nur zu genau einem Interpreter und
/// verdeckt in einer virtuellen Umgebung deren Pakete.
fn strip_env(
    vars: impl Iterator<Item = (String, String)>,
    appdir: Option<&str>,
) -> Vec<(String, Option<String>)> {
    let appdir = appdir.map(|d| d.trim_end_matches('/')).filter(|d| !d.is_empty());
    let inside = |p: &str| appdir.map_or(false, |d| {
        p.strip_prefix(d).map_or(false, |rest| rest.is_empty() || rest.starts_with('/'))
    });
    let mut out = Vec::new();
    for (key, value) in vars {
        if key.eq_ignore_ascii_case("PYTHONHOME") {
            out.push((key, None));
            continue;
        }
        // Beschreiben das AppImage selbst, sind keine Suchpfade.
        if ["APPDIR", "APPIMAGE", "ARGV0", "OWD"].contains(&key.as_str()) { continue; }
        if appdir.is_none() || !value.split(':').any(inside) { continue; }
        let rest: Vec<&str> = value.split(':').filter(|p| !p.is_empty() && !inside(p)).collect();
        out.push((key, if rest.is_empty() { None } else { Some(rest.join(":")) }));
    }
    out
}

/// Erzwingt UTF-8 fuer stdin/stdout/stderr des Python-Subprozesses.
///
/// Auf Windows ist die Standard-Kodierung cp1252 (charmap). Sobald die Engine
/// (oder tqdm/HuggingFace, oder ein User-Dev-Skript) ein Zeichen ausserhalb von
/// cp1252 ausgibt — z.B. ✅ (U+2705) — stirbt der print mit UnicodeEncodeError
/// und das Training endet, bevor es beginnt. PYTHONUTF8=1 aktiviert den UTF-8-
/// Modus des Interpreters von Anfang an; PYTHONIOENCODING ist die Absicherung
/// fuer aeltere Interpreter. Auf Mac/Linux schadet es nicht (dort ist es Default).
pub trait PythonUtf8 {
    fn python_utf8(&mut self) -> &mut Self;
}

impl PythonUtf8 for Command {
    fn python_utf8(&mut self) -> &mut Self {
        self.env("PYTHONUTF8", "1")
            .env("PYTHONIOENCODING", "utf-8")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(vars: &[(&str, &str)], appdir: Option<&str>) -> Vec<(String, Option<String>)> {
        strip_env(vars.iter().map(|(k, v)| (k.to_string(), v.to_string())), appdir)
    }

    #[test]
    fn appimage_pfade_verschwinden_eigene_bleiben() {
        let d = "/tmp/.mount_FrameTabc";
        let out = run(&[
            ("PYTHONHOME", "/tmp/.mount_FrameTabc/usr/"),
            ("PYTHONPATH", "/tmp/.mount_FrameTabc/usr/share/pyshared/:"),
            ("LD_LIBRARY_PATH", "/tmp/.mount_FrameTabc/usr/lib/:/opt/cuda/lib"),
            ("PATH", "/tmp/.mount_FrameTabc/usr/bin/:/usr/bin:/bin"),
            ("APPDIR", d),
            ("APPIMAGE", "/home/k/FrameTrain.AppImage"),
            ("HOME", "/home/k"),
            ("ANDERES", "/tmp/.mount_FrameTabcdef/x"),
        ], Some(d));
        assert_eq!(out, vec![
            ("PYTHONHOME".into(), None),
            ("PYTHONPATH".into(), None),
            ("LD_LIBRARY_PATH".into(), Some("/opt/cuda/lib".into())),
            ("PATH".into(), Some("/usr/bin:/bin".into())),
        ]);
    }

    #[test]
    fn ohne_appimage_faellt_nur_pythonhome_weg() {
        let out = run(&[("PATH", "/usr/bin:/bin"), ("LD_LIBRARY_PATH", "/opt/cuda/lib"), ("PYTHONHOME", "/x")], None);
        assert_eq!(out, vec![("PYTHONHOME".to_string(), None)]);
    }
}
