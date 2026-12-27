// setup_check.rs
// Erststart ohne Oberflaeche: derselbe System-Check und dieselbe Installation
// wie im Einrichtungsdialog, gestartet aus der ausgelieferten Datei.
//
//   FrameTrain --setup-check bericht.json [--plugins seq_classification,yolo]
//
// Damit testet scripts/erststart_test.py auf frischen Rechnern genau das, was
// Nutzer herunterladen — auch das, was der Starter des AppImage der App
// mitgibt. Das Ergebnis steht in der Datei (die Windows-App hat keine Konsole),
// Exit-Code 0 = Einrichtung vollstaendig, 1 = nicht.

use std::sync::Arc;
use crate::plugin_commands::{self, InstallEvent, Reporter};
use crate::python_env;

const FLAG: &str = "--setup-check";

#[derive(Debug, PartialEq)]
pub struct Options {
    report: String,
    plugins: Vec<String>,
}

pub fn requested(args: &[String]) -> Option<Options> {
    let value = |flag: &str| args.iter().skip(1).position(|a| a == flag).and_then(|i| args.get(i + 2)).cloned();
    Some(Options {
        report: value(FLAG)?,
        plugins: value("--plugins")
            .map(|p| p.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect())
            .unwrap_or_else(|| vec!["seq_classification".to_string()]),
    })
}

pub fn run(opts: Options) -> i32 {
    let preflight = plugin_commands::preflight_blocking();
    let mut problems = preflight.errors.clone();

    if preflight.ok {
        let report: Reporter = Arc::new(|e| {
            if let InstallEvent::Progress(p) = e { println!("[{}] {}", p.status, p.message); }
        });
        match plugin_commands::install_blocking(opts.plugins.clone(), &preflight.gpu_info, &report) {
            Ok(skipped) => {
                // Im Erststart kein Hindernis, im Release-Test schon
                problems.extend(skipped.into_iter().map(|p| format!("{}: {}", p.package, p.error)));
                problems.extend(plugin_commands::unusable_packages(&opts.plugins));
            }
            Err(e) => problems.push(e),
        }
    }

    // Ohne Schluesselbund laeuft die App, vergisst aber die Anmeldung.
    let keyring = crate::secret_store::probe();
    let python = python_env::resolve_python();
    let result = serde_json::json!({
        "ok": problems.is_empty(),
        "app_version": env!("CARGO_PKG_VERSION"),
        "plugins": opts.plugins,
        "preflight": preflight,
        "python": python,
        "own_env": python_env::is_managed(&python),
        "keyring_error": keyring.err(),
        "problems": problems,
    });
    let text = serde_json::to_string_pretty(&result).unwrap_or_default();
    println!("{}", text);
    if let Err(e) = std::fs::write(&opts.report, &text) {
        eprintln!("{}: {}", opts.report, e);
        return 1;
    }
    if problems.is_empty() { 0 } else { 1 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(a: &[&str]) -> Vec<String> { a.iter().map(|s| s.to_string()).collect() }

    #[test]
    fn nur_mit_schalter_und_datei() {
        assert_eq!(requested(&args(&["FrameTrain"])), None);
        assert_eq!(requested(&args(&["FrameTrain", "--setup-check"])), None);
        assert_eq!(requested(&args(&["FrameTrain", "--setup-check", "b.json"])),
            Some(Options { report: "b.json".into(), plugins: vec!["seq_classification".into()] }));
        assert_eq!(requested(&args(&["FrameTrain", "--setup-check", "b.json", "--plugins", "llm, yolo"])).unwrap().plugins,
            vec!["llm".to_string(), "yolo".to_string()]);
    }
}
