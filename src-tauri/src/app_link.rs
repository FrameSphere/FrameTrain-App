// app_link.rs
//
// App per Link oeffnen: frametrain://open und frametrain://login.
//
// Links kann jede Website und jedes Programm aufrufen. Deshalb gibt es genau
// diese zwei Adressen ohne Inhalt: Parameter werden nicht gelesen, alles andere
// wird verworfen, und ins Log kommt nie die Adresse selbst.
//
// "login" merkt sich nur den Wunsch. Die Oberflaeche holt ihn mit
// `take_login_link` ab, sobald sie weiss, ob jemand angemeldet ist (kalter
// Start, Einrichtung beim ersten Start).

use std::sync::atomic::{AtomicBool, Ordering};

use reqwest::Url;
use tauri::Emitter;
use tauri_plugin_deep_link::DeepLinkExt;

/// Das zweite gehoert der Preview-App (tauri.preview.conf.json), damit sie der
/// installierten App ihre Links nicht wegnimmt.
const SCHEMES: [&str; 2] = ["frametrain", "frametrain-preview"];
/// Weckt das Hauptfenster: Wunsch mit `take_login_link` abholen.
const EVENT: &str = "login-link";

static LOGIN_WANTED: AtomicBool = AtomicBool::new(false);

#[derive(Debug, PartialEq, Clone, Copy)]
enum Link {
    Open,
    Login,
}

fn parse(url: &Url) -> Option<Link> {
    let plain = SCHEMES.contains(&url.scheme())
        && matches!(url.path(), "" | "/")
        && url.username().is_empty()
        && url.password().is_none()
        && url.port().is_none();
    match url.host_str().filter(|_| plain)? {
        "open" => Some(Link::Open),
        "login" => Some(Link::Login),
        _ => None,
    }
}

/// Startet das System die App fuer einen Link (Windows, Linux)? Dann zaehlen
/// keine anderen Schalter der Befehlszeile: sie koennten aus dem Link stammen.
pub fn started_by_link<S: AsRef<str>>(args: &[S]) -> bool {
    args.iter().skip(1).any(|a| {
        let scheme = a.as_ref().split(':').next().unwrap_or_default();
        a.as_ref().contains(':') && SCHEMES.iter().any(|s| scheme.eq_ignore_ascii_case(s))
    })
}

fn handle(app: &tauri::AppHandle, urls: &[Url]) {
    let Some(link) = urls.iter().find_map(parse) else {
        println!("[Link] Unbekannte Adresse verworfen");
        return;
    };
    println!("[Link] {:?}", link);
    crate::hosting_desktop::show_main(app, None);
    if link == Link::Login {
        LOGIN_WANTED.store(true, Ordering::SeqCst);
        let _ = app.emit_to("main", EVENT, ());
    }
}

/// Wollte ein Link die Anmeldung? Gilt nur einmal.
#[tauri::command]
pub fn take_login_link() -> bool {
    LOGIN_WANTED.swap(false, Ordering::SeqCst)
}

/// Muss als erstes Plugin angemeldet werden: ein zweiter Start gibt seinen Link
/// an die laufende App weiter und beendet sich, bevor er etwas anderes tut.
pub fn single_instance() -> tauri::plugin::TauriPlugin<tauri::Wry> {
    tauri_plugin_single_instance::init(|app, args, _cwd| {
        // Links hat das Deep-Link-Plugin schon an `handle` gegeben
        if !started_by_link(&args) {
            crate::hosting_desktop::show_main(app, None);
        }
    })
}

/// `tauri dev` traegt die Kennung der installierten App. Ohne diese Ausnahme
/// wuerde es sich sofort beenden, sobald sie laeuft.
pub fn single_instance_wanted(identifier: &str) -> bool {
    !(cfg!(debug_assertions) && identifier == "com.frametrain.desktop")
}

pub fn setup(app: &tauri::AppHandle) {
    let handle_app = app.clone();
    app.deep_link().on_open_url(move |event| handle(&handle_app, &event.urls()));
    // Link, der die App gestartet hat
    if let Ok(Some(urls)) = app.deep_link().get_current() {
        handle(app, &urls);
    }

    // Ein AppImage hat keinen Installer, der den Link anmeldet; nach dem
    // Verschieben stimmt der Pfad erst mit dem naechsten Start wieder.
    #[cfg(target_os = "linux")]
    if let Some(path) = std::env::var_os("APPIMAGE").filter(|_| !cfg!(debug_assertions)) {
        let app = app.clone();
        std::thread::spawn(move || {
            if let Err(e) = register_appimage(&app, &path.to_string_lossy()) {
                eprintln!("[Link] Anmelden beim System fehlgeschlagen: {}", e);
            }
        });
    }
}

/// Starter-Datei, mit der Linux den Link einem AppImage zuordnet.
///
/// Nicht `register_all` des Plugins: es setzt den Pfad immer in Anfuehrungszeichen,
/// und daran scheitert xdg-open ohne GNOME oder KDE (Exit-Code 4). Sie stehen
/// deshalb nur da, wo der Pfad sie braucht.
#[cfg(any(target_os = "linux", test))]
fn desktop_entry(name: &str, path: &str, scheme: &str) -> String {
    let plain = path.chars().all(|c| c.is_alphanumeric() || "/._-+".contains(c));
    let exec = if plain {
        path.to_string()
    } else {
        let mut quoted = String::from("\"");
        for c in path.chars() {
            match c {
                // Erst die Regel fuer Exec, dann die fuer Zeichenketten in der Datei
                '"' | '`' | '$' => quoted.extend(["\\\\", &c.to_string()]),
                '\\' => quoted.push_str("\\\\\\\\"),
                '%' => quoted.push_str("%%"),
                _ => quoted.push(c),
            }
        }
        quoted + "\""
    };
    format!(
        "[Desktop Entry]\nType=Application\nName={name}\nExec={exec} %u\nTerminal=false\n\
         NoDisplay=true\nMimeType=x-scheme-handler/{scheme};\n"
    )
}

#[cfg(target_os = "linux")]
fn register_appimage(app: &tauri::AppHandle, path: &str) -> Result<(), Box<dyn std::error::Error>> {
    use std::process::Command;
    use tauri::Manager;

    let config = app.config();
    let scheme = SCHEMES[usize::from(config.identifier.ends_with("preview"))];
    let name = config.product_name.as_deref().unwrap_or("FrameTrain");
    let dir = app.path().data_dir()?.join("applications");
    let file = format!("{}-link.desktop", config.identifier);
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join(&file), desktop_entry(name, path, scheme))?;

    // Fehlt auf schlanken Systemen; dann genuegt der Eintrag von xdg-mime
    let _ = Command::new("update-desktop-database").arg(&dir).status();
    let mime = format!("x-scheme-handler/{scheme}");
    let status = Command::new("xdg-mime").args(["default", &file, &mime]).status()?;
    if !status.success() {
        return Err(format!("xdg-mime: {status}").into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> Option<Link> {
        parse(&Url::parse(s).unwrap())
    }

    #[test]
    fn genau_zwei_adressen() {
        assert_eq!(p("frametrain://open"), Some(Link::Open));
        assert_eq!(p("frametrain://login"), Some(Link::Login));
        // Browser haengen teils einen Schraegstrich an
        assert_eq!(p("frametrain://login/"), Some(Link::Login));
        assert_eq!(p("frametrain-preview://login"), Some(Link::Login));
    }

    #[test]
    fn parameter_aendern_nichts() {
        assert_eq!(p("frametrain://open?key=ft_1234&code=ABCD#login"), Some(Link::Open));
        assert_eq!(p("frametrain://login?api_key=ft_1234"), Some(Link::Login));
    }

    #[test]
    fn alles_andere_wird_verworfen() {
        for url in [
            "frametrain:login", "frametrain:///login", "frametrain://", "frametrain://loginx",
            "frametrain://login/ft_1234", "frametrain://login:80", "frametrain://ft_1234@login",
            "frametrain://delete", "https://login", "https://frame-train.com/login", "file:///open",
        ] {
            assert_eq!(p(url), None, "{url}");
        }
    }

    #[test]
    fn schalter_neben_einem_link_zaehlen_nicht() {
        assert!(started_by_link(&["FrameTrain", "frametrain://open"]));
        assert!(started_by_link(&["FrameTrain", "FRAMETRAIN://x", "--setup-check", "a.json"]));
        assert!(!started_by_link(&["FrameTrain"]));
        assert!(!started_by_link(&["/opt/frametrain", "--setup-check", "a.json"]));
        assert!(!started_by_link(&["frametrain:x", "frametrain"]));
    }

    #[test]
    fn wunsch_gilt_einmal() {
        LOGIN_WANTED.store(true, Ordering::SeqCst);
        assert!(take_login_link());
        assert!(!take_login_link());
    }

    #[test]
    fn starter_datei_fuer_appimage() {
        let exec = |path: &str| {
            let entry = desktop_entry("FrameTrain", path, "frametrain");
            assert!(entry.ends_with("\nMimeType=x-scheme-handler/frametrain;\n"));
            entry.lines().find_map(|l| l.strip_prefix("Exec=")).unwrap().to_string()
        };
        assert_eq!(exec("/home/jörg/FrameTrain_1.14.0_amd64.AppImage"), "/home/jörg/FrameTrain_1.14.0_amd64.AppImage %u");
        assert_eq!(exec("/home/k/Meine Apps/F.AppImage"), r#""/home/k/Meine Apps/F.AppImage" %u"#);
        assert_eq!(exec("/a/50% $x/F"), r#""/a/50%% \\$x/F" %u"#);
    }

    /// Ohne %u bekommt die App auf Linux (deb) den Link nicht zu sehen.
    #[test]
    fn einstellungen_melden_den_link_an() {
        let conf = |s: &str| serde_json::from_str::<serde_json::Value>(s).unwrap();
        let main = conf(include_str!("../tauri.conf.json"));
        let preview = conf(include_str!("../tauri.preview.conf.json"));
        let schemes = "/plugins/deep-link/desktop/schemes";
        assert_eq!(main.pointer(schemes).unwrap(), &serde_json::json!([SCHEMES[0]]));
        assert_eq!(preview.pointer(schemes).unwrap(), &serde_json::json!([SCHEMES[1]]));
        assert_eq!(main.pointer("/bundle/linux/deb/desktopTemplate").unwrap(), "linux/main.desktop");
        assert!(include_str!("../linux/main.desktop").contains("Exec={{exec}} %u\n"));
    }
}
