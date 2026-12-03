// Menueleiste: "Tastenkuerzel" im Hilfe-Menue.
//
// Auf deutschen Tastaturen ist ⌘/ die Kombination ⌘⇧7. Ohne eigenen
// Menueeintrag faengt macOS sie ab und oeffnet die Hilfe-Suche — das Webview
// sieht den Tastendruck nie. Mit dem Eintrag (Kuerzel ⌘/) gehoert er der App;
// der Klick oder das Kuerzel schickt ein Ereignis an die Oberflaeche.

use tauri::menu::{MenuItem, MenuItemKind, HELP_SUBMENU_ID};
use tauri::{Emitter, Manager};

const ID: &str = "shortcut-help";
const EVENT: &str = "open-shortcut-help";

fn label(lang: &str) -> &'static str {
    if lang == "en" { "Keyboard Shortcuts" } else { "Tastenkürzel" }
}

pub fn setup(app: &tauri::AppHandle) {
    let Some(menu) = app.menu() else { return };
    let Some(MenuItemKind::Submenu(help)) = menu.get(HELP_SUBMENU_ID) else { return };
    let Ok(item) = MenuItem::with_id(app, ID, label("de"), true, Some("CmdOrCtrl+/")) else { return };
    if help.append(&item).is_err() {
        return;
    }
    app.on_menu_event(|app, e| {
        if e.id().as_ref() == ID {
            if let Some(w) = app.get_webview_window("main") {
                let _ = w.show();
                let _ = w.set_focus();
            }
            let _ = app.emit_to("main", EVENT, ());
        }
    });
}

/// Beschriftung an die Sprache der Oberflaeche anpassen.
pub fn apply_language(app: &tauri::AppHandle, lang: &str) {
    let Some(menu) = app.menu() else { return };
    let Some(MenuItemKind::Submenu(help)) = menu.get(HELP_SUBMENU_ID) else { return };
    if let Some(MenuItemKind::MenuItem(item)) = help.get(ID) {
        let _ = item.set_text(label(lang));
    }
}
