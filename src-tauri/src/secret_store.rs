// secret_store.rs
//
// Sichere Ablage sensibler Werte (KI-API-Keys, HF-Token, Login-Daten) im
// Betriebssystem-Schluesselbund statt im Klartext auf der Platte.
//
//   - macOS   -> Keychain
//   - Windows -> Credential Manager
//   - Linux   -> Secret Service (GNOME-Schluesselbund, KWallet)
//
// Manche Linux-Systeme haben keinen Schluesselbund-Dienst. Dort bleiben die
// Werte nur fuer die laufende Sitzung im Speicher — nie im Klartext auf der
// Platte. Die Anmeldung klappt dann, ist aber nach dem Neustart weg.
//
// Konto-Trennung: Das Frontend nennt nur noch einen LOGISCHEN Namen
// ("hf_token", "ai_key:anthropic", ...). Den Eintrag im Schluesselbund bildet
// das Backend selbst aus diesem Namen und dem gerade angemeldeten Nutzer.
// Vorher reichte die Webview den fertigen Kontonamen durch und konnte damit
// jeden Eintrag lesen — auch die Keys anderer FrameTrain-Accounts, und der
// HF-Token lag unter einem festen Namen fuer alle Accounts.

use keyring::{Entry, Error as KeyringError};
use std::collections::HashMap;
use std::sync::Mutex;
use tauri::State;

use crate::AppState;

/// Fester Service-Name im Schluesselbund (entspricht dem App-Identifier).
const SERVICE: &str = crate::database::APP_ID;

/// Anbieter, fuer die ein KI-Key abgelegt werden darf.
const AI_PROVIDERS: &[&str] = &["anthropic", "openai", "groq"];

/// Schluesselbund-Konto der gespeicherten Anmeldung (API-Key + Passwort).
/// Nur das Backend kommt daran; es gibt keinen Command, der es frei liest.
const LOGIN_ACCOUNT: &str = "ft_login";

fn entry(account: &str) -> Result<Entry, String> {
    Entry::new(SERVICE, account).map_err(|e| format!("Schluesselbund nicht verfuegbar: {}", e))
}

/// Nutzer-ID so, wie sie in einem Kontonamen stehen darf.
fn sanitize_user_id(user_id: &str) -> String {
    user_id.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').collect()
}

/// Logischer Name + Nutzer -> Kontoname im Schluesselbund.
///
/// Die Namen der KI-Keys entsprechen genau dem bisherigen Schema
/// (`ft_ai_key_<userId>_<provider>`), damit gespeicherte Keys erhalten bleiben.
pub fn account_for(user_id: &str, key: &str) -> Result<String, String> {
    let uid = sanitize_user_id(user_id);
    if uid.is_empty() {
        return Err("Nicht angemeldet".to_string());
    }
    match key {
        "hf_token" => Ok(format!("ft_hf_token_{}", uid)),
        // Altes gemeinsames KI-Konto (vor der Trennung nach Anbieter)
        "ai_key" => Ok(format!("ft_ai_key_{}", uid)),
        k => match k.strip_prefix("ai_key:") {
            Some(p) if AI_PROVIDERS.contains(&p) => Ok(format!("ft_ai_key_{}_{}", uid, p)),
            _ => Err(format!("Unbekannter Schluessel: {}", key)),
        },
    }
}

fn current_account(state: &State<'_, AppState>, key: &str) -> Result<String, String> {
    let uid = state.db.lock()
        .map_err(|e| format!("Database lock error: {}", e))?
        .get_current_user_id()
        .ok_or_else(|| "Nicht angemeldet".to_string())?;
    account_for(&uid, key)
}

// ============ Rohzugriff auf ein Konto (nur intern) ============

/// Ersatz fuer Linux ohne Schluesselbund-Dienst, siehe oben.
static SESSION_ONLY: Mutex<Option<HashMap<String, String>>> = Mutex::new(None);

fn session_only<R>(f: impl FnOnce(&mut HashMap<String, String>) -> R) -> R {
    let mut guard = SESSION_ONLY.lock().unwrap_or_else(|e| e.into_inner());
    f(guard.get_or_insert_with(HashMap::new))
}

fn raw_set(account: &str, value: &str) -> Result<(), String> {
    let result = entry(account).and_then(|e| e.set_password(value)
        .map_err(|e| format!("Konnte Geheimnis nicht speichern: {}", e)));
    if cfg!(target_os = "linux") {
        if let Err(e) = result {
            eprintln!("[Secrets] {} -- nur fuer diese Sitzung gemerkt", e);
            session_only(|m| m.insert(account.to_string(), value.to_string()));
            return Ok(());
        }
        session_only(|m| m.remove(account));
    }
    result
}

fn raw_get(account: &str) -> Result<Option<String>, String> {
    if cfg!(target_os = "linux") {
        if let Some(v) = session_only(|m| m.get(account).cloned()) { return Ok(Some(v)); }
    }
    match entry(account)?.get_password() {
        Ok(v) => Ok(Some(v)),
        Err(KeyringError::NoEntry) => Ok(None),
        Err(e) => Err(format!("Konnte Geheimnis nicht lesen: {}", e)),
    }
}

/// Behaelt der Schluesselbund dieses Rechners Werte wirklich? Prueft mit einem
/// eigenen Eintrag, der danach wieder verschwindet. Fuer den Setup-Check.
pub fn probe() -> Result<(), String> {
    let account = format!("ft_setup_check_{}", std::process::id());
    entry(&account)?.set_password("probe").map_err(|e| e.to_string())?;
    // Neues Entry: der Platzhalter von keyring merkt sich Werte nur im selben.
    let read = entry(&account)?.get_password().map_err(|e| e.to_string());
    let _ = entry(&account)?.delete_credential();
    match read?.as_str() {
        "probe" => Ok(()),
        other => Err(format!("Unerwarteter Wert ({} Zeichen)", other.len())),
    }
}

/// Ob ein Eintrag existiert — ohne das Geheimnis zu lesen. Unter macOS fragt
/// jedes Auslesen nach dem Schluesselbund-Passwort, sobald sich die Signatur
/// der App geaendert hat (ad-hoc, also bei jedem Release). Die Attribute eines
/// Eintrags sind nicht geschuetzt; die Abfrage kommt ohne Dialog aus.
fn raw_exists(account: &str) -> Result<bool, String> {
    #[cfg(target_os = "macos")]
    {
        use security_framework::item::{ItemClass, ItemSearchOptions, Limit};
        // errSecItemNotFound
        const NICHT_DA: i32 = -25300;
        return match ItemSearchOptions::new()
            .class(ItemClass::generic_password())
            .service(SERVICE)
            .account(account)
            .load_attributes(true)
            .limit(Limit::Max(1))
            .search()
        {
            Ok(treffer) => Ok(!treffer.is_empty()),
            Err(e) if e.code() == NICHT_DA => Ok(false),
            Err(e) => Err(format!("Schluesselbund nicht verfuegbar: {}", e)),
        };
    }
    #[cfg(not(target_os = "macos"))]
    {
        // Windows-Anmeldeinformationen fragen nicht nach; Lesen ist hier unkritisch.
        raw_get(account).map(|v| v.is_some())
    }
}

/// Ein bereits fehlender Eintrag gilt als Erfolg (idempotent).
fn raw_delete(account: &str) -> Result<(), String> {
    // Lag der Wert nur im Speicher, gibt es keinen Dienst, der loeschen koennte.
    if cfg!(target_os = "linux") && session_only(|m| m.remove(account)).is_some() {
        return Ok(());
    }
    match entry(account)?.delete_credential() {
        Ok(()) => Ok(()),
        Err(KeyringError::NoEntry) => Ok(()),
        Err(e) => Err(format!("Konnte Geheimnis nicht loeschen: {}", e)),
    }
}

// ============ Commands fuer das Frontend (immer im Konto des angemeldeten Nutzers) ============

#[tauri::command]
pub fn secret_set(state: State<'_, AppState>, key: String, value: String) -> Result<(), String> {
    raw_set(&current_account(&state, &key)?, &value)
}

/// Gibt `None` zurueck, wenn kein Eintrag existiert (kein Fehler).
#[tauri::command]
pub fn secret_get(state: State<'_, AppState>, key: String) -> Result<Option<String>, String> {
    raw_get(&current_account(&state, &key)?)
}

#[tauri::command]
pub fn secret_exists(state: State<'_, AppState>, key: String) -> Result<bool, String> {
    raw_exists(&current_account(&state, &key)?)
}

#[tauri::command]
pub fn secret_delete(state: State<'_, AppState>, key: String) -> Result<(), String> {
    raw_delete(&current_account(&state, &key)?)
}

// ============ Gespeicherte Anmeldung (nur Backend) ============

/// API-Key der laufenden Sitzung, fuer Hintergrunddienste (Fern-Relay).
/// Wird beim Login gesetzt und beim Logout geleert — so muss niemand die
/// Anmeldung erneut aus dem Schluesselbund lesen.
static SESSION_API_KEY: Mutex<Option<String>> = Mutex::new(None);

pub fn set_session_api_key(key: Option<String>) {
    if let Ok(mut g) = SESSION_API_KEY.lock() {
        *g = key;
    }
}

pub fn session_api_key() -> Option<String> {
    SESSION_API_KEY.lock().ok().and_then(|g| g.clone())
}

pub fn login_save(config: &str) -> Result<(), String> {
    raw_set(LOGIN_ACCOUNT, config)
}

pub fn login_load() -> Result<Option<String>, String> {
    raw_get(LOGIN_ACCOUNT)
}

pub fn login_clear() -> Result<(), String> {
    let _guard = login_lock();
    raw_delete(LOGIN_ACCOUNT)
}

/// Im selben Eintrag liegt auch das Farbschema. Lesen und Zurueckschreiben
/// laufen deshalb nacheinander — sonst holte ein Themenwechsel waehrend der
/// Umstellung den alten Schluessel samt Passwort zurueck.
static LOGIN_LOCK: Mutex<()> = Mutex::new(());

fn login_lock() -> std::sync::MutexGuard<'static, ()> {
    LOGIN_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Setzt Felder in der gespeicherten Konfiguration, alles andere bleibt.
fn merge_config(existing: Option<&str>, fields: &[(&str, &str)]) -> String {
    let mut map = existing
        .and_then(|raw| serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(raw).ok())
        .unwrap_or_default();
    for (k, v) in fields {
        map.insert(k.to_string(), serde_json::Value::String(v.to_string()));
    }
    serde_json::Value::Object(map).to_string()
}

/// Anmeldung ablegen. Bei einem Geraeteschluessel ist das Passwort leer.
/// Schlaegt das Schreiben fehl, steht im Schluesselbund weiter der alte Zugang.
pub fn login_store(api_key: &str, password: &str) -> Result<(), String> {
    let _guard = login_lock();
    let existing = login_load().ok().flatten();
    login_save(&merge_config(existing.as_deref(), &[("api_key", api_key), ("password", password)]))
}

/// Farbschema ablegen. Ist der Eintrag gerade nicht lesbar, wird nichts
/// geschrieben: sonst waere die Anmeldung darin ueberschrieben.
pub fn login_store_theme(theme: &str) -> Result<(), String> {
    let _guard = login_lock();
    let existing = login_load()?;
    login_save(&merge_config(existing.as_deref(), &[("theme", theme)]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn konten_sind_pro_nutzer_getrennt() {
        assert_eq!(account_for("user_a", "hf_token").unwrap(), "ft_hf_token_user_a");
        assert_ne!(account_for("user_a", "hf_token"), account_for("user_b", "hf_token"));
        assert_eq!(account_for("u1", "ai_key:groq").unwrap(), "ft_ai_key_u1_groq");
        assert_eq!(account_for("u1", "ai_key").unwrap(), "ft_ai_key_u1");
    }

    #[test]
    fn fremde_und_freie_namen_werden_abgelehnt() {
        // Frueher reichte die Webview den Kontonamen direkt durch.
        assert!(account_for("u1", "ft_ai_key_u2_groq").is_err());
        assert!(account_for("u1", "ft_login").is_err());
        assert!(account_for("u1", "ai_key:evil").is_err());
        assert!(account_for("u1", "ft_hf_token").is_err());
        // Ohne Nutzer kein gemeinsames "anon"-Konto mehr
        assert!(account_for("", "hf_token").is_err());
        // Nutzer-ID kann den Namen nicht verbiegen
        assert_eq!(account_for("a_b/../c", "hf_token").unwrap(), "ft_hf_token_a_bc");
    }

    #[test]
    fn umstellung_ersetzt_schluessel_und_passwort_und_behaelt_den_rest() {
        let alt = r#"{"api_key":"ft_alt","password":"geheim","theme":"light-gray"}"#;
        let v: serde_json::Value = serde_json::from_str(&merge_config(Some(alt), &[("api_key", "ft_neu"), ("password", "")])).unwrap();
        assert_eq!(v, serde_json::json!({ "api_key": "ft_neu", "password": "", "theme": "light-gray" }));
        let v: serde_json::Value = serde_json::from_str(&merge_config(Some(alt), &[("theme", "dark")])).unwrap();
        assert_eq!(v["api_key"], "ft_alt");
        assert_eq!(v["password"], "geheim");
        assert_eq!(merge_config(None, &[("theme", "dark")]), r#"{"theme":"dark"}"#);
        assert_eq!(merge_config(Some("kaputt"), &[("theme", "dark")]), r#"{"theme":"dark"}"#);
    }

    #[test]
    fn schluesselbund_behaelt_werte() {
        assert_eq!(probe(), Ok(()));
    }

    #[test]
    fn exists_findet_was_keyring_ablegt() {
        let account = format!("ft_test_exists_{}", std::process::id());
        assert_eq!(raw_exists(&account), Ok(false));
        raw_set(&account, "geheim").unwrap();
        assert_eq!(raw_exists(&account), Ok(true), "gleicher Dienst und gleiches Konto wie keyring");
        raw_delete(&account).unwrap();
        assert_eq!(raw_exists(&account), Ok(false));
    }
}
