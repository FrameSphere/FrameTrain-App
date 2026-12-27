// User State Management for Multi-User Data Isolation
use crate::AppState;
use crate::auth::validate_credentials;
use tauri::State;
use serde::Serialize;

#[derive(Serialize)]
pub struct UserSession {
    pub user_id: String,
    pub email: String,
    pub logged_in_at: String,
    pub terms_accepted: Option<bool>,
    pub terms_updated: Option<bool>,
    pub diagnostics_consent: Option<bool>,
    pub team: Option<serde_json::Value>,
    pub member_name: Option<String>,
    pub free_until: Option<String>,
    /// Schluessel, mit dem die App weiterarbeitet (nach der Umstellung ein neuer)
    pub api_key: String,
    /// true = Geraeteschluessel ohne Passwort
    pub device_key: bool,
}

/// Womit die App nach der Pruefung weiterarbeitet und was dabei gespeichert
/// wird. `stored`: die Daten kamen aus dem Schluesselbund.
///
/// Der alte Zugang (Key + Passwort) wird erst abgeloest, wenn der neue
/// Geraeteschluessel gespeichert ist. Klappt das nicht, bleibt alles beim Alten
/// und der naechste Start versucht es erneut.
fn settle_login(
    api_key: String,
    password: String,
    device_key: Option<String>,
    stored: bool,
    store: impl Fn(&str, &str) -> Result<(), String>,
) -> (String, String) {
    if let Some(key) = device_key {
        match store(&key, "") {
            Ok(()) => return (key, String::new()),
            Err(e) => eprintln!("[Login] Umstellung auf Geräteschlüssel verschoben: {}", e),
        }
    }
    if !stored {
        if let Err(e) = store(&api_key, &password) {
            eprintln!("[Login] Anmeldung nicht gespeichert: {}", e);
        }
    }
    (api_key, password)
}

/// Prueft die Anmeldung, merkt sie sich und setzt den angemeldeten Nutzer.
#[tauri::command]
pub async fn login_user(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    api_key: String,
    password: String,
    takeover: Option<bool>,
    stored: Option<bool>,
) -> Result<UserSession, String> {
    let validation = validate_credentials(&api_key, &password, takeover.unwrap_or(false)).await?;

    let device_key = validation.device_key;
    let stored = stored.unwrap_or(false);
    let (api_key, password) = tauri::async_runtime::spawn_blocking(move || {
        settle_login(api_key, password, device_key, stored, |k, p| crate::store_login(&app, k, p))
    })
    .await
    .map_err(|e| e.to_string())?;

    state.db.lock()
        .map_err(|e| format!("Database lock error: {}", e))?
        .set_current_user(validation.user_id.clone());
    crate::secret_store::set_session_api_key(Some(api_key.clone()));

    Ok(UserSession {
        user_id: validation.user_id,
        email: validation.email,
        logged_in_at: chrono::Utc::now().to_rfc3339(),
        terms_accepted: validation.terms_accepted,
        terms_updated: validation.terms_updated,
        diagnostics_consent: validation.diagnostics_consent,
        team: validation.team,
        member_name: validation.member_name,
        free_until: validation.free_until,
        device_key: password.is_empty(),
        api_key,
    })
}

/// Meldet den Nutzer ab. `revoke_key`: bewusstes Abmelden — der Schluessel wird
/// auch beim Server abgemeldet, ohne dass jemand darauf wartet.
#[tauri::command]
pub fn logout_user(state: State<'_, AppState>, revoke_key: Option<String>) -> Result<(), String> {
    if let Some(key) = revoke_key {
        tauri::async_runtime::spawn(crate::device_login::logout_device(key));
    }
    crate::secret_store::set_session_api_key(None);
    state.db.lock()
        .map_err(|e| format!("Database lock error: {}", e))?
        .clear_current_user();
    println!("✅ User logged out");
    Ok(())
}

/// Check if a user is currently logged in
/// FIX: Direkt current_user_id prüfen statt indirekter list_models()-Abfrage
#[tauri::command]
pub fn is_user_logged_in(state: State<'_, AppState>) -> Result<bool, String> {
    let db = state.db.lock()
        .map_err(|e| format!("Database lock error: {}", e))?;
    
    Ok(db.get_current_user_id().is_some())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    type Saved = RefCell<Vec<(String, String)>>;

    fn run(device_key: Option<&str>, stored: bool, saved: &Saved, fail: bool) -> (String, String) {
        settle_login("ft_alt".into(), "geheim".into(), device_key.map(str::to_string), stored, |k, p| {
            if fail { return Err("Schlüsselbund gesperrt".into()); }
            saved.borrow_mut().push((k.into(), p.into()));
            Ok(())
        })
    }

    fn pair(k: &str, p: &str) -> (String, String) { (k.into(), p.into()) }

    #[test]
    fn umstellung_speichert_nur_noch_den_geraeteschluessel() {
        let saved = Saved::default();
        assert_eq!(run(Some("ft_neu"), true, &saved, false), pair("ft_neu", ""));
        assert_eq!(*saved.borrow(), vec![pair("ft_neu", "")]);
    }

    #[test]
    fn ohne_geraeteschluessel_bleibt_alles_wie_es_ist() {
        // Alter Server oder Business-Platz
        let saved = Saved::default();
        assert_eq!(run(None, true, &saved, false), pair("ft_alt", "geheim"));
        assert!(saved.borrow().is_empty(), "automatische Anmeldung schreibt nichts");
        assert_eq!(run(None, false, &saved, false), pair("ft_alt", "geheim"));
        assert_eq!(*saved.borrow(), vec![pair("ft_alt", "geheim")]);
    }

    #[test]
    fn laesst_sich_der_neue_nicht_speichern_gilt_der_alte_weiter() {
        let saved = Saved::default();
        assert_eq!(run(Some("ft_neu"), true, &saved, true), pair("ft_alt", "geheim"));
        assert!(saved.borrow().is_empty());
    }
}
