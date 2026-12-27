// Authentifizierungs-Modul für Backend-API Integration
// Verwendet das cloud-hosted Backend anstatt direkter Datenbankverbindung

use serde::{Deserialize, Serialize};
use crate::api_config::endpoints;

/// Ohne Debug: enthaelt womoeglich einen Schluessel.
pub struct ApiKeyValidation {
    pub user_id: String,
    pub email: String,
    /// None = aeltere Server-Version ohne das Feld (dann nichts erzwingen).
    pub terms_accepted: Option<bool>,
    /// Frueher zugestimmt, aber einer aelteren AGB-Fassung.
    pub terms_updated: Option<bool>,
    pub diagnostics_consent: Option<bool>,
    /// Business: Team, Rolle und Platz; None = Einzelkonto oder aeltere Server-Version.
    pub team: Option<serde_json::Value>,
    /// Name der Person auf einem Business-Platz (sonst None).
    pub member_name: Option<String>,
    /// Ende des kostenlosen Zugangs (ISO); None = Abo, Team oder aeltere Server-Version.
    pub free_until: Option<String>,
    /// Neuer Geraeteschluessel, der Key und Passwort ersetzt (Umstellung).
    pub device_key: Option<String>,
}

#[derive(Serialize)]
struct CredentialRequest {
    #[serde(rename = "apiKey")]
    api_key: String,
    password: String, // leer für OAuth-Accounts, Server entscheidet
    /// Geraet fuer Business-Plaetze (ein Platz = ein Geraet gleichzeitig)
    #[serde(rename = "deviceId")]
    device_id: String,
    #[serde(rename = "deviceName")]
    device_name: String,
    /// Platz von einem anderen Geraet uebernehmen
    takeover: bool,
    /// Alter Key + Passwort: Server soll einen Geraeteschluessel mitschicken
    #[serde(rename = "issueDeviceKey", skip_serializing_if = "std::ops::Not::not")]
    issue_device_key: bool,
    os: &'static str,
    #[serde(rename = "appVersion")]
    app_version: &'static str,
}

#[derive(Deserialize)]
struct CredentialResponse {
    #[serde(rename = "isValid")]
    is_valid: bool,
    #[serde(rename = "userId")]
    user_id: Option<String>,
    email: Option<String>,
    error: Option<String>,
    code: Option<String>,
    /// Zu access_expired: der Zugang gehoert zu einem Business-Platz
    seat: Option<bool>,
    #[serde(rename = "deviceKey")]
    device_key: Option<String>,
    #[serde(rename = "termsAccepted")]
    terms_accepted: Option<bool>,
    #[serde(rename = "termsUpdated")]
    terms_updated: Option<bool>,
    #[serde(rename = "diagnosticsConsent")]
    diagnostics_consent: Option<bool>,
    team: Option<serde_json::Value>,
    #[serde(rename = "memberName")]
    member_name: Option<String>,
    #[serde(rename = "freeUntil")]
    free_until: Option<String>,
    // Business-Platz: Zustaende, auf die die Anmeldung gezielt reagiert
    #[serde(rename = "needsSeatPassword")]
    needs_seat_password: Option<bool>,
    #[serde(rename = "seatName")]
    seat_name: Option<String>,
    #[serde(rename = "teamName")]
    team_name: Option<String>,
    #[serde(rename = "seatInUse")]
    seat_in_use: Option<bool>,
    #[serde(rename = "deviceName")]
    device_name: Option<String>,
    #[serde(rename = "seatLocked")]
    seat_locked: Option<bool>,
}

/// Fehler, auf die die Anmeldemaske gezielt reagiert, gehen als JSON-Text
/// zurueck: {"code": "...", "message": "...", ...}. Alles andere bleibt Klartext.
fn structured_login_error(r: &CredentialResponse, message: &str) -> Option<String> {
    let v = if r.needs_seat_password == Some(true) {
        serde_json::json!({ "code": "seat_password", "message": message,
            "seatName": r.seat_name, "teamName": r.team_name })
    } else if r.seat_in_use == Some(true) {
        serde_json::json!({ "code": "seat_in_use", "message": message, "deviceName": r.device_name })
    } else if r.seat_locked == Some(true) {
        serde_json::json!({ "code": "seat_locked", "message": message })
    } else {
        return None;
    };
    Some(v.to_string())
}

/// Geraete-ID (dieselbe wie fuer KI-Verbindungen, liegt in mcp.json) und Name.
pub async fn this_device() -> (String, String) {
    tauri::async_runtime::spawn_blocking(|| {
        let id = crate::mcp::config::load_or_init(&crate::mcp::config::config_path()).device_id;
        (id, crate::mcp::relay::device_name())
    })
    .await
    .unwrap_or_else(|_| (String::new(), "FrameTrain Desktop".into()))
}

/// Ob die Geraete-ID wirklich auf der Platte steht. Ein Geraeteschluessel gilt
/// nur fuer seine ID; mit einer fluechtigen waere er nach dem Neustart wertlos.
pub async fn device_id_is_stored(device_id: &str) -> bool {
    let id = device_id.to_string();
    tauri::async_runtime::spawn_blocking(move || {
        !id.is_empty() && crate::mcp::config::read_from(&crate::mcp::config::config_path()).device_id == id
    })
    .await
    .unwrap_or(false)
}

/// Fehler mit Code fuer das Frontend (src/auth/loginErrors.ts).
pub fn coded_error(code: &str, message: &str) -> String {
    serde_json::json!({ "code": code, "message": message }).to_string()
}

/// Kein Netz, Server nicht erreichbar oder Zeitueberschreitung.
pub fn network_error(e: &reqwest::Error) -> String {
    coded_error("offline", &format!("Netzwerkfehler: {}", e))
}

pub fn retry_after(response: &reqwest::Response) -> Option<u64> {
    response.headers().get("retry-after")?.to_str().ok()?.trim().parse().ok()
}

/// Fehlercodes des Servers, auf die die App reagiert (Vertrag, Abschnitt 3).
const SERVER_CODES: [&str; 6] =
    ["invalid_key", "device_mismatch", "access_expired", "password_required", "wrong_password", "rate_limited"];

/// Antwort des Servers in Ergebnis oder Fehler uebersetzen. Bekannte Faelle
/// tragen einen Code; ohne Code (aelterer Server) bleibt es beim Klartext.
/// Nur der Code entscheidet spaeter, ob die App gespeicherte Daten loescht —
/// eine Fehlerseite oder ein 5xx darf das nie ausloesen.
fn read_validation(status: u16, retry_after: Option<u64>, text: &str) -> Result<ApiKeyValidation, String> {
    let r: CredentialResponse = match serde_json::from_str(text) {
        Ok(r) if status < 500 => r,
        _ => return Err(coded_error("server", &format!("Server antwortet mit {}", status))),
    };

    if !r.is_valid {
        let message = r.error.clone().unwrap_or_else(|| "Validierung fehlgeschlagen".to_string());
        if let Some(e) = structured_login_error(&r, &message) {
            return Err(e);
        }
        let code = r.code.as_deref().filter(|c| SERVER_CODES.contains(c))
            .or(if status == 429 { Some("rate_limited") } else { None });
        return Err(match code {
            Some(c) => serde_json::json!({ "code": c, "message": message, "retryAfter": retry_after, "seat": r.seat == Some(true) }).to_string(),
            None => message,
        });
    }

    Ok(ApiKeyValidation {
        user_id: r.user_id.ok_or_else(|| coded_error("server", "Keine User-ID in der Antwort"))?,
        email: r.email.ok_or_else(|| coded_error("server", "Keine E-Mail in der Antwort"))?,
        terms_accepted: r.terms_accepted,
        terms_updated: r.terms_updated,
        diagnostics_consent: r.diagnostics_consent,
        team: r.team.filter(|t| !t.is_null()),
        member_name: r.member_name,
        free_until: r.free_until,
        device_key: r.device_key.filter(|k| is_key_format(k)),
    })
}

fn is_key_format(key: &str) -> bool {
    key.starts_with("ft_") && key.len() >= 24
}

async fn send_validation(url: &str, body: &CredentialRequest) -> Result<ApiKeyValidation, String> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| coded_error("server", &format!("Fehler beim Erstellen des HTTP-Clients: {}", e)))?;
    let response = client.post(url).json(body).send().await.map_err(|e| network_error(&e))?;
    let status = response.status().as_u16();
    let wait = retry_after(&response);
    let text = response.text().await.map_err(|e| network_error(&e))?;
    // Die Antwort kann einen neuen Schluessel enthalten: nie ausgeben.
    println!("[Login] Anmeldung geprüft, Status {}", status);
    read_validation(status, wait, &text)
}

/// Prueft API-Key und Passwort beim Server. Ein leeres Passwort entscheidet der
/// Server: Geraeteschluessel brauchen keins, neue Business-Plaetze legen eins fest.
pub async fn validate_credentials(api_key: &str, password: &str, takeover: bool) -> Result<ApiKeyValidation, String> {
    if !is_key_format(api_key) {
        return Err("Ungültiges API-Key Format".to_string());
    }
    let (device_id, device_name) = this_device().await;
    // Alter Weg: der Server darf auf einen Geraeteschluessel umstellen (Vertrag, Abschnitt 4)
    let issue_device_key = !password.is_empty() && device_id_is_stored(&device_id).await;
    send_validation(&endpoints::validate_credentials(), &CredentialRequest {
        api_key: api_key.to_string(),
        password: password.to_string(),
        device_id,
        device_name,
        takeover,
        issue_device_key,
        os: crate::device_login::os_name(),
        app_version: env!("CARGO_PKG_VERSION"),
    }).await
}

async fn post_json(url: String, body: serde_json::Value) -> Result<serde_json::Value, String> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(15))
        .build()
        .map_err(|e| format!("Fehler beim Erstellen des HTTP-Clients: {}", e))?;
    let response = client.post(&url).json(&body).send().await
        .map_err(|e| format!("Netzwerkfehler: {}", e))?;
    let status = response.status();
    let value: serde_json::Value = response.json().await.unwrap_or(serde_json::Value::Null);
    if !status.is_success() {
        let msg = value.get("error").and_then(|e| e.as_str()).map(str::to_string)
            .unwrap_or_else(|| format!("Server antwortet mit {}", status));
        return Err(msg);
    }
    Ok(value)
}

/// Erste Anmeldung auf einem Business-Platz: eigenes Passwort festlegen.
#[tauri::command]
pub async fn team_set_seat_password(api_key: String, password: String) -> Result<(), String> {
    post_json(endpoints::team_seat_password(), serde_json::json!({ "apiKey": api_key, "password": password }))
        .await
        .map(|_| ())
}

/// Team-Seite und Lebenszeichen: Team, Mitglieder und ob der Platz auf
/// diesem Geraet noch aktiv ist ({active, reason, team}).
#[tauri::command]
pub async fn team_overview(api_key: String) -> Result<serde_json::Value, String> {
    let (device_id, _) = this_device().await;
    post_json(endpoints::team(), serde_json::json!({ "apiKey": api_key, "deviceId": device_id })).await
}

/// POST mit API-Key an einen Desktop-Endpoint; Fehler als lesbarer Text.
async fn post_with_api_key(url: String, body: serde_json::Value) -> Result<(), String> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(15))
        .build()
        .map_err(|e| format!("Fehler beim Erstellen des HTTP-Clients: {}", e))?;
    let response = client.post(&url).json(&body).send().await
        .map_err(|e| format!("Netzwerkfehler: {}", e))?;
    if !response.status().is_success() {
        return Err(format!("Server antwortet mit {}", response.status()));
    }
    Ok(())
}

/// Schreibt den Schalter "Fehler automatisch melden" ins Konto.
#[tauri::command]
pub async fn set_diagnostics_consent(api_key: String, consent: bool) -> Result<(), String> {
    post_with_api_key(
        endpoints::diagnostics_consent(),
        serde_json::json!({ "apiKey": api_key, "consent": consent }),
    ).await
}

/// Holt die Zustimmung zur aktuellen Fassung von AGB & Datenschutz nach.
#[tauri::command]
pub async fn accept_terms(api_key: String) -> Result<(), String> {
    post_with_api_key(endpoints::accept_terms(), serde_json::json!({ "apiKey": api_key })).await
}

/// Gleicht Support-Tickets mit dem Konto ab: schickt die lokal bekannten
/// (ticket_id, user_token, subject) und liefert alle Tickets des Kontos – so
/// erscheinen Anfragen aus der App auch auf der Website und umgekehrt.
#[tauri::command]
pub async fn sync_support_tickets(api_key: String, tickets: serde_json::Value) -> Result<serde_json::Value, String> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(15))
        .build()
        .map_err(|e| format!("Fehler beim Erstellen des HTTP-Clients: {}", e))?;
    let response = client
        .post(endpoints::support_tickets())
        .json(&serde_json::json!({ "apiKey": api_key, "tickets": tickets }))
        .send()
        .await
        .map_err(|e| format!("Netzwerkfehler: {}", e))?;
    if !response.status().is_success() {
        return Err(format!("Server antwortet mit {}", response.status()));
    }
    let body: serde_json::Value = response.json().await.map_err(|e| format!("Antwort unlesbar: {}", e))?;
    Ok(body.get("tickets").cloned().unwrap_or_else(|| serde_json::json!([])))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn response(json: &str) -> CredentialResponse {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn platz_fehler_gehen_als_json_an_die_anmeldung() {
        let r = response(r#"{"isValid":false,"needsSeatPassword":true,"seatName":"Anna","teamName":"Muster GmbH"}"#);
        let v: serde_json::Value = serde_json::from_str(&structured_login_error(&r, "x").unwrap()).unwrap();
        assert_eq!(v["code"], "seat_password");
        assert_eq!(v["teamName"], "Muster GmbH");

        let r = response(r#"{"isValid":false,"seatInUse":true,"deviceName":"Annas Mac"}"#);
        let v: serde_json::Value = serde_json::from_str(&structured_login_error(&r, "x").unwrap()).unwrap();
        assert_eq!(v["code"], "seat_in_use");
        assert_eq!(v["deviceName"], "Annas Mac");

        let r = response(r#"{"isValid":false,"error":"Falsches Passwort"}"#);
        assert!(structured_login_error(&r, "Falsches Passwort").is_none());
    }

    #[test]
    fn team_fehlt_bei_aelterem_server() {
        let r = response(r#"{"isValid":true,"userId":"u","email":"e"}"#);
        assert!(r.team.is_none());
        let r = response(r#"{"isValid":true,"userId":"u","email":"e","team":null}"#);
        assert!(r.team.filter(|t| !t.is_null()).is_none());
    }

    #[tokio::test]
    async fn test_api_key_format_validation() {
        let result = validate_credentials("invalid", "password123", false).await;
        assert!(result.err().unwrap().contains("Ungültiges API-Key Format"));
    }

    fn code(e: Option<String>) -> String {
        let e = e.expect("Fehler erwartet");
        serde_json::from_str::<serde_json::Value>(&e).ok()
            .and_then(|v| v["code"].as_str().map(str::to_string))
            .unwrap_or_else(|| format!("klartext:{}", e))
    }

    #[test]
    fn jeder_fehlercode_kommt_beim_frontend_an() {
        for (status, c) in [(401, "invalid_key"), (401, "device_mismatch"), (403, "access_expired"),
                            (400, "password_required"), (401, "wrong_password"), (429, "rate_limited")] {
            let body = format!(r#"{{"isValid":false,"error":"x","code":"{}"}}"#, c);
            assert_eq!(code(read_validation(status, None, &body).err()), c);
        }
        let limited = read_validation(429, Some(90), r#"{"isValid":false,"error":"x"}"#).err().unwrap();
        assert!(limited.contains("\"rate_limited\"") && limited.contains("90"));
    }

    #[test]
    fn abgelaufener_platz_ist_als_platz_erkennbar() {
        let seat = |body: &str| {
            let e = read_validation(403, None, body).err().unwrap();
            serde_json::from_str::<serde_json::Value>(&e).unwrap()["seat"].clone()
        };
        assert_eq!(seat(r#"{"isValid":false,"error":"x","code":"access_expired","seat":true}"#), true);
        assert_eq!(seat(r#"{"isValid":false,"error":"x","code":"access_expired"}"#), false);
    }

    #[test]
    fn stoerungen_gelten_nie_als_ungueltiger_schluessel() {
        // Selbst wenn eine 5xx-Antwort wie eine Absage aussieht
        assert_eq!(code(read_validation(500, None, r#"{"isValid":false,"error":"x","code":"invalid_key"}"#).err()), "server");
        assert_eq!(code(read_validation(502, None, "<html>").err()), "server");
        assert_eq!(code(read_validation(200, None, "<html>WLAN-Anmeldung</html>").err()), "server");
        assert_eq!(code(read_validation(403, None, "Forbidden").err()), "server");
        // Aelterer Server ohne Code: Klartext, also ebenfalls kein Loeschen
        assert_eq!(code(read_validation(401, None, r#"{"isValid":false,"error":"Falsches Passwort"}"#).err()), "klartext:Falsches Passwort");
    }

    #[test]
    fn platz_antworten_gehen_vor_dem_code() {
        let body = r#"{"isValid":false,"error":"x","code":"password_required","needsSeatPassword":true}"#;
        assert_eq!(code(read_validation(403, None, body).err()), "seat_password");
        let body = r#"{"isValid":false,"error":"x","seatLocked":true,"code":"invalid_key"}"#;
        assert_eq!(code(read_validation(401, None, body).err()), "seat_locked");
    }

    const NEW_KEY: &str = "ft_00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";

    #[test]
    fn geraeteschluessel_nur_wenn_der_server_einen_schickt() {
        let ok = format!(r#"{{"isValid":true,"userId":"u","email":"e","deviceKey":"{}"}}"#, NEW_KEY);
        assert_eq!(read_validation(200, None, &ok).ok().unwrap().device_key.as_deref(), Some(NEW_KEY));
        for body in [r#"{"isValid":true,"userId":"u","email":"e"}"#,
                     r#"{"isValid":true,"userId":"u","email":"e","deviceKey":null}"#,
                     r#"{"isValid":true,"userId":"u","email":"e","deviceKey":"kaputt"}"#] {
            assert!(read_validation(200, None, body).ok().unwrap().device_key.is_none());
        }
    }

    fn request(password: &str) -> CredentialRequest {
        CredentialRequest {
            api_key: NEW_KEY.into(), password: password.into(), device_id: "geraet-1".into(), device_name: "Mac".into(),
            takeover: false, issue_device_key: !password.is_empty(), os: "mac", app_version: "1.13.0",
        }
    }

    #[tokio::test]
    async fn anfrage_an_den_server() {
        let ok = r#"{"isValid":true,"userId":"u","email":"e"}"#;
        let s = crate::test_server::MockServer::start(vec![(200, ok, None), (200, ok, None)]);
        assert!(send_validation(&s.url("/v"), &request("")).await.is_ok());
        assert!(send_validation(&s.url("/v"), &request("geheim")).await.is_ok());
        let seen = s.requests();
        assert_eq!(seen[0]["password"], "");
        assert_eq!(seen[0]["deviceId"], "geraet-1");
        assert!(seen[0].get("issueDeviceKey").is_none(), "Geraeteschluessel nicht erneut anfordern");
        assert_eq!(seen[1]["issueDeviceKey"], true);
        assert_eq!(seen[1]["os"], "mac");
        assert_eq!(seen[1]["appVersion"], "1.13.0");
        assert_eq!(code(send_validation(&crate::test_server::closed_port(), &request("")).await.err()), "offline");
    }
}
