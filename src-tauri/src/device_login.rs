// device_login.rs
//
// Anmeldung ueber den Browser. Vertrag mit der Website:
// website/docs/desktop-login-contract.md
//
// Ablauf: `browser_login_start` holt einen Code und oeffnet die Website,
// `browser_login_wait` fragt nach, bis dort bestaetigt, abgelehnt oder die Zeit
// abgelaufen ist, `browser_login_cancel` bricht ab.
//
// Der deviceCode ist geheim: Wer ihn kennt, holt sich nach der Bestaetigung den
// Schluessel ab. Er bleibt deshalb hier im Speicher — kein Log, keine URL, und
// das Frontend bekommt nur den sichtbaren userCode.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use reqwest::Url;
use serde::Serialize;
use serde_json::{json, Value};

use crate::api_config::{endpoints, get_api_base_url};
use crate::auth::{coded_error, network_error, retry_after};

/// Laufende Anmeldung. Bewusst ohne Debug, damit sie nicht in ein Log geraet.
struct Pending {
    device_code: String,
    url: Url,
    deadline: Instant,
    interval: Duration,
}

/// Nummer der Anmeldung und ihr Zustand. Jeder Neustart, Abbruch und Abschluss
/// erhoeht die Nummer; eine aeltere Abfrage merkt daran, dass sie aufhoeren muss.
struct Flow {
    id: u64,
    pending: Option<Arc<Pending>>,
}

static FLOW: Mutex<Flow> = Mutex::new(Flow { id: 0, pending: None });

fn flow<R>(f: impl FnOnce(&mut Flow) -> R) -> R {
    f(&mut FLOW.lock().unwrap_or_else(|e| e.into_inner()))
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BrowserLogin {
    pub id: u64,
    pub user_code: String,
    /// Enthaelt nur den sichtbaren Code; zum Kopieren, falls kein Browser aufgeht.
    pub verification_url: String,
    pub opened: bool,
}

#[derive(Debug, PartialEq)]
enum Outcome {
    Approved(String),
    Denied,
    Expired,
    Cancelled,
}

#[derive(Debug, PartialEq)]
enum Poll {
    /// Weiter fragen; mit Wartezeit, wenn der Server eine nennt.
    Again(Option<u64>),
    Done(Outcome),
}

/// Nur Seiten der eigenen Website oeffnen: gleiches Schema, gleicher Host und
/// Port wie die API, keine Zugangsdaten in der Adresse.
fn checked_url(raw: &str, api_base: &str) -> Option<Url> {
    let url = Url::parse(raw).ok()?;
    let base = Url::parse(api_base).ok()?;
    let web = matches!(url.scheme(), "https" | "http");
    let plain = url.username().is_empty() && url.password().is_none();
    (web && plain && url.origin() == base.origin()).then_some(url)
}

/// `new=1`: die Website oeffnet die Registrierung statt der Anmeldung und fuehrt
/// danach zur Bestaetigung zurueck.
fn for_new_account(mut url: Url) -> Url {
    url.query_pairs_mut().append_pair("new", "1");
    url
}

pub fn os_name() -> &'static str {
    match std::env::consts::OS {
        "macos" => "mac",
        "windows" => "windows",
        _ => "linux",
    }
}

fn http() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .map_err(|e| coded_error("server", &format!("HTTP-Client: {}", e)))
}

/// Holt einen Code. Fehler gehen als {"code": ...} ans Frontend.
async fn request_code(url: &str, api_base: &str, body: &Value) -> Result<(String, Pending), String> {
    let started = Instant::now();
    let response = http()?.post(url).json(body).send().await.map_err(|e| network_error(&e))?;
    let status = response.status();
    let wait = retry_after(&response);
    let v: Value = response.json().await.unwrap_or(Value::Null);
    if status.as_u16() == 429 {
        return Err(json!({ "code": "rate_limited", "message": "Zu viele Versuche", "retryAfter": wait }).to_string());
    }
    if !status.is_success() {
        return Err(coded_error("server", &format!("Server antwortet mit {}", status)));
    }
    let text = |k: &str| v.get(k).and_then(Value::as_str).filter(|s| !s.is_empty());
    let number = |k: &str, default: u64| v.get(k).and_then(Value::as_u64).unwrap_or(default);
    let (Some(device_code), Some(user_code), Some(raw_url)) =
        (text("deviceCode"), text("userCode"), text("verificationUrl")) else {
        return Err(coded_error("server", "Unvollständige Antwort vom Server"));
    };
    let Some(url) = checked_url(raw_url, api_base) else {
        return Err(coded_error("bad_url", "Die Anmeldeseite gehört nicht zu FrameTrain"));
    };
    Ok((user_code.to_string(), Pending {
        device_code: device_code.to_string(),
        url,
        deadline: started + Duration::from_secs(number("expiresIn", 900).min(3600)),
        interval: Duration::from_secs(number("interval", 3).clamp(1, 60)),
    }))
}

fn read_poll(status: u16, wait: Option<u64>, v: &Value) -> Poll {
    if status != 200 {
        return Poll::Again(wait);
    }
    match v.get("status").and_then(Value::as_str) {
        Some("approved") => match v.get("apiKey").and_then(Value::as_str) {
            Some(k) if k.starts_with("ft_") => Poll::Done(Outcome::Approved(k.to_string())),
            // Der Schluessel kommt nur einmal; ohne ihn hilft nur ein Neustart.
            _ => Poll::Done(Outcome::Expired),
        },
        Some("denied") => Poll::Done(Outcome::Denied),
        Some("expired") => Poll::Done(Outcome::Expired),
        // "pending", aber auch die Seite eines Hotel-WLANs: weiter fragen
        _ => Poll::Again(None),
    }
}

/// Fragt nach, bis es ein Ergebnis gibt. Netzwerkfehler und 5xx beenden das
/// Warten nicht, erst der Ablauf des Codes.
async fn poll_until_done(url: &str, p: &Pending, cancelled: impl Fn() -> bool) -> Outcome {
    let Ok(client) = http() else { return Outcome::Expired };
    let mut wait = p.interval;
    loop {
        let next = Instant::now() + wait;
        while Instant::now() < next {
            if cancelled() { return Outcome::Cancelled; }
            if Instant::now() >= p.deadline { return Outcome::Expired; }
            tokio::time::sleep(Duration::from_millis(100).min(next.saturating_duration_since(Instant::now()))).await;
        }
        if cancelled() { return Outcome::Cancelled; }
        if Instant::now() >= p.deadline { return Outcome::Expired; }
        let step = match client.post(url).json(&json!({ "deviceCode": p.device_code })).send().await {
            Ok(r) => {
                let (status, after) = (r.status().as_u16(), retry_after(&r));
                read_poll(status, after, &r.json().await.unwrap_or(Value::Null))
            }
            Err(_) => Poll::Again(None),
        };
        match step {
            Poll::Done(outcome) => return outcome,
            Poll::Again(after) => wait = after.map(Duration::from_secs).unwrap_or(p.interval).max(p.interval),
        }
    }
}

/// Meldet einen Geraeteschluessel beim Server ab. Fehler sind hier egal: lokal
/// ist er schon weg, und im Dashboard laesst er sich trennen.
async fn send_logout(url: &str, api_key: &str, device_id: &str) {
    if let Ok(client) = http() {
        let _ = client.post(url).json(&json!({ "apiKey": api_key, "deviceId": device_id })).send().await;
    }
}

pub async fn logout_device(api_key: String) {
    let (device_id, _) = crate::auth::this_device().await;
    send_logout(&endpoints::login_logout(), &api_key, &device_id).await;
}

fn open_browser(app: &tauri::AppHandle, url: &Url) -> bool {
    use tauri_plugin_shell::ShellExt;
    #[allow(deprecated)]
    app.shell().open(url.as_str(), None).is_ok()
}

// ============ Commands ============

#[tauri::command]
pub async fn browser_login_start(app: tauri::AppHandle, locale: String, new_account: Option<bool>) -> Result<BrowserLogin, String> {
    let id = flow(|f| { f.id += 1; f.pending = None; f.id });
    let (device_id, device_name) = crate::auth::this_device().await;
    // Der Schluessel gilt nur fuer diese ID. Laesst sie sich nicht speichern,
    // waere die App nach dem naechsten Start wieder abgemeldet.
    if !crate::auth::device_id_is_stored(&device_id).await {
        return Err(coded_error("storage", "Die Gerätekennung ließ sich nicht speichern"));
    }
    let body = json!({
        "deviceId": device_id,
        "deviceName": device_name,
        "os": os_name(),
        "appVersion": env!("CARGO_PKG_VERSION"),
        "locale": if locale == "de" { "de" } else { "en" },
    });
    let (user_code, mut pending) = request_code(&endpoints::login_start(), get_api_base_url(), &body).await?;
    if new_account.unwrap_or(false) {
        pending.url = for_new_account(pending.url);
    }
    let url = pending.url.clone();
    let current = flow(|f| {
        if f.id != id { return false; }
        f.pending = Some(Arc::new(pending));
        true
    });
    if !current {
        return Err(coded_error("cancelled", "Abgebrochen"));
    }
    let opened = open_browser(&app, &url);
    Ok(BrowserLogin { id, user_code, verification_url: url.to_string(), opened })
}

#[tauri::command]
pub fn browser_login_reopen(app: tauri::AppHandle) -> bool {
    flow(|f| f.pending.clone()).map(|p| open_browser(&app, &p.url)).unwrap_or(false)
}

/// true = es wurde abgebrochen; false = es lief nichts mehr (z. B. gerade bestaetigt).
#[tauri::command]
pub fn browser_login_cancel() -> bool {
    flow(|f| {
        f.id += 1;
        f.pending.take().is_some()
    })
}

/// Wartet auf das Ergebnis: {"status": "approved" | "denied" | "expired" | "cancelled"}.
/// Bei "approved" ist der Schluessel schon gespeichert, bevor die App ihn prueft:
/// der Server gibt ihn nur einmal heraus.
#[tauri::command]
pub async fn browser_login_wait(app: tauri::AppHandle, id: u64) -> Result<Value, String> {
    let Some(pending) = flow(|f| if f.id == id { f.pending.clone() } else { None }) else {
        return Ok(json!({ "status": "cancelled" }));
    };
    let outcome = poll_until_done(&endpoints::login_poll(), &pending, || flow(|f| f.id != id)).await;
    // Ab hier kommt ein Abbruch zu spaet (oder er war schneller).
    let ours = flow(|f| {
        if f.id != id { return false; }
        f.pending = None;
        true
    });
    match outcome {
        Outcome::Approved(key) if ours => {
            let (app2, key2) = (app.clone(), key.clone());
            let saved = tauri::async_runtime::spawn_blocking(move || crate::store_login(&app2, &key2, ""))
                .await
                .unwrap_or_else(|e| Err(e.to_string()));
            if let Err(e) = saved {
                // Anmelden geht trotzdem, sie gilt dann nur fuer diese Sitzung.
                eprintln!("[Login] Anmeldung nicht gespeichert: {}", e);
            }
            crate::hosting_desktop::show_main(&app, None);
            Ok(json!({ "status": "approved", "apiKey": key }))
        }
        Outcome::Approved(key) => {
            // Abgebrochen, waehrend die Bestaetigung unterwegs war
            logout_device(key).await;
            Ok(json!({ "status": "cancelled" }))
        }
        _ if !ours => Ok(json!({ "status": "cancelled" })),
        Outcome::Denied => Ok(json!({ "status": "denied" })),
        Outcome::Expired => Ok(json!({ "status": "expired" })),
        Outcome::Cancelled => Ok(json!({ "status": "cancelled" })),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_server::{closed_port, MockServer};
    use std::sync::atomic::{AtomicBool, Ordering};

    const KEY: &str = "ft_00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";

    fn pending(seconds: u64) -> Pending {
        Pending {
            device_code: "ftdc_geheim".into(),
            url: Url::parse("http://localhost/x").unwrap(),
            deadline: Instant::now() + Duration::from_secs(seconds),
            interval: Duration::from_millis(20),
        }
    }

    fn start_answer(base: &str) -> String {
        json!({ "deviceCode": "ftdc_geheim", "userCode": "BCDF-GHJK",
            "verificationUrl": format!("{}/de/connect?code=BCDF-GHJK", base), "expiresIn": 900, "interval": 3 }).to_string()
    }

    #[test]
    fn oeffnet_nur_die_eigene_website() {
        let base = "https://frame-train.com/api";
        assert!(checked_url("https://frame-train.com/de/connect?code=BCDF-GHJK", base).is_some());
        for bad in [
            "http://frame-train.com/de/connect",
            "https://frame-train.com.evil.test/connect",
            "https://frame-train.com@evil.test/connect",
            "https://user:pw@frame-train.com/connect",
            "https://frame-train.com:8443/connect",
            "https://www.frame-train.com/connect",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "quatsch",
        ] {
            assert!(checked_url(bad, base).is_none(), "{}", bad);
        }
        assert!(checked_url("http://localhost:3000/de/connect", "http://localhost:3000/api").is_some());
        assert!(checked_url("http://localhost:3001/de/connect", "http://localhost:3000/api").is_none());
    }

    #[test]
    fn neues_konto_haengt_new_an_und_behaelt_den_code() {
        let url = for_new_account(Url::parse("https://frame-train.com/de/connect?code=BCDF-GHJK").unwrap());
        assert_eq!(url.as_str(), "https://frame-train.com/de/connect?code=BCDF-GHJK&new=1");
    }

    #[tokio::test]
    async fn start_liefert_code_und_geprueft_adresse() {
        let s = MockServer::start(vec![]);
        s.push(200, &start_answer(&s.base));
        let (code, p) = request_code(&s.url("/start"), &s.base, &json!({ "deviceId": "geraet-1234" })).await.ok().unwrap();
        assert_eq!(code, "BCDF-GHJK");
        assert_eq!(p.device_code, "ftdc_geheim");
        assert_eq!(p.interval, Duration::from_secs(3));
        assert_eq!(s.requests()[0]["deviceId"], "geraet-1234");
        assert!(!p.url.as_str().contains("ftdc_"));
    }

    #[tokio::test]
    async fn start_meldet_jeden_fehler_mit_code() {
        let code = |e: Option<String>| serde_json::from_str::<Value>(&e.unwrap()).unwrap();
        let s = MockServer::start(vec![(429, r#"{"error":"x","code":"rate_limited"}"#, Some(42)), (503, "kaputt", None), (200, "{}", None)]);
        s.push(200, &start_answer("https://evil.test"));
        let go = || async { request_code(&s.url("/start"), &s.base, &json!({})).await.err() };
        let limited = code(go().await);
        assert_eq!((&limited["code"], &limited["retryAfter"]), (&json!("rate_limited"), &json!(42)));
        assert_eq!(code(go().await)["code"], "server");
        assert_eq!(code(go().await)["code"], "server");
        let fremd = go().await.unwrap();
        assert!(!fremd.contains("ftdc_"), "deviceCode darf in keiner Meldung stehen");
        assert_eq!(code(Some(fremd))["code"], "bad_url");
        let offline = request_code(&closed_port(), &s.base, &json!({})).await.err();
        assert_eq!(code(offline)["code"], "offline");
    }

    #[tokio::test]
    async fn wartet_ueber_stoerungen_hinweg_bis_zur_bestaetigung() {
        let ok = json!({ "status": "approved", "apiKey": KEY, "userId": "u", "email": "e" }).to_string();
        let s = MockServer::start(vec![(200, r#"{"status":"pending"}"#, None), (500, "", None), (200, "<html>WLAN</html>", None), (200, &ok, None)]);
        assert_eq!(poll_until_done(&s.url("/poll"), &pending(20), || false).await, Outcome::Approved(KEY.into()));
        assert_eq!(s.requests().len(), 4);
        assert!(s.requests().iter().all(|r| r["deviceCode"] == "ftdc_geheim"));
    }

    #[tokio::test]
    async fn abgelehnt_und_abgelaufen_beenden_das_warten() {
        for (answer, want) in [
            (r#"{"status":"denied"}"#, Outcome::Denied),
            (r#"{"status":"expired"}"#, Outcome::Expired),
            (r#"{"status":"approved"}"#, Outcome::Expired),
        ] {
            let s = MockServer::start(vec![(200, answer, None)]);
            assert_eq!(poll_until_done(&s.url("/poll"), &pending(20), || false).await, want);
            tokio::time::sleep(Duration::from_millis(80)).await;
            assert_eq!(s.requests().len(), 1, "danach darf niemand mehr fragen");
        }
    }

    #[tokio::test]
    async fn ohne_netz_endet_das_warten_mit_dem_code() {
        let mut p = pending(0);
        p.deadline = Instant::now() + Duration::from_millis(300);
        assert_eq!(poll_until_done(&closed_port(), &p, || false).await, Outcome::Expired);
    }

    #[tokio::test]
    async fn abbruch_stoppt_die_abfragen() {
        let s = MockServer::start(vec![]);
        let stop = Arc::new(AtomicBool::new(false));
        let (stop2, url) = (stop.clone(), s.url("/poll"));
        let waiting = tokio::spawn(async move { poll_until_done(&url, &pending(20), || stop2.load(Ordering::SeqCst)).await });
        for _ in 0..200 {
            if !s.requests().is_empty() { break; }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        stop.store(true, Ordering::SeqCst);
        assert_eq!(waiting.await.unwrap(), Outcome::Cancelled);
        let asked = s.requests().len();
        assert!(asked > 0);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(s.requests().len(), asked);
    }

    #[tokio::test]
    async fn abmelden_schickt_schluessel_und_geraet_und_schluckt_fehler() {
        let s = MockServer::start(vec![(500, "", None)]);
        send_logout(&s.url("/logout"), KEY, "geraet-1").await;
        assert_eq!(s.requests(), vec![json!({ "apiKey": KEY, "deviceId": "geraet-1" })]);
        send_logout(&closed_port(), KEY, "geraet-1").await;
    }
}
