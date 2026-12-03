// applications.rs – Workflows aus eigenen Modellen ("Applications")
//
// Die Ausfuehrung selbst steckt im Frontend (appEngine.ts) und nutzt fuer
// Modelle das Hosting. Hier liegen nur:
//   * Ablage der Workflows je Konto (app_data/applications/<user>/<id>.json)
//   * Dateizugriffe fuer Stapel und Ausgaben (Ordner lesen, CSV, Kopieren)
//   * der Export als Python-Projekt (Dateien schreiben, Modelle und Laufzeit kopieren)

use crate::hosting_manager::{self, SharedHosting};
use crate::model_host;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use tauri::{Emitter, Manager};

const MAX_TEXT: u64 = 64 * 1024 * 1024;
pub const EV_EXPORT: &str = "apps-export-progress";

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

fn safe_id(id: &str) -> Result<String, String> {
    let s: String = id.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').collect();
    if s.is_empty() || s.len() > 80 { return Err("Ungueltige ID".into()); }
    Ok(s)
}

fn apps_dir(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    let user = crate::database::session_user_id()?;
    let d = app.path().app_data_dir().map_err(|e| e.to_string())?.join("applications").join(safe_id(&user)?);
    std::fs::create_dir_all(&d).map_err(|e| e.to_string())?;
    Ok(d)
}

// ============ Ablage ============

#[tauri::command]
pub fn apps_list(app: tauri::AppHandle) -> Result<Vec<serde_json::Value>, String> {
    let dir = apps_dir(&app)?;
    let mut out: Vec<serde_json::Value> = std::fs::read_dir(&dir).map_err(|e| e.to_string())?
        .flatten()
        .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("json"))
        .filter_map(|e| std::fs::read_to_string(e.path()).ok())
        .filter_map(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .filter(|v| v.get("id").and_then(|x| x.as_str()).is_some())
        .collect();
    out.sort_by_key(|v| std::cmp::Reverse(v.get("updated_at").and_then(|x| x.as_u64()).unwrap_or(0)));
    Ok(out)
}

#[tauri::command]
pub fn apps_get(app: tauri::AppHandle, id: String) -> Result<serde_json::Value, String> {
    let p = apps_dir(&app)?.join(format!("{}.json", safe_id(&id)?));
    let s = std::fs::read_to_string(&p).map_err(|_| "Application nicht gefunden".to_string())?;
    serde_json::from_str(&s).map_err(|e| e.to_string())
}

#[tauri::command]
pub fn apps_save(app: tauri::AppHandle, doc: serde_json::Value) -> Result<serde_json::Value, String> {
    let mut doc = doc;
    let id = doc.get("id").and_then(|x| x.as_str()).ok_or("id fehlt")?.to_string();
    let id = safe_id(&id)?;
    doc["updated_at"] = serde_json::json!(now_ms());
    let dir = apps_dir(&app)?;
    let tmp = dir.join(format!("{}.json.tmp", id));
    std::fs::write(&tmp, serde_json::to_vec_pretty(&doc).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, dir.join(format!("{}.json", id))).map_err(|e| e.to_string())?;
    Ok(doc)
}

#[tauri::command]
pub fn apps_delete(app: tauri::AppHandle, id: String) -> Result<(), String> {
    let p = apps_dir(&app)?.join(format!("{}.json", safe_id(&id)?));
    if p.exists() { std::fs::remove_file(p).map_err(|e| e.to_string())?; }
    Ok(())
}

// ============ Dateien fuer Stapel und Ausgaben ============

fn expand(path: &str) -> PathBuf {
    let p = path.trim();
    if let Some(rest) = p.strip_prefix("~/") {
        if let Some(home) = dirs::home_dir() { return home.join(rest); }
    }
    PathBuf::from(p)
}

fn collect_files(dir: &Path, exts: &[String], recursive: bool, out: &mut Vec<PathBuf>, cap: usize) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        if out.len() >= cap { return; }
        let p = e.path();
        let name = e.file_name().to_string_lossy().to_string();
        if name.starts_with('.') { continue; }
        if p.is_dir() {
            if recursive { collect_files(&p, exts, recursive, out, cap); }
        } else {
            let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("").to_lowercase();
            if exts.is_empty() || exts.iter().any(|x| x == &ext) { out.push(p); }
        }
    }
}

/// Dateien eines Ordners (sortiert), gefiltert nach Endung.
#[tauri::command]
pub fn apps_list_folder(path: String, extensions: Vec<String>, recursive: bool) -> Result<Vec<String>, String> {
    let dir = expand(&path);
    if !dir.is_dir() { return Err(format!("Ordner nicht gefunden: {}", path)); }
    let exts: Vec<String> = extensions.iter().map(|e| e.trim_start_matches('.').to_lowercase()).collect();
    let mut files = Vec::new();
    collect_files(&dir, &exts, recursive, &mut files, 200_000);
    let mut out: Vec<String> = files.into_iter().map(|p| p.to_string_lossy().to_string()).collect();
    out.sort();
    Ok(out)
}

#[tauri::command]
pub fn apps_read_text(path: String) -> Result<String, String> {
    let p = expand(&path);
    let meta = std::fs::metadata(&p).map_err(|_| format!("Datei nicht gefunden: {}", path))?;
    if meta.len() > MAX_TEXT { return Err("Datei ist groesser als 64 MB".into()); }
    let bytes = std::fs::read(&p).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&bytes).to_string())
}

/// Schreibt Text; mit `append` wird angehaengt und `header` nur in eine neue
/// oder leere Datei geschrieben (CSV-Kopfzeile).
#[tauri::command]
pub fn apps_write_text(path: String, content: String, append: bool, header: Option<String>) -> Result<(), String> {
    use std::io::Write;
    let p = expand(&path);
    if let Some(parent) = p.parent() { if !parent.as_os_str().is_empty() { std::fs::create_dir_all(parent).map_err(|e| e.to_string())?; } }
    if !append {
        return std::fs::write(&p, content).map_err(|e| e.to_string());
    }
    let fresh = std::fs::metadata(&p).map(|m| m.len() == 0).unwrap_or(true);
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&p).map_err(|e| e.to_string())?;
    if fresh {
        if let Some(h) = header { f.write_all(h.as_bytes()).map_err(|e| e.to_string())?; }
    }
    f.write_all(content.as_bytes()).map_err(|e| e.to_string())
}

/// Ordnername aus einem Label (wie safeFolderName im Frontend und in ft_app.py).
pub fn safe_folder(label: &str) -> String {
    let s: String = label.chars().map(|c| if "\\/:*?\"<>|".contains(c) || (c as u32) < 0x20 { '_' } else { c }).collect();
    let s = s.trim().trim_start_matches('.').trim();
    let s: String = s.chars().take(80).collect();
    let s = s.trim().to_string();
    if s.is_empty() { "unlabeled".into() } else { s }
}

/// Kopiert eine Datei nach folder/<label>/, ohne etwas zu ueberschreiben.
#[tauri::command]
pub fn apps_copy_file(src: String, folder: String, sub: String) -> Result<String, String> {
    let src = expand(&src);
    if !src.is_file() { return Err(format!("Datei nicht gefunden: {}", src.display())); }
    let dir = expand(&folder).join(safe_folder(&sub));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let name = src.file_name().ok_or("Dateiname fehlt")?.to_string_lossy().to_string();
    let stem = src.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| name.clone());
    let ext = src.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
    let mut dest = dir.join(&name);
    let mut n = 2;
    while dest.exists() {
        dest = dir.join(format!("{}_{}{}", stem, n, ext));
        n += 1;
    }
    std::fs::copy(&src, &dest).map_err(|e| e.to_string())?;
    Ok(dest.to_string_lossy().to_string())
}

// ============ Ausschneiden ============

/// Ein Rechteck aus einer Objekterkennung. `normalized`: Werte 0..1 statt Pixel.
#[derive(Debug, Clone, Deserialize)]
pub struct CropRect {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
    #[serde(default)]
    pub normalized: bool,
    #[serde(default)]
    pub label: String,
}

/// Pixel-Rechteck im Bild, um `pad` (Anteil der Kantenlaenge) vergroessert, auf das Bild begrenzt.
pub fn crop_bounds(r: &CropRect, w: u32, h: u32, pad: f64) -> Option<(u32, u32, u32, u32)> {
    let (sx, sy) = if r.normalized { (w as f64, h as f64) } else { (1.0, 1.0) };
    let (mut x1, mut y1, mut x2, mut y2) = (r.x1.min(r.x2) * sx, r.y1.min(r.y2) * sy, r.x1.max(r.x2) * sx, r.y1.max(r.y2) * sy);
    let pad = pad.clamp(0.0, 1.0);
    let (px, py) = ((x2 - x1) * pad, (y2 - y1) * pad);
    x1 = (x1 - px).max(0.0);
    y1 = (y1 - py).max(0.0);
    x2 = (x2 + px).min(w as f64);
    y2 = (y2 + py).min(h as f64);
    let (cw, ch) = ((x2 - x1).round() as u32, (y2 - y1).round() as u32);
    if cw < 2 || ch < 2 { return None; }
    Some((x1.round() as u32, y1.round() as u32, cw.min(w - x1.round() as u32), ch.min(h - y1.round() as u32)))
}

fn crop_blocking(app: &tauri::AppHandle, src: &Path, rects: &[CropRect], folder: &str, pad: f64) -> Result<Vec<Option<String>>, String> {
    let img = image::open(src).map_err(|e| format!("Bild nicht lesbar ({}): {}", src.display(), e))?;
    let dir = if folder.trim().is_empty() {
        app.path().app_cache_dir().map_err(|e| e.to_string())?.join("apps-crops")
    } else {
        expand(folder)
    };
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let stem = src.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "bild".into());
    let (w, h) = (img.width(), img.height());
    let mut out = Vec::with_capacity(rects.len());
    for (i, r) in rects.iter().enumerate() {
        let Some((x, y, cw, ch)) = crop_bounds(r, w, h, pad) else { out.push(None); continue; };
        let part = img.crop_imm(x, y, cw, ch).to_rgb8();
        let label = if r.label.trim().is_empty() { String::new() } else { format!("_{}", safe_folder(&r.label).replace(' ', "_")) };
        let mut dest = dir.join(format!("{}_{}{}.jpg", stem, i + 1, label));
        let mut n = 2;
        while dest.exists() {
            dest = dir.join(format!("{}_{}{}_{}.jpg", stem, i + 1, label, n));
            n += 1;
        }
        part.save_with_format(&dest, image::ImageFormat::Jpeg).map_err(|e| e.to_string())?;
        out.push(Some(dest.to_string_lossy().to_string()));
    }
    Ok(out)
}

/// Schneidet Treffer als eigene JPEG-Dateien aus. Leerer Ordner: Zwischenablage
/// im Cache der App. Liefert je Rechteck den Pfad oder null (zu klein).
#[tauri::command]
pub async fn apps_crop_image(app: tauri::AppHandle, src: String, rects: Vec<CropRect>, folder: String, padding: f64) -> Result<Vec<Option<String>>, String> {
    let src = expand(&src);
    if !src.is_file() { return Err(format!("Datei nicht gefunden: {}", src.display())); }
    tauri::async_runtime::spawn_blocking(move || crop_blocking(&app, &src, &rects, &folder, padding))
        .await
        .map_err(|e| e.to_string())?
}

/// Modell fuer einen Lauf ins Hosting aufnehmen (ohne gleich zu laden).
#[tauri::command]
pub fn apps_ensure_hosted(
    app: tauri::AppHandle,
    state: tauri::State<'_, SharedHosting>,
    version_id: String,
    model_id: String,
    name: String,
) -> Result<bool, String> {
    hosting_manager::register(&app, &state, &version_id, &model_id, &name)
}

// ============ Export ============

#[derive(Debug, Deserialize)]
pub struct ExportFile { pub path: String, pub content: String }

#[derive(Debug, Deserialize)]
pub struct ExportModel { pub key: String, pub version_id: String, pub model_id: String, pub name: String }

#[derive(Debug, Serialize)]
pub struct ModelEstimate { pub version_id: String, pub server: String, pub bytes: u64, pub error: Option<String> }

#[derive(Debug, Serialize)]
pub struct ExportResult { pub dir: String, pub bytes: u64, pub models: Vec<ModelEstimate>, pub api_url: Option<String> }

/// Ordner, die beim Kopieren eines Modells nicht gebraucht werden
fn skip_dir(name: &str) -> bool {
    name.starts_with("checkpoint-") || matches!(name, "__pycache__" | ".git" | "runs" | "logs" | ".ipynb_checkpoints" | "wandb")
}

fn tree_size(p: &Path) -> u64 {
    if p.is_file() { return p.metadata().map(|m| m.len()).unwrap_or(0); }
    let Ok(rd) = std::fs::read_dir(p) else { return 0 };
    rd.flatten().map(|e| {
        let name = e.file_name().to_string_lossy().to_string();
        let path = e.path();
        if path.is_dir() && skip_dir(&name) { 0 } else { tree_size(&path) }
    }).sum()
}

fn server_kind(m: &model_host::ResolvedModel) -> &'static str {
    if m.is_yolo { "yolo" } else if m.is_canvas { "canvas" } else { "hf" }
}

/// Kopiert einen Ordner; `on_bytes` bekommt die kopierten Bytes je Datei.
fn copy_tree(src: &Path, dst: &Path, skip_tests: bool, on_bytes: &mut dyn FnMut(u64)) -> Result<(), String> {
    std::fs::create_dir_all(dst).map_err(|e| format!("{}: {}", dst.display(), e))?;
    for e in std::fs::read_dir(src).map_err(|e| format!("{}: {}", src.display(), e))?.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if name == ".DS_Store" { continue; }
        let path = e.path();
        if path.is_dir() {
            if skip_dir(&name) { continue; }
            copy_tree(&path, &dst.join(&name), skip_tests, on_bytes)?;
        } else {
            if skip_tests && name.starts_with("test_") && name.ends_with(".py") { continue; }
            let n = std::fs::copy(&path, dst.join(&name)).map_err(|e| format!("{}: {}", path.display(), e))?;
            on_bytes(n);
        }
    }
    Ok(())
}

fn python_runtime_dir(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    let server = model_host::get_model_server_path(app)?;
    server.parent().and_then(|p| p.parent()).map(|p| p.to_path_buf()).ok_or_else(|| "Python-Laufzeit nicht gefunden".into())
}

/// Groesse und Servertyp der Modelle (fuer den Export-Dialog).
#[tauri::command]
pub fn apps_export_estimate(app: tauri::AppHandle, version_ids: Vec<String>) -> Vec<ModelEstimate> {
    version_ids.into_iter().map(|v| match model_host::resolve_model(&app, &v) {
        Ok(m) => ModelEstimate { server: server_kind(&m).into(), bytes: tree_size(Path::new(&m.model_path)), version_id: v, error: None },
        Err(e) => ModelEstimate { version_id: v, server: String::new(), bytes: 0, error: Some(e) },
    }).collect()
}

fn write_files(dir: &Path, files: &[ExportFile]) -> Result<(), String> {
    for f in files {
        let rel = Path::new(&f.path);
        if rel.is_absolute() || rel.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
            return Err(format!("Ungueltiger Pfad: {}", f.path));
        }
        let p = dir.join(rel);
        if let Some(parent) = p.parent() { std::fs::create_dir_all(parent).map_err(|e| e.to_string())?; }
        std::fs::write(&p, &f.content).map_err(|e| format!("{}: {}", p.display(), e))?;
    }
    Ok(())
}

fn export_blocking(
    app: &tauri::AppHandle,
    hosting: &SharedHosting,
    dest: PathBuf,
    files: Vec<ExportFile>,
    models: Vec<ExportModel>,
    mode: String,
) -> Result<ExportResult, String> {
    let emit = |step: &str, done: u64, total: u64| {
        let _ = app.emit(EV_EXPORT, serde_json::json!({ "step": step, "done": done, "total": total }));
    };
    if dest.exists() && std::fs::read_dir(&dest).map(|mut r| r.next().is_some()).unwrap_or(false) {
        return Err(format!("Der Ordner {} ist nicht leer.", dest.display()));
    }
    std::fs::create_dir_all(&dest).map_err(|e| e.to_string())?;
    write_files(&dest, &files)?;

    let local = mode == "local";
    let mut resolved = Vec::new();
    for m in &models {
        let r = model_host::resolve_model(app, &m.version_id).map_err(|e| format!("{}: {}", m.name, e))?;
        resolved.push((m, r));
    }

    let mut specs = serde_json::Map::new();
    let mut estimates = Vec::new();
    let total: u64 = if local {
        resolved.iter().map(|(_, r)| tree_size(Path::new(&r.model_path))).sum::<u64>() + 4 * 1024 * 1024
    } else { 0 };
    let mut done: u64 = 0;

    for (m, r) in &resolved {
        let server = server_kind(r);
        let mut spec = serde_json::json!({
            "name": m.name, "version_id": m.version_id, "model_id": m.model_id, "server": server,
        });
        let bytes = tree_size(Path::new(&r.model_path));
        if local {
            let rel = format!("models/{}", m.key);
            emit(&format!("model:{}", m.name), done, total);
            copy_tree(Path::new(&r.model_path), &dest.join(&rel), false, &mut |n| {
                done += n;
                if done % (32 * 1024 * 1024) < n { emit(&format!("model:{}", m.name), done, total); }
            })?;
            spec["dir"] = serde_json::json!(rel);
        }
        specs.insert(m.key.clone(), spec);
        estimates.push(ModelEstimate { version_id: m.version_id.clone(), server: server.into(), bytes, error: None });
    }
    std::fs::write(dest.join("models.json"), serde_json::to_vec_pretty(&serde_json::Value::Object(specs)).unwrap())
        .map_err(|e| e.to_string())?;

    let mut api_url = None;
    if local {
        emit("runtime", done, total);
        let rt = python_runtime_dir(app)?;
        for sub in ["test_engine", "ft_data", "train_engine", "synapse", "neuron_engine"] {
            let src = rt.join(sub);
            if src.is_dir() {
                copy_tree(&src, &dest.join("runtime").join(sub), true, &mut |n| { done += n; })?;
            }
        }
    } else {
        // Modelle in die Hosting-Liste (geladen wird bei der ersten Anfrage), Token daneben.
        for (m, _) in &resolved {
            hosting_manager::register(app, hosting, &m.version_id, &m.model_id, &m.name)?;
        }
        let s = hosting.settings.lock().unwrap().clone();
        api_url = Some(format!("http://127.0.0.1:{}/v1", s.api_port));
        std::fs::write(dest.join(".frametrain_token"), format!("{}\n", s.api_token)).map_err(|e| e.to_string())?;
    }
    emit("done", total, total);
    Ok(ExportResult { dir: dest.to_string_lossy().to_string(), bytes: done, models: estimates, api_url })
}

#[tauri::command]
pub async fn apps_export(
    app: tauri::AppHandle,
    state: tauri::State<'_, SharedHosting>,
    dest: String,
    files: Vec<ExportFile>,
    models: Vec<ExportModel>,
    mode: String,
) -> Result<ExportResult, String> {
    let hosting = state.inner().clone();
    let dest = expand(&dest);
    tauri::async_runtime::spawn_blocking(move || {
        let r = export_blocking(&app, &hosting, dest.clone(), files, models, mode);
        if r.is_err() {
            // Halbfertigen Export nicht liegen lassen – aber nur, was wir selbst angelegt haben.
            if dest.join("app.py").is_file() && dest.join("ft_app.py").is_file() {
                let _ = std::fs::remove_dir_all(&dest);
            }
        }
        r
    })
    .await
    .map_err(|e| e.to_string())?
}

/// API-Stand fuer den Export-Dialog: an, Port, Adresse.
#[tauri::command]
pub fn apps_api_info(app: tauri::AppHandle, state: tauri::State<'_, SharedHosting>) -> serde_json::Value {
    let s = state.settings.lock().unwrap().clone();
    let st = crate::hosting_api::status(&app);
    serde_json::json!({ "enabled": s.api_enabled, "port": s.api_port, "url": format!("http://127.0.0.1:{}/v1", s.api_port), "running": st["running"] })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ausschnitt_wird_begrenzt_und_vergroessert() {
        let r = CropRect { x1: 10.0, y1: 20.0, x2: 60.0, y2: 70.0, normalized: false, label: String::new() };
        assert_eq!(crop_bounds(&r, 100, 100, 0.0), Some((10, 20, 50, 50)));
        assert_eq!(crop_bounds(&r, 100, 100, 0.1), Some((5, 15, 60, 60)));
        let n = CropRect { x1: 0.5, y1: 0.5, x2: 1.2, y2: 1.0, normalized: true, label: String::new() };
        assert_eq!(crop_bounds(&n, 200, 100, 0.0), Some((100, 50, 100, 50)));
        let tiny = CropRect { x1: 5.0, y1: 5.0, x2: 5.5, y2: 9.0, normalized: false, label: String::new() };
        assert_eq!(crop_bounds(&tiny, 100, 100, 0.0), None);
    }

    #[test]
    fn ordnernamen_ohne_pfadzeichen() {
        assert_eq!(safe_folder("a/b:c"), "a_b_c");
        assert_eq!(safe_folder("  ..geheim "), "geheim");
        assert_eq!(safe_folder(""), "unlabeled");
    }

    #[test]
    fn export_pfade_bleiben_im_ordner() {
        let dir = std::env::temp_dir().join(format!("ftapps_{}", now_ms()));
        std::fs::create_dir_all(&dir).unwrap();
        let bad = vec![ExportFile { path: "../x.py".into(), content: String::new() }];
        assert!(write_files(&dir, &bad).is_err());
        let ok = vec![ExportFile { path: "app.py".into(), content: "print(1)".into() }];
        assert!(write_files(&dir, &ok).is_ok());
        assert_eq!(std::fs::read_to_string(dir.join("app.py")).unwrap(), "print(1)");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn kopieren_ueberschreibt_nicht() {
        let dir = std::env::temp_dir().join(format!("ftapps_cp_{}", now_ms()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("bild.jpg");
        std::fs::write(&src, b"x").unwrap();
        let out = dir.join("out");
        let a = apps_copy_file(src.to_string_lossy().into(), out.to_string_lossy().into(), "Katze".into()).unwrap();
        let b = apps_copy_file(src.to_string_lossy().into(), out.to_string_lossy().into(), "Katze".into()).unwrap();
        assert!(a.ends_with("Katze/bild.jpg"));
        assert!(b.ends_with("Katze/bild_2.jpg"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn csv_kopf_nur_in_neue_datei() {
        let p = std::env::temp_dir().join(format!("ftapps_{}.csv", now_ms()));
        let ps = p.to_string_lossy().to_string();
        apps_write_text(ps.clone(), "1\n".into(), true, Some("h\n".into())).unwrap();
        apps_write_text(ps.clone(), "2\n".into(), true, Some("h\n".into())).unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "h\n1\n2\n");
        let _ = std::fs::remove_file(&p);
    }
}
