// plugin_commands.rs
// Verwaltet First-Launch-Check, Python-Dependency-Installation und YOLO-Inferenz.

use serde::{Deserialize, Serialize};
use crate::command_ext::NoWindow;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::io::{BufRead, BufReader};
use std::time::{Instant, Duration};
use tauri::{AppHandle, Window};
use tauri::Emitter;

// ══════════════════════════════════════════════════════════════════
// PRE-FLIGHT TYPEN
// ══════════════════════════════════════════════════════════════════

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct PreFlightCheck {
    pub ok: bool,
    pub python_found: bool,
    pub python_version: Option<String>,
    pub python_version_ok: bool,   // siehe python_env::MIN_SUPPORTED
    /// pip nutzbar — direkt oder ueber die eigene Umgebung (venv + ensurepip)
    pub pip_found: bool,
    pub free_gb: f64,
    pub free_gb_ok: bool,          // >= 6 GB
    pub gpu_info: GpuInfo,
    pub platform: String,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct GpuInfo {
    pub has_nvidia_gpu: bool,
    pub cuda_available: bool,
    pub cuda_version: Option<String>,
    pub gpu_name: Option<String>,
    pub recommended_torch_index: String,  // z.B. "cu121" oder "cpu"
    // Apple Silicon (MPS) — der Erststart-Check meldete sonst "CPU-Modus",
    // obwohl das Training auf dem Mac ueber MPS die GPU nutzt.
    #[serde(default)] pub mps_available: bool,
}

// ══════════════════════════════════════════════════════════════════
// TYPEN
// ══════════════════════════════════════════════════════════════════

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct PluginInfo {
    pub id: String,
    pub name: String,
    pub description: String,
    pub category: String,
    pub icon: String,
    pub built_in: bool,
    pub required_packages: Vec<String>,
    pub optional_packages: Vec<String>,
    pub estimated_size_mb: i32,
    pub install_time_minutes: i32,
    pub priority: i32,
    #[serde(default)] pub is_selected: bool,
    #[serde(default)] pub is_installed: bool,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct PluginInstallProgress {
    pub plugin_id: String,
    pub status: String,
    pub message: String,
    pub progress: Option<i32>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct DependencyStatus {
    pub package: String,
    pub installed: bool,
    pub version: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct YoloDetection {
    pub label: String,
    pub confidence: f32,
    pub bbox: [f32; 4], // x1, y1, x2, y2
    /// Maskenumriss (segment) bzw. die vier Ecken der gedrehten Box (obb), in Pixeln.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polygon: Option<Vec<[f32; 2]>>,
    /// Keypoints (pose) als [x, y, Sicherheit].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keypoints: Option<Vec<[f32; 3]>>,
}

/// Eine Klasse samt Wahrscheinlichkeit (YOLO-cls).
#[derive(Debug, Serialize, Deserialize)]
pub struct YoloClassification {
    pub label: String,
    pub confidence: f32,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct YoloInferenceResult {
    pub detections: Vec<YoloDetection>,
    pub inference_time_ms: f64,
    pub image_path: String,
    /// detect / segment / pose / obb / classify — so, wie das Modell es meldet.
    #[serde(default)]
    pub task: String,
    /// Bei Klassifikationsmodellen die fuenf wahrscheinlichsten Klassen.
    #[serde(default)]
    pub classifications: Vec<YoloClassification>,
}

// ══════════════════════════════════════════════════════════════════
// PYTHON HELPERS
// ══════════════════════════════════════════════════════════════════

fn verify_python_available() -> Result<(), String> {
    // Dieselbe Suche wie ueberall (python_env) — frueher nur "python3"/"python"
    // im PATH. Eine Mac-App aus dem Finder sieht Homebrew dort nicht, und
    // /usr/bin/python3 ist ohne Entwicklerwerkzeuge nur ein Platzhalter.
    match crate::python_env::resolve_python_with_version() {
        (Some(path), Some(version)) => {
            println!("[Deps] Python gefunden: {} ({})", path, version);
            Ok(())
        }
        _ => Err(format!("Python wurde nicht gefunden. {}", crate::python_env::install_hint())),
    }
}

fn get_python_executable() -> String {
    // Derselbe Interpreter, mit dem spaeter trainiert und getestet wird —
    // sonst landen die Pakete in einem anderen Python als die Engines nutzen.
    crate::python_env::resolve_python()
}

/// Prueft ob eine installierte Version eine Obergrenze ueberschreitet (z.B. numpy < 2.0.0).
/// Simpler Parser fuer "major.minor.patch" Versions-Strings.
fn version_exceeds_max(version: &str, max_major: u32, max_minor: u32) -> bool {
    let parts: Vec<u32> = version.split('.')
        .filter_map(|p| p.chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().ok())
        .collect();
    let major = parts.first().copied().unwrap_or(0);
    let minor = parts.get(1).copied().unwrap_or(0);
    major > max_major || (major == max_major && minor >= max_minor)
}

/// Pakete mit harten Obergrenzen die trotz erfolgreichem Import erzwungen werden muessen.
/// (package, max_major, max_minor) -- "< max_major.max_minor"
///
/// Frueher stand hier numpy<2.0 (ABI-Kompat zu alten Paketen). Das war auf
/// modernem Python (3.12/3.13) fatal: torch zieht als Wheel numpy 2.x; die
/// Obergrenze zwang danach einen Downgrade auf numpy 1.x, fuer das es KEIN
/// Wheel gibt -> pip baute aus dem Quellcode -> Fehlschlag ("Fehler beim
/// Installieren von numpy"). torch/pandas/scikit-learn unterstuetzen heute
/// numpy 2.x, daher keine Obergrenze mehr.
const VERSION_CEILINGS: &[(&str, u32, u32)] = &[];

/// Mindestversionen. Gegen diese Staende sind die Plugins getestet; aeltere
/// schon installierte Pakete gelten als "nicht installiert" und werden beim
/// Installieren angehoben (pip install "paket>=x"). Ohne das blieb z. B. ein
/// altes peft 0.7 liegen — diffusers liess sich damit gar nicht importieren.
pub const MIN_VERSIONS: &[(&str, &str)] = &[
    ("transformers", "4.56.0"),   // dtype= in from_pretrained, neue Auto-Klassen
    ("datasets", "2.14.0"),
    ("huggingface_hub", "0.19.0"),
    ("scikit-learn", "1.3.0"),
    ("numpy", "1.26.0"),          // keine Obergrenze: pip nimmt das passende Wheel
    ("pandas", "2.2.0"),          // numpy-2-kompatibel, Wheels bis Py3.13
    ("pyarrow", "14.0.0"),
    ("accelerate", "1.0.0"),
    ("ultralytics", "8.3.0"),     // YOLO11, seg/pose/obb/cls
    ("pillow", "9.0.0"),
    ("librosa", "0.10.0"),
    ("soundfile", "0.12.0"),
    ("opencv-python", "4.8.0"),
    ("peft", "0.17.0"),           // diffusers verlangt >= 0.17
    ("diffusers", "0.32.0"),
    ("sentence-transformers", "3.0.0"), // SentenceTransformerTrainer
    ("seqeval", "1.2.0"),
    ("jiwer", "3.0.0"),
    ("rouge-score", "0.1.2"),
    ("sacrebleu", "2.0.0"),
    ("mlx-lm", "0.31.0"),         // Tuner-API, gegen die causal_lm geschrieben ist
    ("bitsandbytes", "0.45.0"),
];

/// "paket>=x.y" fuer pip — mit Untergrenze wird ein zu altes Paket angehoben.
pub fn install_spec(package: &str) -> String {
    match MIN_VERSIONS.iter().find(|(p, _)| *p == package) {
        Some((p, min)) => format!("{}>={}", p, min),
        None => package.to_string(),
    }
}

fn version_tuple(v: &str) -> Vec<u32> {
    v.split('.')
        .map(|p| p.chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap_or(0))
        .collect()
}

/// Liegt eine installierte Version unter der Mindestversion?
pub fn below_min_version(package: &str, version: &str) -> bool {
    let Some((_, min)) = MIN_VERSIONS.iter().find(|(p, _)| *p == package) else { return false };
    let (a, b) = (version_tuple(version), version_tuple(min));
    for i in 0..a.len().max(b.len()) {
        let (x, y) = (a.get(i).copied().unwrap_or(0), b.get(i).copied().unwrap_or(0));
        if x != y { return x < y; }
    }
    false
}

/// Import-Name eines pip-Pakets.
fn import_name_of(package: &str) -> String {
    match package {
        "scikit-learn"    => "sklearn",
        "opencv-python"   => "cv2",
        "pillow"          => "PIL",
        "rouge-score"     => "rouge_score",
        "sentence-transformers" => "sentence_transformers",
        "mlx-lm"          => "mlx_lm",
        other             => other,
    }.replace('-', "_")
}

/// Bewertet eine gefundene Version (Ober- und Untergrenzen).
fn status_for(package: &str, version: String) -> DependencyStatus {
    if let Some(&(_, max_major, max_minor)) = VERSION_CEILINGS.iter().find(|(p, _, _)| *p == package) {
        if version_exceeds_max(&version, max_major, max_minor) {
            return DependencyStatus { package: package.to_string(), installed: false, version: Some(version) };
        }
    }
    if below_min_version(package, &version) {
        eprintln!("[Deps] {} {} ist aelter als die Mindestversion -- wird angehoben", package, version);
        return DependencyStatus { package: package.to_string(), installed: false, version: Some(version) };
    }
    DependencyStatus { package: package.to_string(), installed: true, version: Some(version) }
}

/// Ergebnis eines Import-Versuchs: Version aus den Metadaten (falls
/// installiert) und die Fehlermeldung, falls der Import scheiterte.
#[derive(Debug, Clone, Default)]
pub struct ImportProbe {
    pub version: Option<String>,
    pub error: Option<String>,
}

/// Prueft mehrere Pakete in EINEM Python-Prozess. Einzeln kostete jeder
/// Aufruf einen Interpreterstart samt torch-Import — acht Pakete vor dem
/// Training dauerten so leicht zehn Sekunden.
pub fn probe_packages(python: &str, packages: &[&str]) -> std::collections::HashMap<String, ImportProbe> {
    let pairs: Vec<String> = packages.iter()
        .map(|p| format!("({:?}, {:?})", p, import_name_of(p)))
        .collect();
    let script = format!(
        "import importlib, importlib.metadata, json\nout = {{}}\nfor pkg, mod in [{}]:\n    try:\n        importlib.import_module(mod)\n        out[pkg] = {{'v': importlib.metadata.version(pkg)}}\n    except Exception as e:\n        try:\n            v = importlib.metadata.version(pkg)\n        except Exception:\n            v = None\n        out[pkg] = {{'v': None, 'meta': v, 'e': (type(e).__name__ + ': ' + str(e))[:800]}}\nprint('FT_DEPS ' + json.dumps(out))",
        pairs.join(", ")
    );
    let found: serde_json::Map<String, serde_json::Value> = Command::new(python).no_window()
        .args(["-c", &script]).output().ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).lines()
            .find_map(|l| l.strip_prefix("FT_DEPS ").map(|j| j.to_string())))
        .and_then(|j| serde_json::from_str(&j).ok())
        .unwrap_or_default();
    packages.iter().map(|p| {
        let v = found.get(*p);
        let probe = ImportProbe {
            version: v.and_then(|v| v.get("v")).and_then(|v| v.as_str()).map(|s| s.to_string()),
            error: v.and_then(|v| v.get("e")).and_then(|v| v.as_str()).map(|s| s.to_string()),
        };
        (p.to_string(), probe)
    }).collect()
}

pub fn check_packages_batch(python: &str, packages: &[&str]) -> Vec<DependencyStatus> {
    let probes = probe_packages(python, packages);
    packages.iter().map(|p| match probes.get(*p).and_then(|pr| pr.version.clone()) {
        Some(v) => status_for(p, v),
        None => DependencyStatus { package: p.to_string(), installed: false, version: None },
    }).collect()
}

/// Ein installiertes Paket, das sich nicht laden laesst und andere mitreisst.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BrokenPackage {
    /// pip-Name, z.B. "scipy"
    pub package: String,
    /// Erste Zeile der Fehlermeldung (gekuerzt)
    pub error: String,
}

/// pip-Name zu einem Modulordner aus einer Fehlermeldung.
fn pip_name_of_module(module: &str) -> String {
    match module {
        "sklearn" => "scikit-learn".to_string(),
        "PIL" => "pillow".to_string(),
        "cv2" => "opencv-python".to_string(),
        "sentence_transformers" => "sentence-transformers".to_string(),
        "mlx_lm" => "mlx-lm".to_string(),
        "rouge_score" => "rouge-score".to_string(),
        other => other.to_string(),
    }
}

/// Findet in einer Importfehlermeldung das Paket, dessen Binaerdatei nicht
/// laedt ("dlopen(.../site-packages/scipy/sparse/...so"). So steht im Hinweis
/// "scipy ist kaputt" statt "scikit-learn, peft, mlx-lm fehlen" — die waren
/// alle installiert, scheiterten aber am selben scipy (macOS 27, Okt. 2026).
pub fn broken_culprit(error: &str) -> Option<BrokenPackage> {
    let binary_fail = error.contains("dlopen(") || error.contains("DLL load failed")
        || error.contains("cannot open shared object") || error.contains("binary incompatibility")
        || error.contains("undefined symbol") || error.contains("Symbol not found");
    if !binary_fail { return None; }
    let marker = "site-packages";
    let idx = error.find(marker)?;
    let rest = &error[idx + marker.len()..];
    let rest = rest.trim_start_matches(|c| c == '/' || c == '\\');
    let module: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
    if module.is_empty() { return None; }
    let first_line = error.lines().next().unwrap_or(error);
    let short: String = first_line.chars().take(300).collect();
    Some(BrokenPackage { package: pip_name_of_module(&module), error: short })
}

/// Erstes kaputtes Paket aus einer Reihe von Import-Versuchen.
pub fn first_broken(probes: &std::collections::HashMap<String, ImportProbe>) -> Option<BrokenPackage> {
    let mut names: Vec<&String> = probes.keys().collect();
    names.sort();
    names.into_iter().find_map(|n| probes[n].error.as_deref().and_then(broken_culprit))
}

/// Laedt ein kaputtes Paket neu (neueste Version, ohne Abhaengigkeiten
/// anzufassen). Gedacht fuer den Knopf "reparieren" neben dem Hinweis.
#[tauri::command]
pub async fn repair_python_package(package: String) -> Result<String, String> {
    if package.is_empty() || !package.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.') {
        return Err(format!("Ungueltiger Paketname: {}", package));
    }
    tauri::async_runtime::spawn_blocking(move || {
        let python = get_python_executable();
        let out = pip_command(&python)
            .args(["-m", "pip", "install", "--upgrade", "--force-reinstall", "--no-deps", "--progress-bar", "off", &package])
            .output().map_err(|e| e.to_string())?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            let tail: Vec<&str> = err.lines().rev().take(6).collect();
            return Err(tail.into_iter().rev().collect::<Vec<_>>().join("\n"));
        }
        // Gleich pruefen, ob es jetzt laedt.
        let probe = probe_packages(&python, &[package.as_str()]);
        match probe.get(&package).and_then(|p| p.version.clone()) {
            Some(v) => Ok(v),
            None => Err(probe.get(&package).and_then(|p| p.error.clone()).unwrap_or_else(|| "Import schlaegt weiter fehl".to_string())),
        }
    }).await.map_err(|e| e.to_string())?
}

fn check_package_installed(python: &str, package: &str) -> DependencyStatus {
    let import_name = import_name_of(package);
    // Nicht nur Metadaten lesen, sondern auch echten Import versuchen.
    // Faengt binaere Inkompatibilitaeten ab (z.B. numpy/pandas ABI-Mismatch),
    // die importlib.metadata nicht erkennt weil das Paket "installiert" aber kaputt ist.
    let check = Command::new(python).no_window()
        .args(["-c", &format!(
            "import importlib.metadata, {}; print(importlib.metadata.version('{}'))",
            import_name, package
        )])
        .output();
    match check {
        Ok(out) if out.status.success() => {
            // Letzte Zeile: manche Pakete (bitsandbytes) schreiben beim Import
            // Warnungen nach stdout, die sonst als "Version" galten.
            let stdout = String::from_utf8_lossy(&out.stdout);
            let version = stdout.lines().last().unwrap_or("").trim().to_string();
            status_for(package, version)
        }
        Ok(out) => {
            // Import ist fehlgeschlagen -- Paket gilt als nicht (korrekt) installiert,
            // damit install_plugins es per --force-reinstall neu installiert.
            let stderr = String::from_utf8_lossy(&out.stderr);
            if stderr.contains("binary incompatibility") || stderr.contains("dtype size changed") {
                eprintln!("[Deps] {} hat ABI-Konflikt (numpy/pandas Mismatch) -- wird neu installiert", package);
            }
            DependencyStatus { package: package.to_string(), installed: false, version: None }
        }
        _ => DependencyStatus { package: package.to_string(), installed: false, version: None },
    }
}

fn settings_path() -> Result<PathBuf, String> {
    dirs::home_dir()
        .ok_or("Konnte Home-Verzeichnis nicht finden".to_string())
        .map(|h| {
            // Vorschau-Build: eigene Einstellungen, damit er die App nicht beeinflusst
            let dir = if crate::database::is_preview_build() { ".frametrain-preview" } else { ".frametrain" };
            h.join(dir).join("settings.json")
        })
}

/// Erststart abschliessen. `incomplete`: die Grundpakete fehlen noch, die App
/// erinnert daran (setup_incomplete); None laesst den Vermerk, wie er ist.
fn mark_first_launch_complete(incomplete: Option<bool>) -> Result<(), String> {
    let path = settings_path()?;
    let mut settings = if path.exists() {
        let json = std::fs::read_to_string(&path).unwrap_or_else(|_| "{}".to_string());
        serde_json::from_str(&json).unwrap_or_else(|_| serde_json::json!({}))
    } else { serde_json::json!({}) };
    settings["first_launch_completed"] = serde_json::json!(true);
    if let Some(v) = incomplete { settings["setup_incomplete"] = serde_json::json!(v); }
    std::fs::create_dir_all(path.parent().unwrap()).map_err(|e| format!("mkdir: {}", e))?;
    std::fs::write(&path, serde_json::to_string_pretty(&settings).unwrap()).map_err(|e| format!("write: {}", e))?;
    println!("[Deps] First launch als abgeschlossen markiert");
    Ok(())
}

// ══════════════════════════════════════════════════════════════════
// PRE-FLIGHT HELPERS
// ══════════════════════════════════════════════════════════════════

/// Freier Speicherplatz in GB für das Home-Verzeichnis
fn get_free_disk_gb() -> f64 {
    // Wir nutzen ein Python-Einzeiler weil cross-platform sys-Crate nicht im Projekt ist
    let python = get_python_executable();
    let script = if cfg!(target_os = "windows") {
        "import shutil,os; s=shutil.disk_usage(os.environ.get('USERPROFILE','C:\\\\')); print(s.free/1e9)".to_string()
    } else {
        "import shutil,os; s=shutil.disk_usage(os.path.expanduser('~')); print(s.free/1e9)".to_string()
    };
    if let Ok(out) = Command::new(&python).no_window().args(["-c", &script]).output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            return s.parse::<f64>().unwrap_or(0.0);
        }
    }
    // Fallback: kein Python — versuche os-native Methode
    #[cfg(unix)]
    {
        if let Ok(out) = Command::new("df").no_window().args(["-BG", "/"]).output() {
            let s = String::from_utf8_lossy(&out.stdout);
            if let Some(line) = s.lines().nth(1) {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 4 {
                    if let Ok(gb) = parts[3].trim_end_matches('G').parse::<f64>() {
                        return gb;
                    }
                }
            }
        }
    }
    0.0
}

/// "12.4" → (12, 4)
fn parse_major_minor(s: &str) -> Option<(u32, u32)> {
    let (major, minor) = s.trim().split_once('.')?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

/// CUDA-Version des Treibers aus der Kopfzeile von nvidia-smi:
///   "| NVIDIA-SMI 550.54.14   Driver Version: 550.54.14   CUDA Version: 12.4  |"
/// Neuere Treiber schreiben "KMD Version: ...  CUDA UMD Version: 13.5". Gesucht
/// wird deshalb die erste Zahl hinter dem Doppelpunkt NACH "CUDA" — frueher
/// zaehlte der erste Doppelpunkt der Zeile, und das war der des Treibers.
fn parse_cuda_version(text: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let after = &line[line.find("CUDA")?..];
        let value = after[after.find(':')? + 1..].trim_start();
        let num: String = value.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
        parse_major_minor(&num).map(|_| num)   // "N/A" und "ERR!" fallen heraus
    })
}

/// Hoechste "compute capability" aller Karten — CUDA nimmt die schnellste zuerst.
fn highest_compute_cap(text: &str) -> Option<(u32, u32)> {
    text.lines().filter_map(parse_major_minor).max()
}

/// Paketquelle fuer PyTorch nach Treiber und Kartengeneration. Stand der
/// Quellen: 25.12.2026, geprueft fuer Windows und Linux mit Python 3.10-3.13.
///  - cu130: ab Turing (7.5), braucht einen Treiber ab CUDA 13
///  - cu126: letzte Quelle fuer Maxwell/Pascal/Volta, laeuft mit jedem
///    12er-Treiber, kennt aber RTX 50 (Blackwell, 12.0) nicht
///  - cu128: RTX 50 mit einem 12er-Treiber
///  - cu118: Treiber, die nur CUDA 11 koennen
fn torch_index_for(cuda: Option<&str>, cap: Option<(u32, u32)>) -> &'static str {
    let blackwell = cap.map_or(false, |c| c >= (10, 0));
    let before_turing = cap.map_or(false, |c| c < (7, 5));
    match cuda.and_then(parse_major_minor).map(|(major, _)| major) {
        Some(major) if major >= 13 => if before_turing { "cu126" } else { "cu130" },
        Some(11) => "cu118",
        // Unbekannte Version: cu126 stellt die geringsten Ansprueche
        _ => if blackwell { "cu128" } else { "cu126" },
    }
}

/// GPU-Detection: NVIDIA/CUDA via nvidia-smi
fn detect_gpu() -> GpuInfo {
    // 1. nvidia-smi prüfen
    let (has_nvidia, cuda_ver, gpu_name) = if let Ok(out) = Command::new("nvidia-smi").no_window()
        .args(["--query-gpu=name", "--format=csv,noheader"])
        .output()
    {
        if out.status.success() {
            let name = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let cuda = Command::new("nvidia-smi").no_window()
                .output()
                .ok()
                .and_then(|o| parse_cuda_version(&String::from_utf8_lossy(&o.stdout)));
            (true, cuda, if name.is_empty() { None } else { Some(name) })
        } else { (false, None, None) }
    } else { (false, None, None) };

    // 2. macOS Apple Silicon — MPS
    let is_apple_silicon = cfg!(target_os = "macos") && {
        Command::new("sysctl").no_window()
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).contains("Apple"))
            .unwrap_or(false)
    };

    // 3. Empfohlenen torch-Index ableiten (MPS: PyTorch kommt direkt von PyPI)
    let recommended_torch_index = if has_nvidia {
        let cap = Command::new("nvidia-smi").no_window()
            .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
            .output()
            .ok()
            .and_then(|o| highest_compute_cap(&String::from_utf8_lossy(&o.stdout)));
        torch_index_for(cuda_ver.as_deref(), cap).to_string()
    } else {
        "cpu".to_string()
    };

    GpuInfo {
        has_nvidia_gpu: has_nvidia,
        cuda_available: has_nvidia,
        cuda_version: cuda_ver,
        gpu_name,
        recommended_torch_index,
        mps_available: is_apple_silicon,
    }
}

/// Erstellt das torch-Install-Spec abhängig von der GPU
fn torch_install_args(gpu: &GpuInfo) -> Vec<String> {
    if gpu.has_nvidia_gpu && gpu.recommended_torch_index != "cpu" {
        // CUDA-Torch über extra-index-url
        let index_url = format!(
            "https://download.pytorch.org/whl/{}",
            gpu.recommended_torch_index
        );
        vec![
            "torch".to_string(),
            "torchvision".to_string(),
            "torchaudio".to_string(),
            "--index-url".to_string(),
            index_url,
        ]
    } else {
        // CPU oder MPS (macOS) — normaler PyPI-Torch
        vec!["torch".to_string(), "torchvision".to_string(), "torchaudio".to_string()]
    }
}

/// Prüft ob torchvision/torchaudio (falls installiert) zur torch-Version passen.
/// Inkompatible Kombinationen (z. B. nach torch-Update ohne Begleitpakete)
/// crashen sonst später beim transformers-Import mit
/// "operator torchvision::nms does not exist".
fn torch_ecosystem_broken(python: &str) -> bool {
    let check = "import torch\nfor _m in ('torchvision', 'torchaudio'):\n    try:\n        __import__(_m)\n    except ImportError:\n        pass";
    Command::new(python).no_window()
        .args(["-c", check])
        .output()
        .map(|o| !o.status.success())
        .unwrap_or(false)
}

/// Prüft ob torch bereits mit korrekter CUDA-Unterstützung installiert ist
fn torch_needs_reinstall(python: &str, gpu: &GpuInfo) -> bool {
    if !gpu.has_nvidia_gpu { return false; }
    // Prüfe ob torch.cuda.is_available()
    let check = Command::new(python).no_window()
        // Nicht nur is_available(): eine RTX 50 mit einem zu alten Build meldet
        // True und scheitert erst beim Rechnen ("no kernel image"). Andere Fehler
        // (Speicher voll) sind kein Grund fuer eine Neuinstallation.
        .args(["-c", "import torch\nok = torch.cuda.is_available()\nif ok:\n    try:\n        torch.ones(1, device='cuda') + 1\n    except Exception as e:\n        ok = 'no kernel image' not in str(e)\nprint('1' if ok else '0')"])
        .output();
    match check {
        Ok(out) if out.status.success() => {
            let result = String::from_utf8_lossy(&out.stdout).trim().to_string();
            result != "1"  // true = braucht Reinstall weil CUDA nicht funktioniert
        }
        _ => false,  // torch gar nicht installiert — normaler Install-Flow
    }
}

// ══════════════════════════════════════════════════════════════════
// TAURI COMMANDS
// ══════════════════════════════════════════════════════════════════

/// Pre-Flight-Check: alles prüfen bevor Installation startet
#[tauri::command]
pub async fn run_preflight_check() -> Result<PreFlightCheck, String> {
    tauri::async_runtime::spawn_blocking(preflight_blocking).await.map_err(|e| e.to_string())
}

pub fn preflight_blocking() -> PreFlightCheck {
    let mut errors: Vec<String> = vec![];
    let mut warnings: Vec<String> = vec![];

    let platform = format!("{}/{}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );

    // 1. Python finden: genau das, in das (oder aus dem) installiert wird
    use crate::python_env::{TargetError, install_hint, install_target, venv_hint};
    let (version, python_ver_ok, pip_found) = match install_target() {
        Ok(t) => (Some(t.version), true, true),
        Err(TargetError::NoPython) => {
            errors.push(format!("Python wurde nicht gefunden. {}", install_hint()));
            (None, false, false)
        }
        Err(TargetError::TooOld(v)) => {
            // torch, transformers 5, peft, accelerate und datasets gibt es nur noch
            // fuer 3.10+; mit 3.9 kaemen alte Versionen, die nie getestet wurden.
            errors.push(format!(
                "Python {}.{}.{} ist zu alt. FrameTrain benötigt Python 3.10 bis 3.13. {}",
                v.0, v.1, v.2, install_hint()
            ));
            (Some(v), false, false)
        }
        Err(TargetError::NoVenv { python, version }) => {
            errors.push(format!("Dem Python unter {} fehlt das Modul venv. {}", python, venv_hint(version)));
            (Some(version), true, false)
        }
    };
    let python_found = version.is_some();
    let python_ver = version.map(|(a, b, c)| format!("{}.{}.{}", a, b, c));

    // 2. Speicherplatz
    let free_gb = get_free_disk_gb();
    let free_gb_ok = free_gb >= 6.0;
    if !free_gb_ok && free_gb > 0.0 {
        errors.push(format!(
            "Zu wenig Speicherplatz: {:.1} GB frei. FrameTrain benötigt mindestens 6 GB.",
            free_gb
        ));
    }
    if free_gb > 0.0 && free_gb < 10.0 {
        warnings.push(format!(
            "Nur {:.1} GB frei. PyTorch + Modelle benötigen typischerweise 8-15 GB.",
            free_gb
        ));
    }

    // 3. GPU-Detection
    let gpu_info = detect_gpu();
    if gpu_info.has_nvidia_gpu {
        println!("[PreFlight] NVIDIA GPU gefunden: {:?}, CUDA: {:?}",
            gpu_info.gpu_name, gpu_info.cuda_version);
    } else if !gpu_info.mps_available {
        warnings.push("Keine NVIDIA-GPU erkannt. Training läuft auf CPU (langsamer).".to_string());
    }

    let ok = errors.is_empty();
    PreFlightCheck {
        ok,
        python_found,
        python_version: python_ver,
        python_version_ok: python_ver_ok,
        pip_found,
        free_gb,
        free_gb_ok,
        gpu_info,
        platform,
        errors,
        warnings,
    }
}

#[tauri::command]
pub async fn get_available_plugins(_app_handle: AppHandle) -> Result<Vec<PluginInfo>, String> {
    // Blockierende Python-Aufrufe gehoeren nicht in den async-Runtime-Thread.
    tauri::async_runtime::spawn_blocking(available_plugins_blocking)
        .await
        .map_err(|e| e.to_string())?
}

fn available_plugins_blocking() -> Result<Vec<PluginInfo>, String> {
    verify_python_available()?;
    let python = get_python_executable();

    // HuggingFace-Stack: deckt Text, Bild, Audio, Video und Seq2Seq ab.
    // librosa/soundfile (Audio) und pillow (Bild) gehoeren dazu — ohne sie
    // brechen Audio-Training, Audio-Test und die Bild-Vorlagen ab. OpenCV
    // liest die Einzelbilder der Videoclips (ft_data/video.py) und schneidet
    // Abschnitte beim Export der Werkstatt.
    let nlp_packages = vec!["torch", "transformers", "datasets", "huggingface_hub", "scikit-learn",
                            "numpy", "accelerate", "librosa", "soundfile", "pillow", "opencv-python"];
    let llm_packages = llm_package_list();
    let gen_packages = vec!["diffusers", "peft", "transformers", "accelerate", "pillow"];
    let yolo_packages = vec!["ultralytics", "torch", "numpy", "pillow", "opencv-python"];
    // Ein Python-Prozess fuer alle Gruppen: je Gruppe einer kostete jedes Mal
    // den torch-Import, zusammen ueber 20 Sekunden.
    let mut all: Vec<&str> = Vec::new();
    for p in nlp_packages.iter().chain(&llm_packages).chain(&gen_packages).chain(&yolo_packages) {
        if !all.contains(p) { all.push(p); }
    }
    let ok: std::collections::HashSet<String> = check_packages_batch(&python, &all).into_iter()
        .filter(|s| s.installed).map(|s| s.package).collect();
    let installed = |pkgs: &[&str]| pkgs.iter().all(|p| ok.contains(*p));
    let nlp_installed = installed(&nlp_packages);
    let nlp_plugin = PluginInfo {
        id: "seq_classification".to_string(),
        name: "firstLaunch.pluginRegistry.seq_classification.name".to_string(),
        description: "firstLaunch.pluginRegistry.seq_classification.description".to_string(),
        category: "NLP".to_string(), icon: String::new(), built_in: true,   // Symbol kommt aus der UI (lucide)
        required_packages: nlp_packages.iter().map(|s| s.to_string()).collect(),
        optional_packages: NLP_EXTRA_PACKAGES.iter().map(|s| s.to_string()).collect(),
        estimated_size_mb: 2800, install_time_minutes: 4, priority: 1,
        is_selected: true, is_installed: nlp_installed,
    };

    // LLM-Fine-Tuning (causal_lm): LoRA ueber peft; auf Apple Silicon zusaetzlich
    // MLX — dort schneller und das einzige lokale 4-bit-QLoRA.
    let llm_installed = installed(&llm_packages);
    let llm_plugin = PluginInfo {
        id: "llm".to_string(),
        name: "firstLaunch.pluginRegistry.llm.name".to_string(),
        description: "firstLaunch.pluginRegistry.llm.description".to_string(),
        category: "LLM".to_string(), icon: String::new(), built_in: true,
        required_packages: llm_packages.iter().map(|s| s.to_string()).collect(),
        optional_packages: vec!["bitsandbytes".to_string()],
        estimated_size_mb: 350, install_time_minutes: 2, priority: 3,
        is_selected: false, is_installed: llm_installed,
    };

    // Generativ: Diffusion-LoRA (Stable Diffusion) und Vision-Language-Modelle.
    let gen_installed = installed(&gen_packages);
    let gen_plugin = PluginInfo {
        id: "generative".to_string(),
        name: "firstLaunch.pluginRegistry.generative.name".to_string(),
        description: "firstLaunch.pluginRegistry.generative.description".to_string(),
        category: "Generative".to_string(), icon: String::new(), built_in: true,
        required_packages: gen_packages.iter().map(|s| s.to_string()).collect(),
        optional_packages: vec![],
        estimated_size_mb: 250, install_time_minutes: 2, priority: 4,
        is_selected: false, is_installed: gen_installed,
    };

    // YOLO-Stack
    let yolo_installed = installed(&yolo_packages);
    let yolo_plugin = PluginInfo {
        id: "yolo".to_string(),
        name: "firstLaunch.pluginRegistry.yolo.name".to_string(),
        description: "firstLaunch.pluginRegistry.yolo.description".to_string(),
        category: "Vision".to_string(), icon: String::new(), built_in: true,
        required_packages: yolo_packages.iter().map(|s| s.to_string()).collect(),
        optional_packages: vec![],
        estimated_size_mb: 1500, install_time_minutes: 2, priority: 2,
        is_selected: false, is_installed: yolo_installed,
    };

    Ok(vec![nlp_plugin, yolo_plugin, llm_plugin, gen_plugin])
}

/// Welche Paketgruppe (Erststart-Plugin) und welche Pakete eine Aufgabe braucht.
/// Die Gruppe ist die ID, die `install_plugins` versteht.
pub fn packages_for_task(task_type: &str) -> (&'static str, Vec<&'static str>) {
    let hf = vec!["torch", "transformers", "datasets", "accelerate", "numpy"];
    let with = |extra: &[&'static str]| { let mut v = hf.clone(); v.extend_from_slice(extra); v };
    match task_type {
        "causal_lm" => ("llm", { let mut v = hf.clone(); v.extend(llm_package_list()); v }),
        "text_to_image_lora" => ("generative", with(&["diffusers", "peft", "pillow"])),
        "vision_language" => ("generative", with(&["peft", "pillow"])),
        "detect" => ("yolo", vec!["torch", "ultralytics", "numpy", "pillow", "opencv-python"]),
        // DETR/RT-DETR/YOLOS ueber transformers; timm fuer DETR-ResNet-Backbones.
        "hf_object_detection" => ("seq_classification", with(&["pillow", "timm", "scipy"])),
        "token_classification" => ("seq_classification", with(&["seqeval", "scikit-learn"])),
        "sentence_embedding" => ("seq_classification", with(&["sentence-transformers"])),
        "reranker" => ("seq_classification", with(&["sentence-transformers"])),
        "question_answering" => ("seq_classification", with(&["pandas"])),
        "speech_recognition" => ("seq_classification", with(&["librosa", "soundfile", "jiwer"])),
        // speechbrain (x-vector) ist optional und steht deshalb nicht hier: ohne das
        // Paket trainiert das Plugin mit einem Standard-Sprechervektor.
        "text_to_speech" => ("seq_classification", with(&["librosa", "soundfile", "sentencepiece", "jiwer"])),
        "audio_classification" => ("seq_classification", with(&["librosa", "soundfile", "scikit-learn"])),
        "video_classification" => ("seq_classification", with(&["opencv-python", "scikit-learn"])),
        "seq2seq" => ("seq_classification", with(&["rouge-score", "sacrebleu"])),
        "hf_image_classification" | "image_classification" => ("seq_classification", with(&["pillow", "scikit-learn"])),
        "canvas" => ("seq_classification", vec!["torch", "numpy", "pandas", "pyarrow"]),
        _ => ("seq_classification", with(&["scikit-learn"])),
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct TaskPackageStatus {
    /// ID fuer install_plugins ("llm", "generative", "yolo", "seq_classification")
    pub group: String,
    /// Fehlende oder zu alte Pakete (version gesetzt = installiert, aber zu alt)
    pub missing: Vec<DependencyStatus>,
    /// Der Interpreter, in den installiert wird — fuer ehrliche Hinweise.
    pub python: String,
    /// Installiert, aber nicht ladbar (z.B. scipy unter macOS 27) — dann sind
    /// die "fehlenden" Pakete oft nur Folgefehler.
    #[serde(default)]
    pub broken: Option<BrokenPackage>,
}

/// Vor dem Training: hat der Interpreter der App alles, was diese Aufgabe
/// braucht? Die neuen Gruppen (LLM, Generativ) sind im Erststart optional;
/// ohne diese Pruefung scheiterte ein Training erst im Python mit ImportError.
#[tauri::command]
pub async fn check_task_packages(task_type: String) -> Result<TaskPackageStatus, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let python = get_python_executable();
        let (group, pkgs) = packages_for_task(&task_type);
        let probes = probe_packages(&python, &pkgs);
        let missing = pkgs.iter().map(|p| match probes.get(*p).and_then(|pr| pr.version.clone()) {
            Some(v) => status_for(p, v),
            None => DependencyStatus { package: p.to_string(), installed: false, version: None },
        }).filter(|s| !s.installed).collect();
        let broken = first_broken(&probes);
        TaskPackageStatus { group: group.to_string(), missing, python, broken }
    }).await.map_err(|e| e.to_string())
}

#[derive(Debug, Serialize, Deserialize)]
pub struct PythonInfo {
    pub path: Option<String>,
    pub version: Option<String>,
    /// 3.10 bis 3.13 (siehe python_env::MIN_SUPPORTED)
    pub supported: bool,
    pub install_hint: String,
}

/// Welches Python nutzt die App? Fuer die Einstellungen — bei Problemen muss
/// der Nutzer (oder der Support) genau diesen Interpreter kennen.
#[tauri::command]
pub async fn get_python_info() -> Result<PythonInfo, String> {
    tauri::async_runtime::spawn_blocking(|| {
        let (path, version) = crate::python_env::resolve_python_with_version();
        let supported = version.as_deref()
            .and_then(|v| crate::python_env::parse_version(&format!("Python {}", v)))
            .map(crate::python_env::is_supported)
            .unwrap_or(false);
        PythonInfo { path, version, supported, install_hint: crate::python_env::install_hint() }
    }).await.map_err(|e| e.to_string())
}

/// Kleine Zusatzpakete des HF-Stacks: NER-Metriken (seqeval), Embeddings
/// (sentence-transformers), Spracherkennung (jiwer: WER/CER) und
/// Seq2Seq-Metriken (rouge-score, sacrebleu). Ohne sie brechen diese Plugins
/// nicht ab, melden aber weniger Kennzahlen bzw. fordern das Paket an.
const NLP_EXTRA_PACKAGES: [&str; 5] = ["sentence-transformers", "seqeval", "jiwer", "rouge-score", "sacrebleu"];

/// Pakete fuer das LLM-Plugin; mlx-lm nur dort, wo MLX laeuft.
fn llm_package_list() -> Vec<&'static str> {
    // sentencepiece: Tokenizer von Llama/Mistral/Gemma und die GGUF-Konvertierung.
    let mut v = vec!["peft", "transformers", "accelerate", "sentencepiece"];
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        v.push("mlx-lm");
    }
    v
}

/// Letztes kaputte Paket aus check_dependency_status — die Einstellungen
/// fragen es danach ab, ohne einen zweiten Python-Prozess zu starten.
static LAST_BROKEN: std::sync::Mutex<Option<BrokenPackage>> = std::sync::Mutex::new(None);

#[tauri::command]
pub fn get_broken_python_package() -> Option<BrokenPackage> {
    LAST_BROKEN.lock().ok().and_then(|b| b.clone())
}

#[tauri::command]
pub async fn check_dependency_status() -> Result<Vec<DependencyStatus>, String> {
    tauri::async_runtime::spawn_blocking(dependency_status_blocking)
        .await
        .map_err(|e| e.to_string())?
}

fn dependency_status_blocking() -> Result<Vec<DependencyStatus>, String> {
    verify_python_available()?;
    let python = get_python_executable();
    let packages = vec!["torch", "transformers", "datasets", "huggingface_hub", "scikit-learn",
                        "numpy", "pandas", "pyarrow", "accelerate", "librosa", "soundfile",
                        "pillow", "ultralytics", "sentence-transformers"];
    // peft gehoert zu den Gruppen LLM/Generativ (Einstellungen → Paketgruppen);
    // hier stuende es sonst als "fehlend", ohne dass "Fehlende installieren" es
    // installiert (das installiert nur den HuggingFace-Stack).
    // Ein Prozess statt vierzehn: die Einstellungen pruefen alle paar Sekunden.
    let probes = probe_packages(&python, &packages);
    let status: Vec<DependencyStatus> = packages.iter().map(|p| match probes.get(*p).and_then(|pr| pr.version.clone()) {
        Some(v) => status_for(p, v),
        None => DependencyStatus { package: p.to_string(), installed: false, version: None },
    }).collect();
    if let Ok(mut b) = LAST_BROKEN.lock() { *b = first_broken(&probes); }
    let missing: Vec<_> = status.iter().filter(|s| !s.installed).map(|s| s.package.as_str()).collect();
    if missing.is_empty() { println!("[Deps] Alle Pakete installiert"); }
    else { println!("[Deps] Fehlende Pakete: {:?}", missing); }
    Ok(status)
}

#[tauri::command]
pub async fn check_first_launch() -> Result<bool, String> {
    // Erster Aufruf der Oberflaeche. Der Erststart-Test (scripts/erststart_test.py)
    // wartet auf diese Zeile: sie belegt, dass die Webansicht wirklich laeuft.
    println!("[App] Oberflaeche geladen");
    let path = settings_path()?;
    if !path.exists() { return Ok(true); }
    let json = std::fs::read_to_string(&path).map_err(|e| format!("Settings lesen: {}", e))?;
    let settings: serde_json::Value = serde_json::from_str(&json).map_err(|e| format!("Settings parsen: {}", e))?;
    let completed = settings["first_launch_completed"].as_bool().unwrap_or(false);
    Ok(!completed)
}

/// Einrichtung ohne (weitere) Installation verlassen und die App oeffnen.
#[tauri::command]
pub async fn finish_first_launch(incomplete: bool) -> Result<(), String> {
    mark_first_launch_complete(Some(incomplete))
}

/// Wurde die Einrichtung verlassen, bevor die Grundpakete da waren?
#[tauri::command]
pub async fn is_setup_incomplete() -> bool {
    settings_path().ok()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|j| serde_json::from_str::<serde_json::Value>(&j).ok())
        .map_or(false, |v| v["setup_incomplete"].as_bool().unwrap_or(false))
}

#[tauri::command]
pub async fn install_plugins(_app_handle: AppHandle, plugin_ids: Vec<String>, window: Window) -> Result<(), String> {
    let report: Reporter = std::sync::Arc::new(move |event: InstallEvent| {
        let _ = match event {
            InstallEvent::Progress(p) => window.emit("plugin-install-progress", p),
            InstallEvent::Complete(skipped) => window.emit("plugin-install-complete", skipped),
        };
    });
    // --- Schritt 0: Pre-Flight inline ---
    let preflight = run_preflight_check().await?;
    if !preflight.ok {
        let msg = preflight.errors.join(" | ");
        report(InstallEvent::system("failed", msg.clone(), Some(0)));
        return Err(msg);
    }
    // Laeuft im Hintergrund weiter; Fehler kommen als "failed"-Ereignis an.
    tauri::async_runtime::spawn_blocking(move || {
        let _ = install_blocking(plugin_ids, &preflight.gpu_info, &report);
    });
    Ok(())
}

pub enum InstallEvent {
    Progress(PluginInstallProgress),
    /// Fertig; die Liste nennt Nebenpakete, die sich nicht laden liessen.
    Complete(Vec<SkippedPackage>),
}

/// Ein Nebenpaket, ohne das die App trotzdem trainieren kann. Sie bietet es an,
/// sobald eine Aufgabe es braucht (check_task_packages).
#[derive(Debug, Serialize, Clone)]
pub struct SkippedPackage {
    pub package: String,
    pub error: String,
}

/// Ohne diese Pakete (und PyTorch) laesst sich nichts trainieren. Nur sie
/// duerfen die Einrichtung anhalten.
const ESSENTIAL_PACKAGES: [&str; 8] = ["numpy", "pandas", "pyarrow", "transformers", "datasets",
                                       "huggingface_hub", "scikit-learn", "accelerate"];

/// Ursachen, an denen auch jedes weitere Paket scheitert. Dann lieber anhalten,
/// als ein Paket nach dem anderen vergeblich zu versuchen.
fn affects_all_packages(error: &str) -> bool {
    let e = error.to_lowercase();
    error == NO_CONNECTION
        || ["no space left", "errno 28", "not enough space", "disk full"].iter().any(|m| e.contains(m))
}

impl InstallEvent {
    fn system(status: &str, message: String, progress: Option<i32>) -> Self {
        InstallEvent::Progress(PluginInstallProgress {
            plugin_id: "system".to_string(), status: status.to_string(), message, progress,
        })
    }
}

/// Empfaenger der Fortschrittsmeldungen: das Fenster oder der Setup-Check.
pub type Reporter = std::sync::Arc<dyn Fn(InstallEvent) + Send + Sync>;

/// Installiert die Paketgruppen. Den Pre-Flight-Check macht der Aufrufer.
/// Ergebnis: Nebenpakete, die sich nicht laden liessen.
pub fn install_blocking(plugin_ids: Vec<String>, gpu_info: &GpuInfo, report: &Reporter) -> Result<Vec<SkippedPackage>, String> {
    let t0 = Instant::now();
    let fail = |msg: String, pct: i32| {
        report(InstallEvent::system("failed", msg.clone(), Some(pct)));
        msg
    };
    let target = crate::python_env::install_target()
        .map_err(|_| fail(format!("Python wurde nicht gefunden. {}", crate::python_env::install_hint()), 0))?;
    // Noch nicht fertig eingerichtet = die App nutzt die Umgebung noch nicht.
    let new_env = target.create_env
        || (crate::python_env::is_managed(&target.python) && crate::python_env::resolve_python() != target.python);

    // --- Schritt 1: Paketliste aufbauen ---
    // Torch wird separat behandelt (GPU-aware), daher hier raus
    // pandas/pyarrow: immer installiert, werden für Dataset-Vorschau (Parquet-Preview)
    // und generelle Dataset-Verarbeitung gebraucht, unabhängig vom gewählten Plugin.
    let mut packages: Vec<(&'static str, &'static str)> = vec![
        ("numpy",           "NumPy"),
        ("pandas",          "Pandas"),
        ("pyarrow",         "PyArrow (Parquet)"),
    ];
    // Eine neue Umgebung bekommt immer die Grundausstattung: wer nur eine
    // Zusatzgruppe anfordert, stuende sonst danach ohne den Rest da.
    let with_base = new_env || plugin_ids.iter().any(|id| id == "seq_classification") || plugin_ids.is_empty();
    if with_base {
        packages.extend([
            ("transformers",    "Transformers"),
            ("datasets",        "HuggingFace Datasets"),
            ("huggingface_hub", "HuggingFace Hub"),
            ("scikit-learn",    "Scikit-Learn"),
            ("accelerate",      "Accelerate"),
            // Bild und Audio laufen ueber denselben Stack:
            ("pillow",          "Pillow (Bild)"),
            ("librosa",         "Librosa (Audio)"),
            ("soundfile",       "SoundFile (Audio)"),
            // NER, Embeddings, Spracherkennung, Seq2Seq-Metriken
            ("sentence-transformers", "Sentence-Transformers (Embeddings)"),
            ("seqeval",         "seqeval (NER-Metriken)"),
            ("jiwer",           "jiwer (WER/CER)"),
            ("rouge-score",     "ROUGE"),
            ("sacrebleu",       "SacreBLEU"),
        ]);
    }
    if plugin_ids.iter().any(|id| id == "llm") {
        packages.extend([
            ("transformers", "Transformers"),
            ("accelerate",   "Accelerate"),
            ("peft",         "PEFT (LoRA)"),
            ("sentencepiece", "SentencePiece (Tokenizer, GGUF)"),
        ]);
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            packages.push(("mlx-lm", "MLX-LM (Apple Silicon)"));
        }
        // QLoRA (4/8 bit) mit PyTorch laeuft nur auf NVIDIA-Karten. Auf allen
        // anderen Rechnern waere bitsandbytes nur Ballast (und auf dem Mac
        // ohne GPU-Unterstuetzung gebaut).
        if gpu_info.has_nvidia_gpu && !cfg!(target_os = "macos") {
            packages.push(("bitsandbytes", "bitsandbytes (QLoRA, NVIDIA)"));
        }
    }
    if plugin_ids.iter().any(|id| id == "generative") {
        packages.extend([
            ("transformers", "Transformers"),
            ("accelerate",   "Accelerate"),
            ("peft",         "PEFT (LoRA)"),
            ("diffusers",    "Diffusers (Stable Diffusion)"),
            ("pillow",       "Pillow"),
        ]);
    }
    if plugin_ids.iter().any(|id| id == "yolo") {
        packages.extend([
            ("ultralytics",    "Ultralytics YOLO"),
            ("pillow",         "Pillow"),
            ("opencv-python",  "OpenCV"),
        ]);
    }
    // dedup_by_key entfernt nur direkt aufeinanderfolgende Duplikate — mit
    // mehreren Gruppen (HF-Stack, LLM, Generativ) stand transformers sonst
    // mehrfach in der Liste und wurde mehrfach installiert.
    let mut seen = std::collections::HashSet::new();
    packages.retain(|(p, _)| seen.insert(*p));
    // Unverzichtbares zuerst: danach ist die App benutzbar, egal was noch kommt.
    packages.sort_by_key(|(p, _)| !ESSENTIAL_PACKAGES.contains(p));

    // Torch-Args nach GPU-Typ
    let torch_args = torch_install_args(gpu_info);
    let torch_description = if gpu_info.has_nvidia_gpu {
        format!("PyTorch (CUDA {})", gpu_info.recommended_torch_index)
    } else if gpu_info.mps_available {
        "PyTorch".to_string()
    } else {
        "PyTorch (CPU)".to_string()
    };

    // Gesamt-Schritte: pip-upgrade (samt Umgebung) + torch + alle packages
    let total_steps = 1 + 1 + packages.len();

    let mut step = 0usize;

    let emit_progress = |msg: &str, status: &str, pct: i32| {
        report(InstallEvent::system(status, msg.to_string(), Some(pct)));
    };

    let pct = |s: usize| ((s as f32 / total_steps as f32) * 100.0) as i32;

    // --- Schritt 2: Umgebung anlegen, pip selbst upgraden ---
    let python = if target.create_env {
        emit_progress("Eigene Python-Umgebung wird angelegt...", "installing_package", pct(step));
        crate::python_env::create_env(&target.python)
            .map_err(|e| fail(format!("Die Python-Umgebung konnte nicht angelegt werden: {}", e), pct(step)))?
    } else {
        target.python.clone()
    };
    println!("[Deps] Installiere in {}", python);
    emit_progress("pip wird aktualisiert...", "installing_package", pct(step));
    let _ = pip_command(&python)
        .args(["-m", "pip", "install", "--quiet", "--upgrade", "pip"])
        .output();
    step += 1;
    emit_progress("pip aktualisiert ✓", "package_complete", pct(step));

    // --- Schritt 3: Torch installieren (GPU-aware, mit Retry) ---
    emit_progress(&format!("Installiere {} (kann mehrere Minuten dauern)...", torch_description),
        "installing_package",
        pct(step),
    );

    // Prüfe ob Torch Reinstall nötig (CPU-Torch aber NVIDIA-GPU vorhanden)
    let torch_status = check_package_installed(&python, "torch");
    let needs_reinstall = torch_status.installed && torch_needs_reinstall(&python, gpu_info);
    // torch da, aber torchvision/torchaudio passen nicht zur torch-Version
    let ecosystem_broken = torch_status.installed && torch_ecosystem_broken(&python);

    if torch_status.installed && !needs_reinstall && !ecosystem_broken {
        emit_progress(&format!("PyTorch bereits vorhanden ({}) ✓",
                torch_status.version.as_deref().unwrap_or("✓")),
            "package_complete",
            pct(step + 1),
        );
    } else {
        // Torch installieren (oder neu installieren für CUDA / Versionskonflikt)
        // Kein --quiet: pip soll "Downloading torch (2.5 GB)..."-Zeilen liefern,
        // damit die Live-Ausgabe waehrend des langen Downloads etwas anzeigt.
        // --progress-bar off unterdrueckt nur den \r-Balken (der ohnehin nicht
        // zeilenweise streamt), nicht die aussagekraeftigen Statuszeilen.
        let mut torch_cmd_args = vec!["-m".to_string(), "pip".to_string(),
            "install".to_string(), "--progress-bar".to_string(), "off".to_string()];
        if needs_reinstall {
            torch_cmd_args.push("--force-reinstall".to_string());
            emit_progress("PyTorch wird für CUDA neu installiert...",
                "installing_package",
                pct(step),
            );
        } else if ecosystem_broken {
            // --upgrade nötig: sonst meldet pip "already satisfied" und lässt
            // die inkompatiblen torchvision/torchaudio-Versionen stehen
            torch_cmd_args.push("--upgrade".to_string());
            emit_progress("torchvision/torchaudio passen nicht zur torch-Version — werden aktualisiert...",
                "installing_package",
                pct(step),
            );
        }
        torch_cmd_args.extend(torch_args.clone());

        let torch_result = run_pip_with_retry(&python, &torch_cmd_args, report, 2);

        if let Err(e) = torch_result {
            // Fallback: CPU-Torch wenn CUDA-Install fehlschlägt
            if gpu_info.has_nvidia_gpu {
                emit_progress("CUDA-Torch fehlgeschlagen, installiere CPU-Variante als Fallback...",
                    "installing_package",
                    pct(step),
                );
                let fallback_args = vec!["-m".to_string(), "pip".to_string(),
                    "install".to_string(), "--progress-bar".to_string(), "off".to_string(),
                    "torch".to_string(), "torchvision".to_string(), "torchaudio".to_string()];
                run_pip_with_retry(&python, &fallback_args, report, 1)
                    .map_err(|e| fail(install_failed("PyTorch", &e), pct(step)))?;
            } else {
                return Err(fail(install_failed("PyTorch", &e), pct(step)));
            }
        }
    }
    step += 1;

    // --- Schritt 4: Rest-Pakete ---
    // Ab dem ersten Nebenpaket ist alles Unverzichtbare da: Umgebung freigeben,
    // damit ein spaeterer Abbruch die App nicht ohne Python dastehen laesst.
    let essentials_done = || -> Result<(), String> {
        if crate::python_env::is_managed(&python) { crate::python_env::mark_env_ready()?; }
        let _ = mark_first_launch_complete(if with_base { Some(false) } else { None });
        Ok(())
    };
    let mut released = false;
    let mut skipped: Vec<SkippedPackage> = Vec::new();
    for (package, description) in &packages {
        let current_pct = pct(step);
        let essential = ESSENTIAL_PACKAGES.contains(package);
        if !essential && !released {
            essentials_done().map_err(|e| fail(e, current_pct))?;
            released = true;
        }

        // Skip wenn schon installiert
        let already = check_package_installed(&python, package);
        if already.installed {
            println!("[Deps] {} bereits installiert ({}), überspringe",
                package, already.version.as_deref().unwrap_or("?"));
            emit_progress(&format!("{} bereits vorhanden ({}) ✓",
                    description, already.version.as_deref().unwrap_or("✓")),
                "package_complete",
                current_pct,
            );
            step += 1;
            continue;
        }

        emit_progress(&format!("Installiere {} ({}/{})...", description, step, total_steps),
            "installing_package",
            current_pct,
        );

        // Mindestversion (MIN_VERSIONS) — hebt zu alte Pakete an.
        let install_spec = install_spec(package);

        let pip_args = vec!["-m".to_string(), "pip".to_string(),
            "install".to_string(), "--progress-bar".to_string(), "off".to_string(),
            install_spec.to_string()];

        if let Err(e) = run_pip_with_retry(&python, &pip_args, report, if essential { 2 } else { 1 }) {
            if essential || affects_all_packages(&e) {
                return Err(fail(install_failed(package, &e), current_pct));
            }
            println!("[Deps] {} uebersprungen: {}", package, e);
            emit_progress(&format!("{} übersprungen", description), "package_complete", current_pct);
            skipped.push(SkippedPackage { package: package.to_string(), error: e });
            step += 1;
            continue;
        }

        emit_progress(&format!("{} installiert ✓", description),
            "package_complete",
            current_pct,
        );
        step += 1;
    }

    // --- Abschluss ---
    let secs = t0.elapsed().as_secs();
    if !released { essentials_done().map_err(|e| fail(e, 99))?; }
    emit_progress(&format!("Alle Dependencies installiert! ({}m {}s)", secs / 60, secs % 60),
        "complete",
        100,
    );
    report(InstallEvent::Complete(skipped.clone()));
    Ok(skipped)
}

/// Laesst sich nach der Installation wirklich alles importieren, was die
/// gewaehlten Gruppen brauchen? Fuer den Setup-Check.
pub fn unusable_packages(plugin_ids: &[String]) -> Vec<String> {
    let mut pkgs: Vec<&str> = vec!["pandas", "pyarrow"];
    for id in plugin_ids {
        let task = match id.as_str() {
            "llm" => "causal_lm",
            "generative" => "text_to_image_lora",
            "yolo" => "detect",
            _ => { pkgs.extend(NLP_EXTRA_PACKAGES); pkgs.extend(["librosa", "soundfile"]); "hf_image_classification" }
        };
        pkgs.extend(packages_for_task(task).1);
    }
    pkgs.sort();
    pkgs.dedup();
    let probes = probe_packages(&get_python_executable(), &pkgs);
    pkgs.iter().filter_map(|p| match probes.get(*p) {
        Some(ImportProbe { version: Some(v), .. }) if status_for(p, v.clone()).installed => None,
        Some(ImportProbe { version: Some(v), .. }) => Some(format!("{} {} (zu alt)", p, v)),
        Some(ImportProbe { error: Some(e), .. }) => Some(format!("{}: {}", p, e)),
        _ => Some(format!("{}: nicht pruefbar", p)),
    }).collect()
}

/// Python-Aufruf fuer pip. In der eigenen Umgebung gilt die pip-Einstellung
/// "user = true" des Nutzers nicht — pip bricht dort sonst ab.
fn pip_command(python: &str) -> Command {
    let mut cmd = Command::new(python);
    cmd.no_window();
    if crate::python_env::is_managed(python) { cmd.env("PIP_USER", "0"); }
    cmd
}

/// Meldung mit dem Grund, den pip nennt. Frueher stand hier immer "Prüfe
/// Internetverbindung", auch wenn pip aus einem anderen Grund ablehnte.
fn install_failed(what: &str, pip_error: &str) -> String {
    format!("{} konnte nicht installiert werden: {}", what, pip_error)
}

const NO_CONNECTION: &str = "Keine Verbindung zum Paketserver. Prüfe die Internetverbindung und versuche es erneut.";

/// Kern einer pip-Fehlerausgabe: die ERROR-Zeilen, sonst die letzten Zeilen.
fn pip_error_summary(stderr: &str) -> String {
    // Ohne Netz meldet pip nur "No matching distribution found"; der wahre Grund
    // steht in den Warnungen davor.
    if ["connection broken by", "Connection error", "ConnectionError", "ReadTimeoutError"].iter().any(|m| stderr.contains(m)) {
        return NO_CONNECTION.to_string();
    }
    let lines: Vec<&str> = stderr.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let errors: Vec<&str> = lines.iter().copied().filter(|l| l.to_lowercase().starts_with("error:")).collect();
    let pick = if errors.is_empty() { &lines } else { &errors };
    let text = pick[pick.len().saturating_sub(3)..].join(" | ");
    if text.is_empty() { return "pip hat keinen Grund genannt".to_string(); }
    text.chars().take(400).collect()
}

/// Führt einen pip-Befehl mit bis zu `retries` Wiederholungen aus.
/// Im Fehlerfall steht im Ergebnis, was pip gemeldet hat.
fn run_pip_with_retry(python: &str, args: &[String], report: &Reporter, retries: u32) -> Result<(), String> {
    let info = |message: String| report(InstallEvent::system("installing_package", message, None));
    let mut last_error = String::new();
    for attempt in 0..=retries {
        if attempt > 0 {
            info(format!("Versuch {} von {}...", attempt + 1, retries + 1));
            std::thread::sleep(Duration::from_secs(3));
        }

        let mut child = match pip_command(python)
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                last_error = e.to_string();
                info(format!("Spawn-Fehler: {}", e));
                continue;
            }
        };

        // stdout live streamen (rate-limited)
        if let Some(stdout) = child.stdout.take() {
            let report = report.clone();
            std::thread::spawn(move || {
                let mut last = Instant::now();
                for line in BufReader::new(stdout).lines().flatten() {
                    if last.elapsed() > Duration::from_millis(500) {
                        report(InstallEvent::system("installing_package", line, None));
                        last = Instant::now();
                    }
                }
            });
        }

        // stderr in Buffer sammeln
        let stderr_buf = child.stderr.take().map(|e| {
            BufReader::new(e).lines().flatten().collect::<Vec<_>>().join("\n")
        }).unwrap_or_default();

        match child.wait() {
            Ok(s) if s.success() => return Ok(()),
            Ok(_) => last_error = pip_error_summary(&stderr_buf),
            Err(e) => last_error = e.to_string(),
        }
        info(format!("pip-Fehler: {}", last_error));
    }
    Err(last_error)
}

#[tauri::command]
pub async fn handle_plugin_approval(_plugin_id: String, _approved: bool, _remember: bool) -> Result<(), String> {
    Ok(())
}

// ══════════════════════════════════════════════════════════════════
// YOLO INFERENZ COMMAND
// ══════════════════════════════════════════════════════════════════

/// Letzte aussagekräftige Zeile einer Python-Ausgabe.
///
/// Tracebacks und Ultralytics-Hinweise sind vielzeilig; die entscheidende
/// Information steht am Ende. Vorher landete der rohe Anfang der Ausgabe
/// (inklusive Warn-Emoji) ungefiltert in der Oberfläche.
fn last_meaningful_line(text: &str) -> String {
    let line = text.lines().rev()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with("Traceback") && !l.starts_with("File \""))
        .unwrap_or("keine Fehlerausgabe");
    let cleaned: String = line.chars().filter(|c| !matches!(c, '\u{26a0}' | '\u{fe0f}')).collect();
    let cleaned = cleaned.trim();
    if cleaned.chars().count() > 300 {
        format!("{}…", cleaned.chars().take(300).collect::<String>())
    } else {
        cleaned.to_string()
    }
}

/// Führt YOLO-Inferenz auf einem einzelnen Bild aus via Ultralytics Python-API.
#[tauri::command]
pub async fn run_yolo_inference(
    app_handle: AppHandle,
    model_path: String,
    image_path: String,
    conf_threshold: f32,
    iou_threshold: f32,
    version_id: Option<String>,
) -> Result<YoloInferenceResult, String> {
    let python = get_python_executable();

    // Getestet wird die in der Oberflaeche gewaehlte Version. Vorher kam hier
    // immer der Basis-Modellordner an: die Versionsauswahl blieb wirkungslos
    // und das eigene Training wurde nie geprueft.
    let model_path = match version_id.as_deref().filter(|v| !v.is_empty()) {
        Some(vid) => crate::test_manager::get_version_path(&app_handle, vid)
            .unwrap_or_else(|e| {
                eprintln!("[YOLO] Versionspfad nicht aufloesbar ({}), nutze Modellordner", e);
                model_path.clone()
            }),
        None => model_path,
    };

    // FIX Sicherheit: Pfade werden als sys.argv übergeben statt in den Python-Code
    // interpoliert zu werden (vorher: Code-Injection / Crash bei Anführungszeichen im Pfad).
    let script = r#"
import sys, json, time, os, contextlib

# Ultralytics schreibt Hinweise ("Unable to automatically guess model task ...")
# nach stdout. Frueher landeten die vor dem Ergebnis-JSON und der Parser auf der
# Rust-Seite scheiterte mit "expected value at line 1 column 1". Deshalb geht
# waehrend der Inferenz alles nach stderr, das JSON wird am Ende bewusst
# auf das echte stdout geschrieben.
_real_stdout = sys.stdout


def emit(payload):
    print(json.dumps(payload), file=_real_stdout)


def find_weights(path, task="detect"):
    """Akzeptiert eine .pt-Datei oder einen Modell-/Versionsordner."""
    if os.path.isfile(path):
        return path
    if not os.path.isdir(path):
        return None
    preferred = [
        "model.pt",
        os.path.join("weights", "best.pt"),
        os.path.join("weights", "last.pt"),
        os.path.join("train", "weights", "best.pt"),
        os.path.join("train", "weights", "last.pt"),
        "best.pt", "last.pt",
    ]
    for rel in preferred:
        cand = os.path.join(path, rel)
        if os.path.isfile(cand):
            return cand
    # Basis-Modellordner (z. B. Ultralytics/YOLO11) enthalten Gewichte fuer
    # mehrere Aufgaben. Alphabetisch zu raten lieferte "yolo11l-pose.pt" –
    # ein Pose-Modell mit der einzigen Klasse "person", also Ergebnisse, die
    # mit dem geladenen Datensatz nichts zu tun hatten.
    suffixes = {"segment": "-seg", "pose": "-pose", "classify": "-cls", "obb": "-obb"}
    wanted = suffixes.get(task, "")
    others = [s for t, s in suffixes.items() if s != wanted]
    order = ["n", "s", "m", "l", "x"]

    def fits(name):
        stem = os.path.splitext(name)[0].lower()
        if wanted:
            return stem.endswith(wanted)
        return not any(stem.endswith(s) for s in others)

    def rank(full):
        stem = os.path.splitext(os.path.basename(full))[0].lower()
        base = stem[: -len(wanted)] if wanted and stem.endswith(wanted) else stem
        size = base[-1] if base and base[-1] in order else ""
        return (order.index(size) if size else len(order), os.path.getsize(full))

    found = []
    for root, _dirs, files in os.walk(path):
        found.extend(os.path.join(root, f) for f in files if f.endswith(".pt"))
    if not found:
        return None
    pool = [f for f in found if fits(os.path.basename(f))] or found
    return sorted(pool, key=rank)[0]


try:
    with contextlib.redirect_stdout(sys.stderr):
        from ultralytics import YOLO

        model_arg   = sys.argv[1]
        image_path  = sys.argv[2]
        conf        = float(sys.argv[3])
        iou         = float(sys.argv[4])
        task        = sys.argv[5] if len(sys.argv) > 5 else "detect"

        if not os.path.exists(model_arg):
            emit({"error": f"Modell nicht gefunden: {model_arg}"})
            sys.exit(1)
        weights = find_weights(model_arg, task)
        if weights is None:
            emit({"error": f"Keine Gewichtsdatei (.pt) in {model_arg} gefunden."})
            sys.exit(1)
        if not os.path.exists(image_path):
            emit({"error": f"Bild nicht gefunden: {image_path}"})
            sys.exit(1)

        # task explizit setzen, sonst raet Ultralytics und warnt dabei.
        model = YOLO(weights, task=task)
        t0 = time.perf_counter()
        results = model(image_path, conf=conf, iou=iou, verbose=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        detections = []
        classifications = []
        for r in results:
            names = r.names
            name_of = lambda i: names.get(i, str(i)) if hasattr(names, "get") else str(i)
            # Klassifikation (YOLO-cls): keine Boxen, sondern Wahrscheinlichkeiten.
            if getattr(r, "probs", None) is not None:
                data = r.probs.data.tolist()
                for i in sorted(range(len(data)), key=lambda i: -data[i])[:5]:
                    classifications.append({"label": name_of(i), "confidence": float(data[i])})
                continue
            # OBB liefert gedrehte Boxen in r.obb, alle anderen Aufgaben r.boxes.
            obb = getattr(r, "obb", None)
            boxes = obb if obb is not None else r.boxes
            if boxes is None:
                continue
            corners = obb.xyxyxyxy.tolist() if obb is not None else []
            masks = list(r.masks.xy) if getattr(r, "masks", None) is not None else []
            kpts = getattr(r, "keypoints", None)
            kxy = kpts.xy.tolist() if kpts is not None else []
            kconf = kpts.conf.tolist() if kpts is not None and kpts.conf is not None else []
            for i, box in enumerate(boxes):
                cls_id = int(box.cls[0].item())
                det = {
                    "label":      name_of(cls_id),
                    "confidence": float(box.conf[0].item()),
                    "bbox":       box.xyxy[0].tolist(),
                }
                if i < len(corners):
                    det["polygon"] = corners[i]
                if i < len(masks):
                    pts = masks[i].tolist()
                    step = max(1, len(pts) // 64)  # Umriss fuer die Anzeige ausduennen
                    det["polygon"] = pts[::step]
                if i < len(kxy):
                    c = kconf[i] if i < len(kconf) else [1.0] * len(kxy[i])
                    det["keypoints"] = [[x, y, v] for (x, y), v in zip(kxy[i], c)]
                detections.append(det)

    emit({
        "detections":        detections,
        "classifications":   classifications,
        "task":              getattr(model, "task", task) or task,
        "inference_time_ms": elapsed_ms,
        "image_path":        image_path,
        "weights_path":      weights,
    })

except ImportError:
    emit({"error": "ultralytics ist nicht installiert. Installiere es über den First-Launch-Setup."})
    sys.exit(1)
except SystemExit:
    raise
except Exception as e:
    emit({"error": f"{type(e).__name__}: {e}"})
    sys.exit(1)
"#;

    let tmp_path = std::env::temp_dir().join(format!("ft_yolo_infer_{}.py", uuid::Uuid::new_v4()));
    std::fs::write(&tmp_path, &script).map_err(|e| format!("Script schreiben: {}", e))?;

    let out = Command::new(&python).no_window()
        .arg(tmp_path.to_string_lossy().to_string())
        .arg(&model_path)
        .arg(&image_path)
        .arg(format!("{:.4}", conf_threshold))
        .arg(format!("{:.4}", iou_threshold))
        .arg("detect")
        .output()
        .map_err(|e| format!("Python spawn: {}", e))?;

    std::fs::remove_file(&tmp_path).ok();

    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if stdout.is_empty() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(format!("YOLO-Inferenz fehlgeschlagen: {}", last_meaningful_line(&stderr)));
    }

    // Robust gegen Fremdausgaben: die letzte Zeile nehmen, die als JSON durchgeht.
    // Ein roher stdout-Auszug in der Fehlermeldung half niemandem weiter.
    let json: serde_json::Value = stdout.lines().rev()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l.trim()).ok())
        .find(|v| v.is_object())
        .ok_or_else(|| {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            format!("YOLO-Inferenz lieferte kein Ergebnis: {}",
                last_meaningful_line(if stderr.is_empty() { &stdout } else { &stderr }))
        })?;

    if let Some(err) = json.get("error").and_then(|e| e.as_str()) {
        return Err(err.to_string());
    }

    let inference_time_ms = json.get("inference_time_ms").and_then(|t| t.as_f64()).unwrap_or(0.0);
    let (detections, classifications, task) = parse_yolo_output(&json);

    Ok(YoloInferenceResult { detections, inference_time_ms, image_path, task, classifications })
}

/// Liest Detektionen (mit Maske/Keypoints/OBB-Ecken) und Klassen aus der Skriptausgabe.
/// Unvollstaendige Eintraege werden verworfen statt den ganzen Test scheitern zu lassen.
fn parse_yolo_output(json: &serde_json::Value) -> (Vec<YoloDetection>, Vec<YoloClassification>, String) {
    let points = |v: Option<&serde_json::Value>, dims: usize| -> Option<Vec<Vec<f32>>> {
        let arr = v?.as_array()?;
        let pts: Vec<Vec<f32>> = arr.iter().filter_map(|p| {
            let p = p.as_array()?;
            if p.len() < dims { return None; }
            p.iter().take(dims).map(|x| x.as_f64().map(|f| f as f32)).collect()
        }).collect();
        if pts.is_empty() { None } else { Some(pts) }
    };
    let detections = json.get("detections")
        .and_then(|d| d.as_array())
        .map(|arr| arr.iter().filter_map(|v| {
            let label = v.get("label")?.as_str()?.to_string();
            let confidence = v.get("confidence")?.as_f64()? as f32;
            let bbox_arr = v.get("bbox")?.as_array()?;
            if bbox_arr.len() < 4 { return None; }
            let bbox = [
                bbox_arr[0].as_f64()? as f32,
                bbox_arr[1].as_f64()? as f32,
                bbox_arr[2].as_f64()? as f32,
                bbox_arr[3].as_f64()? as f32,
            ];
            let polygon = points(v.get("polygon"), 2).map(|p| p.into_iter().map(|q| [q[0], q[1]]).collect());
            let keypoints = points(v.get("keypoints"), 3).map(|p| p.into_iter().map(|q| [q[0], q[1], q[2]]).collect());
            Some(YoloDetection { label, confidence, bbox, polygon, keypoints })
        }).collect())
        .unwrap_or_default();
    let classifications = json.get("classifications")
        .and_then(|d| d.as_array())
        .map(|arr| arr.iter().filter_map(|v| Some(YoloClassification {
            label: v.get("label")?.as_str()?.to_string(),
            confidence: v.get("confidence")?.as_f64()? as f32,
        })).collect())
        .unwrap_or_default();
    let task = json.get("task").and_then(|t| t.as_str()).unwrap_or("detect").to_string();
    (detections, classifications, task)
}

#[cfg(test)]
mod yolo_error_tests {
    use super::{last_meaningful_line, parse_yolo_output};

    #[test]
    fn detect_ausgabe_bleibt_wie_bisher() {
        let v = serde_json::json!({"detections": [{"label": "person", "confidence": 0.9, "bbox": [1.0, 2.0, 3.0, 4.0]}]});
        let (d, c, task) = parse_yolo_output(&v);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].bbox, [1.0, 2.0, 3.0, 4.0]);
        assert!(d[0].polygon.is_none() && d[0].keypoints.is_none());
        assert!(c.is_empty());
        assert_eq!(task, "detect", "alte Skriptausgabe ohne task gilt als detect");
    }

    #[test]
    fn masken_keypoints_und_klassen_kommen_an() {
        let v = serde_json::json!({
            "task": "pose",
            "detections": [{"label": "person", "confidence": 0.8, "bbox": [0, 0, 10, 10],
                            "polygon": [[0, 0], [5, 0], [5, 5]],
                            "keypoints": [[1, 2, 0.9], [3, 4, 0.1]]},
                           {"label": "kaputt", "confidence": 0.5}],
            "classifications": [{"label": "katze", "confidence": 0.7}, {"label": 3}],
        });
        let (d, c, task) = parse_yolo_output(&v);
        assert_eq!(task, "pose");
        assert_eq!(d.len(), 1, "Eintrag ohne bbox wird verworfen");
        assert_eq!(d[0].polygon.as_ref().unwrap().len(), 3);
        assert_eq!(d[0].keypoints.as_ref().unwrap()[1], [3.0, 4.0, 0.1]);
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].label, "katze");
    }

    #[test]
    fn nimmt_die_letzte_zeile_eines_tracebacks() {
        let tb = "Traceback (most recent call last):\n  File \"/x/y.py\", line 3, in <module>\n\
                  TypeError: model='/pfad' is not a supported model format.";
        assert_eq!(last_meaningful_line(tb),
            "TypeError: model='/pfad' is not a supported model format.");
    }

    #[test]
    fn warn_emoji_landet_nicht_in_der_oberflaeche() {
        // Ultralytics schreibt "WARNING ⚠️ ..." – die App zeigt keine Emojis.
        let out = last_meaningful_line("WARNING \u{26a0}\u{fe0f} Unable to guess model task");
        assert!(!out.contains('\u{26a0}'), "{}", out);
        assert!(out.starts_with("WARNING"), "{}", out);
    }

    #[test]
    fn leere_ausgabe_liefert_einen_hinweis() {
        assert_eq!(last_meaningful_line("   \n\n"), "keine Fehlerausgabe");
    }

    #[test]
    fn sehr_lange_zeilen_werden_gekuerzt() {
        let long = "x".repeat(500);
        let out = last_meaningful_line(&long);
        assert_eq!(out.chars().count(), 301, "300 Zeichen plus Auslassungszeichen");
    }
}

#[cfg(test)]
mod dependency_version_tests {
    use super::*;

    #[test]
    fn untergrenze_hebt_alte_pakete_an() {
        assert!(below_min_version("peft", "0.7.1"));
        assert!(!below_min_version("peft", "0.21.0"));
        assert!(!below_min_version("peft", "0.17.0"));
        assert!(below_min_version("transformers", "4.35.2"));
        assert!(!below_min_version("transformers", "5.12.1"));
        assert!(!below_min_version("irgendwas", "0.0.1"));
        assert_eq!(install_spec("peft"), "peft>=0.17.0");
        assert_eq!(install_spec("irgendwas"), "irgendwas");
    }

    #[test]
    fn aufgaben_haben_ihre_gruppe() {
        assert_eq!(packages_for_task("causal_lm").0, "llm");
        assert!(packages_for_task("causal_lm").1.contains(&"peft"));
        assert_eq!(packages_for_task("text_to_image_lora").0, "generative");
        assert!(packages_for_task("text_to_image_lora").1.contains(&"diffusers"));
        assert_eq!(packages_for_task("detect").0, "yolo");
        assert!(packages_for_task("hf_object_detection").1.contains(&"timm"));
        assert!(packages_for_task("sentence_embedding").1.contains(&"sentence-transformers"));
        assert!(packages_for_task("speech_recognition").1.contains(&"jiwer"));
        assert!(packages_for_task("text_to_speech").1.contains(&"sentencepiece"));
        assert!(!packages_for_task("text_to_speech").1.contains(&"speechbrain"));
    }

    #[test]
    fn alle_gruppen_pakete_haben_import_namen() {
        for t in ["causal_lm", "text_to_image_lora", "detect", "token_classification", "seq2seq"] {
            for p in packages_for_task(t).1 {
                assert!(!import_name_of(p).contains('-'), "{}", p);
            }
        }
    }
}

#[cfg(test)]
mod dependency_real_python_tests {
    /// Nur manuell: `cargo test -- --ignored gegen_echtes_python`
    #[test]
    #[ignore]
    fn gegen_echtes_python() {
        let py = crate::python_env::resolve_python();
        let r = super::check_packages_batch(&py, &["torch", "peft", "mlx-lm", "gibt-es-nicht", "bitsandbytes"]);
        println!("{} -> {:?}", py, r);
        assert!(r[0].installed && r[1].installed);
        assert!(!r[3].installed);
        let s = super::check_package_installed(&py, "bitsandbytes");
        println!("einzeln: {:?}", s);
        assert!(!s.version.unwrap_or_default().contains(' '));
    }
}

#[cfg(test)]
mod broken_package_tests {
    use super::*;
    #[test]
    fn findet_scipy_hinter_sklearn() {
        let e = "ImportError: dlopen(/Library/Frameworks/Python.framework/Versions/3.11/lib/python3.11/site-packages/scipy/sparse/_sparsetools.cpython-311-darwin.so, 0x0002): tried: ... has a zero-fill section type, but offset field is not zero";
        assert_eq!(broken_culprit(e).unwrap().package, "scipy");
    }
    #[test]
    fn fehlendes_modul_ist_nicht_kaputt() {
        assert!(broken_culprit("ModuleNotFoundError: No module named 'peft'").is_none());
    }
    #[test]
    fn windows_pfad_und_pip_name() {
        let e = r"ImportError: DLL load failed while importing _imaging: C:\Python311\Lib\site-packages\PIL\_imaging.pyd";
        assert_eq!(broken_culprit(e).unwrap().package, "pillow");
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;

    const ALT: &str = "Fri Dec 25 12:00:00 2026\n+---+\n| NVIDIA-SMI 550.54.14              Driver Version: 550.54.14      CUDA Version: 12.4     |\n|---+";

    #[test]
    fn cuda_version_nicht_treiberversion() {
        assert_eq!(parse_cuda_version(ALT).as_deref(), Some("12.4"));
        assert_eq!(parse_cuda_version("| NVIDIA-SMI 621.47   KMD Version: 621.47   CUDA UMD Version: 13.5 |").as_deref(), Some("13.5"));
        assert_eq!(parse_cuda_version("| NVIDIA-SMI 470.1  Driver Version: 470.1  CUDA Version: N/A |"), None);
        assert_eq!(parse_cuda_version("NVIDIA-SMI has failed"), None);
    }

    #[test]
    fn paketquelle_nach_treiber_und_karte() {
        let index = |cuda, cap| torch_index_for(cuda, highest_compute_cap(cap));
        assert_eq!(index(Some("13.0"), "8.9\n"), "cu130");           // RTX 40
        assert_eq!(index(Some("13.5"), "12.0\n"), "cu130");          // RTX 50
        assert_eq!(index(Some("13.0"), "6.1\n"), "cu126");           // GTX 10
        assert_eq!(index(Some("12.8"), "12.0\n"), "cu128");          // RTX 50, 12er-Treiber
        assert_eq!(index(Some("12.4"), "8.6\n"), "cu126");           // RTX 30
        assert_eq!(index(Some("11.8"), "7.5\n"), "cu118");
        assert_eq!(index(Some("13.0"), "6.1\n8.9\n"), "cu130");      // zwei Karten
        assert_eq!(index(None, "Field \"compute_cap\" is not a valid field"), "cu126");
    }

    #[test]
    fn nur_allgemeine_ursachen_halten_nebenpakete_an() {
        assert!(affects_all_packages(&pip_error_summary("WARNING: Retrying after connection broken by 'x'\nERROR: No matching distribution found for jiwer")));
        assert!(affects_all_packages("ERROR: Could not install packages due to an OSError: [Errno 28] No space left on device"));
        assert!(!affects_all_packages("ERROR: Failed building wheel for sacrebleu"));
    }

    #[test]
    fn pip_nennt_den_grund() {
        let e = "WARNING: x\nerror: externally-managed-environment\n\n× This environment is externally managed\nhint: See PEP 668";
        assert_eq!(pip_error_summary(e), "error: externally-managed-environment");
        assert_eq!(pip_error_summary("a\nb"), "a | b");
        let offline = "WARNING: Retrying (Retry(total=0)) after connection broken by 'NewConnectionError': /simple/torch/\nERROR: No matching distribution found for torch";
        assert!(pip_error_summary(offline).contains("Internetverbindung"));
        assert!(!pip_error_summary("").is_empty());
    }
}
