// studio_manager.rs – Dataset Studio: Projekte, Samples, Export
//
// ARCHITEKTUR (ausfuehrlich in DATASET_STUDIO_PLAN.md):
//   <app_data>/datasets/<user_id>/_studio/<project_id>/
//     project.json     Name, Modalitaet, Klassen, Zielformat
//     media/ab/<hash>  inhaltsadressiert (sha256) — gleiches Bild, gleicher Pfad
//     samples.jsonl    eine Zeile je Sample (Basiszustand)
//     events.jsonl     jede Annotationsaenderung, angehaengt statt neu geschrieben
//     exports/         erzeugte Datensaetze
//
// Warum zwei Dateien statt einer: beim Labeln folgt Bestaetigung auf
// Bestaetigung. Wuerde jede davon samples.jsonl neu schreiben, kostet ein
// einziger Tastendruck bei 20 000 Samples mehrere Megabyte Schreiblast. Das
// Event wird angehaengt (O(1)); der Basiszustand wird nur beim Kompaktieren
// neu geschrieben. Stuerzt die App dazwischen ab, ist kein Label verloren.
//
// Das Studio kennt YOLO nur an einer Stelle: im Export. Intern liegen Boxen
// normalisiert (Mittelpunkt + Groesse, 0..1). Ein zweites Zielformat braucht
// deshalb einen neuen Writer und sonst nichts.

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{channel, Receiver};
use std::time::Duration;

use crate::command_ext::{NoWindow, PythonUtf8};

use chrono::Utc;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tauri::{Emitter, Manager, State};

use crate::AppState;

// ══════════════════════════════════════════════════════════════════
// TYPEN
// ══════════════════════════════════════════════════════════════════

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudioProject {
    pub id:            String,
    pub name:          String,
    /// "image" — Text und Audio folgen in spaeteren Phasen.
    pub modality:      String,
    /// "bbox"
    pub task:          String,
    /// Zielformat des Exports, z.B. "yolo_bbox".
    pub target_format: String,
    pub classes:       Vec<String>,
    pub created_at:    String,
    pub updated_at:    String,
}

/// Projekt plus die live gezaehlten Stände, wie die Liste sie zeigt.
///
/// Warum ein eigener Typ: die Zaehler gehoeren nicht in project.json —
/// gespeicherte Zaehler laufen frueher oder spaeter aus dem Tritt mit dem
/// echten Inhalt. Sie per `skip_serializing` aus dem Projekt-Typ zu nehmen
/// hat sie auch aus der Antwort an die Oberflaeche entfernt: die Karte zeigte
/// "0 Bilder", obwohl elf auf der Platte lagen. Ablage und Antwort sind
/// deshalb zwei Typen.
#[derive(Debug, Clone, Serialize)]
pub struct StudioProjectView {
    #[serde(flatten)]
    pub project:         StudioProject,
    pub sample_count:    usize,
    pub confirmed_count: usize,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct BoxAnn {
    pub cls: usize,
    /// Mittelpunkt und Groesse, normalisiert auf 0..1 (YOLO-Konvention).
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Annotation {
    /// Objekterkennung.
    #[serde(default)]
    pub boxes: Vec<BoxAnn>,
    /// Klassifikation: die zugewiesene Klasse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Seq2Seq: der Zieltext.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// Wie sicher sich das Modell beim Vorschlag war (0..1). Nur bei
    /// Vorschlaegen gesetzt; daran haengt "Unsicherste zuerst" — die Stellen,
    /// an denen ein Mensch am meisten beitraegt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampleSource {
    /// "import" | "record" | "web" | "create"
    pub kind:    String,
    /// Urspruenglicher Pfad oder URL — die Herkunft ist Pflichtfeld, damit der
    /// Export eine belastbare PROVENANCE.csv schreiben kann.
    #[serde(default)]
    pub origin:  Option<String>,
    #[serde(default)]
    pub license: Option<String>,
    pub at:      String,
    /// Die Seite, auf der eine Datei gefunden wurde — bei direkt angegebenen
    /// Adressen leer. Ohne sie weiss spaeter niemand mehr, in welchem
    /// Zusammenhang ein Bild stand.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page:    Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SampleMeta {
    #[serde(default)]
    pub w: u32,
    #[serde(default)]
    pub h: u32,
    /// Video, Sprecher, Aufnahmesession, Quelldomain. Noch nicht ausgewertet —
    /// der gruppenbewusste Split kommt in einer spaeteren Phase, das Feld wird
    /// aber ab jetzt mitgeschrieben, damit alte Projekte ihn spaeter bekommen.
    #[serde(default)]
    pub group: Option<String>,
    /// Abschnitt eines Videos in Sekunden. Ein langes Video wird nicht in
    /// Dateien zerschnitten, solange gelabelt wird: der Abschnitt verweist auf
    /// dieselbe Datei, geschnitten wird erst beim Export.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end:   Option<f64>,
    /// Augmentierte Kopie: Kennung des Originals. Die Kopie teilt dessen
    /// Gruppe, landet beim Export nur in train und verschwindet mit ihm.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub augmented_from: Option<String>,
    /// Welche Abwandlungen die Kopie bekam, z. B. ["flip_h", "rotate -8°"].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aug_ops: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudioSample {
    pub id:     String,
    /// Pfad relativ zu media/, z.B. "ab/ab3f….jpg". Bei Text leer.
    pub media:  String,
    pub mime:   String,
    /// Der Text selbst. Fuer jede Textzeile eine Datei anzulegen waere bei
    /// zehntausend Zeilen zehntausend Dateien — der Inhalt steht deshalb in
    /// der Zeile, so wie er aus der Quelle kam.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// "new" | "suggested" | "confirmed" | "skipped"
    pub status: String,
    #[serde(default)]
    pub ann:    Annotation,
    pub src:    SampleSource,
    #[serde(default)]
    pub meta:   SampleMeta,
    /// Absoluter Pfad — nur fuer das Frontend, nicht gespeichert.
    #[serde(default, skip_deserializing)]
    pub abs_path: String,
    /// Widerspruch zwischen Modell und bestaetigtem Label, falls geprueft.
    /// Liegt in doubts.json, nicht in samples.jsonl.
    #[serde(default, skip_deserializing, skip_serializing_if = "Option::is_none")]
    pub doubt: Option<Doubt>,
}

/// Was das Modell anders sieht als das bestaetigte Label.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Doubt {
    /// Klassen, die das Modell findet und das Label nicht hat.
    pub missing: Vec<String>,
    /// Klassen im Label, die das Modell nicht bestaetigt.
    pub extra:   Vec<String>,
    pub at:      String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReviewReport {
    pub checked: usize,
    pub doubts:  usize,
    pub agree:   usize,
    pub failed:  usize,
    /// Klassen des Projekts, zu denen das Modell nichts sagen kann.
    pub unknown_classes: Vec<String>,
    /// Samples, die nur solche Klassen tragen — weder einig noch Zweifel.
    pub not_comparable: usize,
}

/// Eine Aenderung an einem Sample.
///
/// Welche Felder gesetzt sind, haengt an der Modalitaet: Bilder schicken
/// Boxen, Klassifikation ein Label, Seq2Seq einen Zieltext. Beim Falten wird
/// uebernommen, was das Ereignis traegt — auch ein leeres Feld, denn das ist
/// die Art, eine Zuweisung wieder zu entfernen.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct AnnEvent {
    sample_id: String,
    status:    String,
    #[serde(default)]
    boxes:     Vec<BoxAnn>,
    #[serde(default)]
    label:     Option<String>,
    #[serde(default)]
    target:    Option<String>,
    #[serde(default)]
    confidence: Option<f64>,
    at:        String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImportReport {
    pub added:            usize,
    pub duplicates:       usize,
    pub unreadable:       usize,
    pub with_labels:      usize,
    pub classes_added:    Vec<String>,
    /// Klassen-IDs in den Labeldateien, fuer die die Namensliste zu kurz war.
    pub unknown_ids:      Vec<usize>,
    /// Labels lagen da, wurden aber auf Wunsch nicht uebernommen.
    pub labels_ignored:   usize,
}

/// Was ein Ordner mitbringt — abgefragt, bevor importiert wird.
///
/// Der Grund: Labeldateien enthalten nur Zahlen. Ohne die Liste, zu der diese
/// Zahlen gehoeren, ist eine 0 bedeutungslos. Sie stillschweigend auf die
/// Klassenliste des Projekts zu legen, macht aus einem "Tree" der Quelle ein
/// "Ski" im Projekt — und das faellt erst im Training auf.
#[derive(Debug, Clone, Serialize)]
pub struct FolderInspection {
    pub images:            usize,
    pub with_labels:       usize,
    /// Aus classes.txt, obj.names oder data.yaml des Ordners.
    pub source_classes:    Vec<String>,
    /// Hoechste Klassen-ID, die in den gefundenen Labels vorkommt.
    pub max_class_id:      Option<usize>,
    /// Labels vorhanden, aber keine Liste dazu — hier muss gefragt werden.
    pub needs_class_list:  bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SamplePage {
    pub total: usize,
    pub items: Vec<StudioSample>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StudioStats {
    pub total:       usize,
    pub new:         usize,
    pub suggested:   usize,
    pub confirmed:   usize,
    pub skipped:     usize,
    pub boxes_total: usize,
    /// Boxen je Klasse, gleiche Reihenfolge wie project.classes.
    pub per_class:   Vec<usize>,
    pub empty_confirmed: usize,
    /// Bestaetigt, aber ohne Klasse bzw. Zieltext: fehlt spaeter im Export.
    #[serde(default)]
    pub incomplete:  usize,
    /// Bilder, bei denen das Modell dem bestaetigten Label widerspricht.
    pub doubts:      usize,
    /// Augmentierte Kopien (in keinem der Zaehler oben enthalten).
    #[serde(default)]
    pub augmented:   usize,
}

// ══════════════════════════════════════════════════════════════════
// PFADE
// ══════════════════════════════════════════════════════════════════

fn get_user_id(state: &State<'_, AppState>) -> Result<String, String> {
    let db = state.db.lock().map_err(|e| format!("DB lock: {}", e))?;
    db.get_current_user_id().ok_or_else(|| "Kein Benutzer angemeldet".to_string())
}

fn sanitize_user_id(user_id: &str) -> String {
    user_id.chars()
        .map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect()
}

fn studio_dir(app_handle: &tauri::AppHandle, user_id: &str) -> Result<PathBuf, String> {
    let dir = app_handle.path().app_data_dir()
        .map_err(|e| format!("AppDataDir: {}", e))?
        .join("datasets")
        .join(sanitize_user_id(user_id))
        .join("_studio");
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir _studio: {}", e))?;
    Ok(dir)
}

fn project_dir(app_handle: &tauri::AppHandle, user_id: &str, project_id: &str) -> Result<PathBuf, String> {
    if !crate::model_manager::is_safe_id(project_id) {
        return Err("Ungültige Projekt-ID".to_string());
    }
    let dir = studio_dir(app_handle, user_id)?.join(project_id);
    if !dir.exists() { return Err(format!("Projekt nicht gefunden: {}", project_id)); }
    Ok(dir)
}

// ══════════════════════════════════════════════════════════════════
// JSONL
// ══════════════════════════════════════════════════════════════════

fn read_jsonl<T: DeserializeOwned>(path: &Path) -> Vec<T> {
    let Ok(file) = fs::File::open(path) else { return vec![]; };
    BufReader::new(file)
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        // Eine kaputte Zeile (halber Schreibvorgang bei Stromausfall) darf nicht
        // das ganze Projekt unlesbar machen.
        .filter_map(|l| serde_json::from_str::<T>(&l).ok())
        .collect()
}

fn append_jsonl<T: Serialize>(path: &Path, item: &T) -> Result<(), String> {
    let line = serde_json::to_string(item).map_err(|e| format!("JSON: {}", e))?;
    let mut f = OpenOptions::new().create(true).append(true).open(path)
        .map_err(|e| format!("Oeffnen {}: {}", path.display(), e))?;
    writeln!(f, "{}", line).map_err(|e| format!("Schreiben: {}", e))
}

fn write_jsonl<T: Serialize>(path: &Path, items: &[T]) -> Result<(), String> {
    let mut out = String::new();
    for it in items {
        out.push_str(&serde_json::to_string(it).map_err(|e| format!("JSON: {}", e))?);
        out.push('\n');
    }
    let tmp = path.with_extension("jsonl.tmp");
    fs::write(&tmp, out).map_err(|e| format!("Schreiben: {}", e))?;
    fs::rename(&tmp, path).map_err(|e| format!("Ersetzen: {}", e))
}

fn samples_path(dir: &Path) -> PathBuf { dir.join("samples.jsonl") }
fn doubts_path(dir: &Path)  -> PathBuf { dir.join("doubts.json") }

/// Zweifel sind eine Momentaufnahme eines Durchlaufs, kein Verlauf — deshalb
/// eine Datei, die jeder Lauf ersetzt, und kein angehaengtes Ereignis.
fn load_doubts(dir: &Path) -> HashMap<String, Doubt> {
    fs::read_to_string(doubts_path(dir)).ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

fn save_doubts(dir: &Path, doubts: &HashMap<String, Doubt>) -> Result<(), String> {
    fs::write(doubts_path(dir), serde_json::to_string_pretty(doubts)
        .map_err(|e| format!("JSON: {}", e))?)
        .map_err(|e| format!("doubts.json: {}", e))
}

/// Mengenvergleich zweier Klassenlisten.
///
/// Verglichen werden Mengen, keine Reihenfolgen und keine Anzahlen: drei Baeume
/// statt zwei sind kein Widerspruch, ein fehlender Lift schon.
pub fn compare_class_sets(label: &[String], modell: &[String]) -> (Vec<String>, Vec<String>) {
    let norm = |v: &[String]| -> Vec<String> {
        let mut out: Vec<String> = v.iter().map(|s| s.trim().to_lowercase()).collect();
        out.sort(); out.dedup(); out
    };
    let l = norm(label);
    let m = norm(modell);
    let missing = m.iter().filter(|c| !l.contains(c)).cloned().collect();
    let extra   = l.iter().filter(|c| !m.contains(c)).cloned().collect();
    (missing, extra)
}
fn events_path(dir: &Path)  -> PathBuf { dir.join("events.jsonl") }

/// Basiszustand plus alle angehaengten Aenderungen.
fn load_samples(dir: &Path) -> Vec<StudioSample> {
    let mut samples: Vec<StudioSample> = read_jsonl(&samples_path(dir));
    let events: Vec<AnnEvent> = read_jsonl(&events_path(dir));
    if events.is_empty() { return samples; }
    let index: HashMap<String, usize> = samples.iter().enumerate()
        .map(|(i, s)| (s.id.clone(), i)).collect();
    for ev in events {
        if let Some(&i) = index.get(&ev.sample_id) {
            samples[i].status = ev.status;
            samples[i].ann.boxes = ev.boxes;
            samples[i].ann.label = ev.label;
            samples[i].ann.target = ev.target;
            samples[i].ann.confidence = ev.confidence;
        }
    }
    samples
}

/// Ab dieser Zahl angehaengter Events lohnt das Neuschreiben des Basiszustands.
const COMPACT_AFTER_EVENTS: usize = 2000;

fn maybe_compact(dir: &Path) -> Result<(), String> {
    let ev_path = events_path(dir);
    let Ok(meta) = fs::metadata(&ev_path) else { return Ok(()); };
    // Grobe Schaetzung ueber die Dateigroesse — eine Ereigniszeile liegt bei
    // etwa 120 Byte. Zeilen zaehlen hiesse die Datei bei jedem Tastendruck
    // vollstaendig zu lesen, genau das soll das Anhaengen ja vermeiden.
    if meta.len() < (COMPACT_AFTER_EVENTS as u64) * 120 { return Ok(()); }
    let samples = load_samples(dir);
    write_jsonl(&samples_path(dir), &samples)?;
    fs::write(&ev_path, b"").map_err(|e| format!("Events leeren: {}", e))?;
    Ok(())
}

// ══════════════════════════════════════════════════════════════════
// BILDER: MASSE AUS DEM DATEIKOPF
// ══════════════════════════════════════════════════════════════════

fn be16(b: &[u8]) -> u16 { u16::from_be_bytes([b[0], b[1]]) }
fn be32(b: &[u8]) -> u32 { u32::from_be_bytes([b[0], b[1], b[2], b[3]]) }
fn le16(b: &[u8]) -> u16 { u16::from_le_bytes([b[0], b[1]]) }
fn le32(b: &[u8]) -> u32 { u32::from_le_bytes([b[0], b[1], b[2], b[3]]) }
fn le24(b: &[u8]) -> u32 { u32::from_le_bytes([b[0], b[1], b[2], 0]) }

/// Breite und Hoehe aus dem Dateikopf, ohne das Bild zu dekodieren.
///
/// Die Masse werden fuer die Box-Anzeige gebraucht (normalisierte Boxen mal
/// Bildgroesse). Eine Bildbibliothek dafuer einzubinden waere teuer: sie muss
/// jedes Bild vollstaendig einlesen, und das Studio sieht beim Import zehn-
/// tausende. Der Kopf reicht und kostet ein paar Byte.
pub fn image_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 16 { return None; }

    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        if bytes.len() >= 24 && &bytes[12..16] == b"IHDR" {
            return Some((be32(&bytes[16..20]), be32(&bytes[20..24])));
        }
        return None;
    }

    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Some((le16(&bytes[6..8]) as u32, le16(&bytes[8..10]) as u32));
    }

    if bytes.starts_with(b"BM") && bytes.len() >= 26 {
        let w = le32(&bytes[18..22]) as i32;
        let h = le32(&bytes[22..26]) as i32;
        return Some((w.unsigned_abs(), h.unsigned_abs()));
    }

    if bytes.len() >= 30 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        return match &bytes[12..16] {
            b"VP8X" => Some((le24(&bytes[24..27]) + 1, le24(&bytes[27..30]) + 1)),
            b"VP8L" if bytes[20] == 0x2F => {
                let bits = le32(&bytes[21..25]);
                Some(((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1))
            }
            b"VP8 " if bytes[23] == 0x9D && bytes[24] == 0x01 && bytes[25] == 0x2A => {
                Some(((le16(&bytes[26..28]) & 0x3FFF) as u32, (le16(&bytes[28..30]) & 0x3FFF) as u32))
            }
            _ => None,
        };
    }

    if bytes.starts_with(&[0xFF, 0xD8]) {
        let mut i = 2usize;
        while i + 9 < bytes.len() {
            if bytes[i] != 0xFF { i += 1; continue; }
            let marker = bytes[i + 1];
            // Fuellbytes und Marker ohne Nutzlast ueberspringen.
            if marker == 0xFF { i += 1; continue; }
            if marker == 0x01 || (0xD0..=0xD9).contains(&marker) { i += 2; continue; }
            let len = be16(&bytes[i + 2..i + 4]) as usize;
            let is_sof = matches!(marker, 0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF);
            if is_sof {
                return Some((be16(&bytes[i + 7..i + 9]) as u32, be16(&bytes[i + 5..i + 7]) as u32));
            }
            if len < 2 { return None; }
            i += 2 + len;
        }
    }
    None
}

// ══════════════════════════════════════════════════════════════════
// YOLO: LESEN UND SCHREIBEN
// ══════════════════════════════════════════════════════════════════

/// Liest eine YOLO-Labeldatei. Segmentierungszeilen (Polygone) bekommen die
/// umschliessende Box — dasselbe Verhalten wie im Labor, damit ein Dataset
/// nicht je nach Ansicht anders aussieht.
pub fn parse_yolo_label(text: &str) -> Vec<BoxAnn> {
    let mut out = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 5 { continue; }
        let Ok(cls) = parts[0].parse::<f64>() else { continue; };
        let nums: Vec<f64> = parts[1..].iter().filter_map(|p| p.parse::<f64>().ok()).collect();
        if nums.len() != parts.len() - 1 { continue; }
        let cls = cls as usize;
        if nums.len() == 4 {
            out.push(BoxAnn { cls, x: nums[0], y: nums[1], w: nums[2], h: nums[3] });
        } else if nums.len() >= 6 && nums.len() % 2 == 0 {
            let xs: Vec<f64> = nums.iter().step_by(2).copied().collect();
            let ys: Vec<f64> = nums.iter().skip(1).step_by(2).copied().collect();
            let (x0, x1) = (xs.iter().cloned().fold(f64::MAX, f64::min), xs.iter().cloned().fold(f64::MIN, f64::max));
            let (y0, y1) = (ys.iter().cloned().fold(f64::MAX, f64::min), ys.iter().cloned().fold(f64::MIN, f64::max));
            out.push(BoxAnn { cls, x: (x0 + x1) / 2.0, y: (y0 + y1) / 2.0, w: x1 - x0, h: y1 - y0 });
        }
    }
    out
}

/// Moegliche Labeldateien zu einem Bild — Ultralytics legt sie in einem
/// Geschwisterordner "labels" ab, manche Datensaetze direkt daneben.
pub fn label_paths_for_image(image: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    out.push(image.with_extension("txt"));
    let comps: Vec<String> = image.components()
        .map(|c| c.as_os_str().to_string_lossy().to_string()).collect();
    if let Some(pos) = comps.iter().rposition(|c| c.eq_ignore_ascii_case("images")) {
        let mut swapped = comps.clone();
        swapped[pos] = "labels".to_string();
        let mut p = PathBuf::from(swapped.join(std::path::MAIN_SEPARATOR_STR));
        p.set_extension("txt");
        out.push(p);
    }
    out
}

/// Schreibt die Klassen-IDs einer Labeldatei auf die Klassen des Projekts um.
///
/// Abgebildet wird ueber den **Namen**, nie ueber die Zahl: die 0 der Quelle
/// und die 0 des Projekts meinen im Regelfall verschiedene Dinge. Namen, die
/// das Projekt noch nicht kennt, werden angehaengt.
///
/// IDs jenseits der Namensliste bekommen einen Platzhalter und werden gemeldet
/// — stillschweigend verschwinden darf keine Box.
pub fn remap_boxes(
    boxes: &[BoxAnn], source_names: &[String], project_classes: &mut Vec<String>,
) -> (Vec<BoxAnn>, Vec<String>, Vec<usize>) {
    let mut out = Vec::with_capacity(boxes.len());
    let mut added = Vec::new();
    let mut unknown = Vec::new();
    for b in boxes {
        let name = match source_names.get(b.cls) {
            Some(n) => n.clone(),
            None => {
                if !unknown.contains(&b.cls) { unknown.push(b.cls); }
                format!("Klasse {}", b.cls)
            }
        };
        let cls = match class_index_for(&name, project_classes) {
            Some(i) => i,
            None => {
                project_classes.push(name.clone());
                added.push(name);
                project_classes.len() - 1
            }
        };
        out.push(BoxAnn { cls, ..*b });
    }
    (out, added, unknown)
}

/// Klassennamen aus classes.txt / obj.names / data.yaml des Quellordners.
/// FrameTrain haelt keine Klassenliste vor — sie kommt immer aus den Daten.
pub fn read_source_classes(dir: &Path) -> Vec<String> {
    for name in ["classes.txt", "obj.names"] {
        if let Ok(text) = fs::read_to_string(dir.join(name)) {
            let names: Vec<String> = text.lines().map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty()).collect();
            if !names.is_empty() { return names; }
        }
    }
    for name in ["data.yaml", "dataset.yaml"] {
        if let Ok(text) = fs::read_to_string(dir.join(name)) {
            let names = class_names_from_yaml(&text);
            if !names.is_empty() { return names; }
        }
    }
    vec![]
}

/// names aus einer data.yaml — sowohl `names: [a, b]` als auch die Listen- und
/// Mapping-Schreibweise ueber mehrere Zeilen.
pub fn class_names_from_yaml(text: &str) -> Vec<String> {
    let mut map: HashMap<usize, String> = HashMap::new();
    let mut seq: Vec<String> = Vec::new();
    let mut in_names = false;
    for raw in text.lines() {
        let line = raw.trim_end();
        let trimmed = line.trim();
        if trimmed.starts_with('#') { continue; }
        if let Some(rest) = trimmed.strip_prefix("names:") {
            in_names = true;
            let rest = rest.trim();
            if rest.starts_with('[') {
                let inner = rest.trim_start_matches('[').trim_end_matches(']');
                for part in inner.split(',') {
                    let v = part.trim().trim_matches(|c| c == '\'' || c == '"').to_string();
                    if !v.is_empty() { seq.push(v); }
                }
                in_names = false;
            }
            continue;
        }
        if !in_names { continue; }
        // Ende des Blocks: eine Zeile ohne Einrueckung, die nicht zur Liste gehoert.
        if !line.starts_with(' ') && !line.starts_with('-') && !trimmed.is_empty() { break; }
        if let Some(item) = trimmed.strip_prefix("- ") {
            seq.push(item.trim().trim_matches(|c| c == '\'' || c == '"').to_string());
            continue;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if let Ok(idx) = k.trim().parse::<usize>() {
                map.insert(idx, v.trim().trim_matches(|c| c == '\'' || c == '"').to_string());
            }
        }
    }
    if !map.is_empty() {
        let max = map.keys().max().copied().unwrap_or(0);
        return (0..=max).map(|i| map.get(&i).cloned().unwrap_or_else(|| format!("Klasse {}", i))).collect();
    }
    seq
}

// ══════════════════════════════════════════════════════════════════
// PROJEKTE
// ══════════════════════════════════════════════════════════════════

fn load_project(dir: &Path) -> Result<StudioProject, String> {
    let text = fs::read_to_string(dir.join("project.json"))
        .map_err(|e| format!("project.json: {}", e))?;
    serde_json::from_str(&text).map_err(|e| format!("project.json unlesbar: {}", e))
}

fn save_project(dir: &Path, p: &StudioProject) -> Result<(), String> {
    fs::write(dir.join("project.json"),
        serde_json::to_string_pretty(p).map_err(|e| format!("JSON: {}", e))?)
        .map_err(|e| format!("project.json schreiben: {}", e))
}

#[tauri::command]
pub async fn studio_list_projects(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
) -> Result<Vec<StudioProjectView>, String> {
    let user_id = get_user_id(&state)?;
    let root = studio_dir(&app_handle, &user_id)?;
    let mut out: Vec<StudioProjectView> = Vec::new();
    let Ok(entries) = fs::read_dir(&root) else { return Ok(out); };
    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.is_dir() { continue; }
        let Ok(project) = load_project(&dir) else { continue; };
        let samples: Vec<StudioSample> = load_samples(&dir).into_iter()
            .filter(|s| s.meta.augmented_from.is_none()).collect();
        out.push(StudioProjectView {
            sample_count:    samples.len(),
            confirmed_count: samples.iter().filter(|s| s.status == "confirmed").count(),
            project,
        });
    }
    out.sort_by(|a, b| b.project.updated_at.cmp(&a.project.updated_at));
    Ok(out)
}

#[tauri::command]
pub async fn studio_create_project(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    name: String, modality: String, task: Option<String>, target_format: String,
    classes: Vec<String>,
) -> Result<StudioProject, String> {
    let name = name.trim().to_string();
    if name.is_empty() { return Err("Name fehlt".to_string()); }
    let user_id = get_user_id(&state)?;
    let root = studio_dir(&app_handle, &user_id)?;
    let id = format!("sp_{}", &uuid::Uuid::new_v4().to_string().replace('-', "")[..12]);
    let dir = root.join(&id);
    fs::create_dir_all(dir.join("media")).map_err(|e| format!("mkdir: {}", e))?;
    fs::create_dir_all(dir.join("exports")).map_err(|e| format!("mkdir: {}", e))?;
    let now = Utc::now().to_rfc3339();
    let project = StudioProject {
        id, name, modality, target_format,
        // Ohne Angabe bleibt es bei Boxen — so verhalten sich Projekte aus
        // der Zeit vor den Textmodalitaeten unveraendert.
        task: task.unwrap_or_else(|| "bbox".to_string()),
        classes: regeln::klassen_eindeutig(classes),
        created_at: now.clone(), updated_at: now,
    };
    save_project(&dir, &project)?;
    Ok(project)
}

#[tauri::command]
pub async fn studio_update_project(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    project_id: String, name: Option<String>, classes: Option<Vec<String>>,
) -> Result<StudioProject, String> {
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    let mut project = load_project(&dir)?;
    if let Some(n) = name {
        let n = n.trim().to_string();
        if n.is_empty() { return Err("Name fehlt".to_string()); }
        project.name = n;
    }
    if let Some(c) = classes {
        let cleaned: Vec<String> = c.into_iter().map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
        // Eine Klasse zu entfernen wuerde alle Boxen dahinter auf die falsche
        // Klasse schieben, weil YOLO ueber den Index geht. Daher nur anhaengen,
        // umbenennen und umsortieren — und die Labels ziehen mit.
        let boxen = project.modality == "image" && project.task != "classify";
        regeln::klassen_umschreiben(&dir, boxen, &project.classes, &cleaned)?;
        project.classes = cleaned;
    }
    project.updated_at = Utc::now().to_rfc3339();
    save_project(&dir, &project)?;
    Ok(project)
}

#[tauri::command]
pub async fn studio_delete_project(
    app_handle: tauri::AppHandle, state: State<'_, AppState>, project_id: String,
) -> Result<(), String> {
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    fs::remove_dir_all(&dir).map_err(|e| format!("Loeschen: {}", e))
}

// ══════════════════════════════════════════════════════════════════
// IMPORT
// ══════════════════════════════════════════════════════════════════

const IMAGE_EXTS: &[&str] = &["jpg", "jpeg", "png", "bmp", "webp", "gif", "tif", "tiff"];

fn mime_for(ext: &str) -> String {
    match ext {
        "jpg" | "jpeg" => "image/jpeg",
        "png"          => "image/png",
        "bmp"          => "image/bmp",
        "webp"         => "image/webp",
        "gif"          => "image/gif",
        "tif" | "tiff" => "image/tiff",
        _              => "application/octet-stream",
    }.to_string()
}

/// Endung eines Bildes aus seinen ersten Bytes (nach image_dimensions geprueft).
fn image_ext_from_bytes(bytes: &[u8]) -> &'static str {
    match bytes.get(..4) {
        Some([0x89, b'P', b'N', b'G']) => "png",
        Some([0xFF, 0xD8, _, _])       => "jpg",
        Some([b'G', b'I', b'F', _])    => "gif",
        Some([b'B', b'M', _, _])       => "bmp",
        _                              => "webp",
    }
}

fn collect_images(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else { continue; };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name.starts_with('.') { continue; }
                stack.push(p);
            } else {
                let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
                if IMAGE_EXTS.contains(&ext.as_str()) { out.push(p); }
            }
        }
    }
    out.sort();
    out
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

/// Was liegt in dem Ordner? Wird vor dem Import gefragt, damit die Klassenfrage
/// geklaert ist, bevor 463 Bilder falsch beschriftet im Projekt landen.
#[tauri::command]
pub async fn studio_inspect_folder(source_path: String) -> Result<FolderInspection, String> {
    let src = Path::new(&source_path);
    if !src.is_dir() { return Err(format!("Ordner nicht gefunden: {}", source_path)); }
    let files = collect_images(src);
    if files.is_empty() { return Err("Keine Bilder in diesem Ordner gefunden".to_string()); }

    let source_classes = read_source_classes(src);
    let mut with_labels = 0usize;
    let mut max_class_id: Option<usize> = None;
    // Eine Stichprobe reicht, um die Frage zu beantworten; bei 50 000 Bildern
    // soll der Dialog nicht eine Minute auf sich warten lassen.
    for file in files.iter().take(500) {
        for lp in label_paths_for_image(file) {
            let Ok(text) = fs::read_to_string(&lp) else { continue; };
            let boxes = parse_yolo_label(&text);
            if boxes.is_empty() { break; }
            with_labels += 1;
            let hoechste = boxes.iter().map(|b| b.cls).max().unwrap_or(0);
            max_class_id = Some(max_class_id.map_or(hoechste, |m: usize| m.max(hoechste)));
            break;
        }
    }

    Ok(FolderInspection {
        images: files.len(),
        with_labels,
        needs_class_list: with_labels > 0 && source_classes.is_empty(),
        source_classes,
        max_class_id,
    })
}

/// Was liegt in einem Ordner — egal welche Datenart. Fuer KI-Clients: die
/// Werkbaenke wissen, was sie suchen, ein Assistent fragt erst nach.
#[derive(Debug, Clone, Serialize, Default)]
pub struct MediaInspection {
    pub images: usize,
    pub audio:  usize,
    pub video:  usize,
    pub texts:  usize,
    /// Bilder mit YOLO-Labeldatei.
    pub with_labels: usize,
    /// Audiodateien mit gleichnamiger .txt daneben.
    pub transcripts: usize,
    /// Klassen aus Unterordnern: Name -> Dateien.
    pub class_folders: std::collections::BTreeMap<String, usize>,
    pub source_classes: Vec<String>,
    pub max_class_id: Option<usize>,
    pub needs_class_list: bool,
}

pub fn inspect_media(src: &Path) -> Result<MediaInspection, String> {
    if !src.is_dir() { return Err(format!("Ordner nicht gefunden: {}", src.display())); }
    let bilder = collect_images(src);
    let audio = collect_audio(src);
    let videos = video::collect_videos(src);
    let mut r = MediaInspection { images: bilder.len(), audio: audio.len(), video: videos.len(), ..Default::default() };
    for f in bilder.iter().chain(&audio).chain(&videos) {
        if let Some(k) = klasse_aus_ordner(f, src) { *r.class_folders.entry(k).or_default() += 1; }
    }
    r.transcripts = audio.iter().filter(|a| transcript_for(a).is_some()).count();
    for f in bilder.iter().take(500) {
        for lp in label_paths_for_image(f) {
            let Ok(t) = fs::read_to_string(&lp) else { continue };
            let boxen = parse_yolo_label(&t);
            if let Some(m) = boxen.iter().map(|b| b.cls).max() {
                r.with_labels += 1;
                r.max_class_id = Some(r.max_class_id.map_or(m, |x: usize| x.max(m)));
            }
            break;
        }
    }
    // Labelordner sind keine Klassen.
    if r.with_labels > 0 { r.class_folders.clear(); }
    // .txt neben Bildern sind Labels, neben Audio Transkripte — als Texte
    // zaehlen sie nur, wenn sonst nichts da ist.
    if bilder.is_empty() && audio.is_empty() && videos.is_empty() {
        let q = textquelle::lesen(src, None, None, false)?;
        r.texts = q.rows.len();
        for row in &q.rows {
            if let Some(l) = &row.label { *r.class_folders.entry(l.clone()).or_default() += 1; }
        }
    }
    r.source_classes = read_source_classes(src);
    r.needs_class_list = r.with_labels > 0 && r.source_classes.is_empty();
    if r.images + r.audio + r.video + r.texts == 0 {
        return Err("In diesem Ordner liegen keine Bilder, Audio-, Video- oder Textdateien".to_string());
    }
    Ok(r)
}

#[tauri::command]
pub async fn studio_inspect_media(source_path: String) -> Result<MediaInspection, String> {
    inspect_media(Path::new(&source_path))
}

/// Klassennamen eines trainierten Modells, in der Reihenfolge seiner IDs.
///
/// Der einzige verlaessliche Weg zu den Namen eines fremden Label-Ordners:
/// das Modell, mit dem er entstanden ist, traegt sie im Checkpoint.
#[tauri::command]
pub async fn studio_model_classes(
    app_handle: tauri::AppHandle, version_id: String,
) -> Result<Vec<String>, String> {
    let (server, classes, _) = start_inference_server(&app_handle, &version_id)?;
    server.shutdown();
    Ok(classes)
}

#[tauri::command]
pub async fn studio_import_folder(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    project_id: String, source_path: String,
    label_classes: Option<Vec<String>>, ignore_labels: bool,
    // Einzelne Dateien statt eines Ordners (ins Fenster gezogen).
    files: Option<Vec<String>>,
) -> Result<ImportReport, String> {
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    let mut project = load_project(&dir)?;
    regeln::medium_pruefen(&project, "image")?;
    let src = Path::new(&source_path);

    let (files, lose) = ablage::quellen(&source_path, files, IMAGE_EXTS, collect_images)?;
    if files.is_empty() { return Err("Keine Bilder in diesem Ordner gefunden".to_string()); }

    let existing = load_samples(&dir);
    let mut known: std::collections::HashSet<String> =
        existing.iter().map(|s| s.media.clone()).collect();

    // Zu welcher Liste gehoeren die Zahlen in den Labeldateien? Vorrang hat,
    // was der Aufrufer mitgibt (aus einem Modell oder von Hand), sonst die
    // Liste im Ordner selbst.
    let source_classes: Vec<String> = label_classes
        .filter(|c| !c.is_empty())
        .unwrap_or_else(|| if lose { vec![] } else { read_source_classes(src) });

    let klassifikation = project.task == "classify";

    // Labels ohne Namensliste: nicht raten. Eine 0 in der Labeldatei ist eine
    // Aussage ueber eine fremde Klassenliste — fehlt sie, fehlt die Bedeutung.
    if !ignore_labels && !klassifikation && source_classes.is_empty() {
        let hat_labels = files.iter().take(200).any(|f| {
            label_paths_for_image(f).iter().any(|lp| {
                fs::read_to_string(lp).map(|t| !parse_yolo_label(&t).is_empty()).unwrap_or(false)
            })
        });
        if hat_labels {
            return Err("Der Ordner bringt Labeldateien mit, aber keine Klassenliste. \
                Die Zahlen darin sagen allein nicht, welche Klasse gemeint ist. \
                Bitte die Liste angeben — aus einem trainierten Modell oder von Hand — \
                oder die Labels beim Import weglassen.".to_string());
        }
    }

    let mut classes_added: Vec<String> = Vec::new();
    if project.classes.is_empty() && !source_classes.is_empty() && !klassifikation {
        project.classes = source_classes.clone();
        classes_added = source_classes.clone();
    }

    let mut report = ImportReport { added: 0, duplicates: 0, unreadable: 0, with_labels: 0,
        classes_added: vec![], unknown_ids: vec![], labels_ignored: 0 };
    let now = Utc::now().to_rfc3339();
    let total = files.len();

    for (i, file) in files.iter().enumerate() {
        if i % 25 == 0 {
            let _ = app_handle.emit("studio-import-progress", serde_json::json!({
                "project_id": project_id, "current": i, "total": total,
            }));
        }
        let Ok(bytes) = fs::read(file) else { report.unreadable += 1; continue; };
        let Some((w, h)) = image_dimensions(&bytes) else { report.unreadable += 1; continue; };
        let ext = file.extension().and_then(|e| e.to_str()).unwrap_or("bin").to_lowercase();
        let hash = sha256_hex(&bytes);
        let rel = format!("{}/{}.{}", &hash[..2], &hash, ext);
        if known.contains(&rel) { report.duplicates += 1; continue; }

        let target = dir.join("media").join(&rel);
        if let Some(parent) = target.parent() { fs::create_dir_all(parent).ok(); }
        if !target.exists() {
            fs::write(&target, &bytes).map_err(|e| format!("Kopieren: {}", e))?;
        }

        // Liegt eine YOLO-Labeldatei daneben, ist das Bild bereits gelabelt.
        // Ein halb fertiges Dataset laesst sich damit weiterbearbeiten, statt
        // bei null anzufangen.
        // Bild-Klassifikation: der Ordnername ist die Klasse, Boxen gibt es nicht.
        if klassifikation {
            let label = if ignore_labels || lose { None } else {
                klasse_aus_ordner(file, src).map(|l| match class_index_for(&l, &project.classes) {
                    Some(idx) => project.classes[idx].clone(),
                    None => { project.classes.push(l.clone()); classes_added.push(l.clone()); l }
                })
            };
            if label.is_some() { report.with_labels += 1; }
            append_jsonl(&samples_path(&dir), &StudioSample {
                id: format!("s_{}", &uuid::Uuid::new_v4().to_string().replace('-', "")[..10]),
                media: rel.clone(), mime: mime_for(&ext), content: None,
                status: if label.is_some() { "confirmed".to_string() } else { "new".to_string() },
                ann: Annotation { confidence: None, boxes: vec![], label, target: None },
                src: SampleSource { page: None, kind: "import".to_string(),
                    origin: Some(file.to_string_lossy().to_string()), license: None, at: now.clone() },
                meta: SampleMeta { start: None, end: None, w, h, group: None, ..Default::default() },
                abs_path: String::new(), doubt: None,
            })?;
            known.insert(rel);
            report.added += 1;
            continue;
        }

        let mut roh: Vec<BoxAnn> = Vec::new();
        for lp in label_paths_for_image(file) {
            if let Ok(text) = fs::read_to_string(&lp) {
                roh = parse_yolo_label(&text);
                break;
            }
        }
        if ignore_labels && !roh.is_empty() {
            report.labels_ignored += 1;
            roh.clear();
        }

        // Umschreiben ueber die Namen. Ohne Namensliste waere die Zahl in der
        // Labeldatei eine Behauptung ueber eine fremde Klassenliste.
        let (boxes, neu, unbekannt) = remap_boxes(&roh, &source_classes, &mut project.classes);
        classes_added.extend(neu);
        for id in unbekannt {
            if !report.unknown_ids.contains(&id) { report.unknown_ids.push(id); }
        }

        let has_labels = !boxes.is_empty();
        if has_labels { report.with_labels += 1; }

        let sample = StudioSample {
            id: format!("s_{}", &uuid::Uuid::new_v4().to_string().replace('-', "")[..10]),
            media: rel.clone(),
            mime: mime_for(&ext),
            content: None,
            status: if has_labels { "confirmed".to_string() } else { "new".to_string() },
            ann: Annotation { confidence: None, boxes, label: None, target: None },
            src: SampleSource { page: None,
                kind: "import".to_string(),
                origin: Some(file.to_string_lossy().to_string()),
                license: None,
                at: now.clone(),
            },
            meta: SampleMeta { start: None, end: None, w, h, group: None, ..Default::default() },
            abs_path: String::new(),
            doubt: None,
        };
        append_jsonl(&samples_path(&dir), &sample)?;
        known.insert(rel);
        report.added += 1;
    }

    report.classes_added = classes_added;
    project.updated_at = Utc::now().to_rfc3339();
    save_project(&dir, &project)?;
    let _ = app_handle.emit("studio-import-progress", serde_json::json!({
        "project_id": project_id, "current": total, "total": total, "done": true,
    }));
    Ok(report)
}

/// Pfad zum Skript, das Einzelbilder aus einem Video schreibt.
fn frames_script(app_handle: &tauri::AppHandle) -> Result<PathBuf, String> {
    studio_script(app_handle, "extract_frames.py")
}

/// Ein Hilfsskript aus python/studio — im Bundle, sonst im Quellbaum.
fn studio_script(app_handle: &tauri::AppHandle, datei: &str) -> Result<PathBuf, String> {
    let rel = Path::new("python").join("studio").join(datei);
    let kandidaten = [
        app_handle.path().resource_dir().ok().map(|p| p.join(&rel)),
        Some(PathBuf::from("src-tauri").join(&rel)),
        Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(&rel)),
    ];
    for p in kandidaten.into_iter().flatten() {
        if p.exists() { return Ok(p); }
    }
    Err(format!("{} nicht gefunden", datei))
}

/// Einzelbilder aus einem Video ins Projekt holen.
///
/// Jedes Bild bekommt das Video als Gruppe. Beim Export bleibt eine Gruppe
/// zusammen — sonst pruefte das Training gegen fast dieselben Bilder, mit
/// denen es gelernt hat.
#[tauri::command]
pub async fn studio_import_video(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    project_id: String, video_path: String, every_n: usize, max_frames: usize,
) -> Result<ImportReport, String> {
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    let mut project = load_project(&dir)?;
    regeln::medium_pruefen(&project, "image")?;
    let video = PathBuf::from(&video_path);
    if !video.is_file() { return Err(format!("Video nicht gefunden: {}", video_path)); }

    let gruppe = video.file_stem().map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "video".to_string());
    let tmp = app_handle.path().app_data_dir()
        .map_err(|e| format!("AppDataDir: {}", e))?
        .join("tmp").join(format!("frames_{}", &uuid::Uuid::new_v4().to_string().replace('-', "")[..12]));
    fs::create_dir_all(&tmp).map_err(|e| format!("Zwischenordner: {}", e))?;

    let script = frames_script(&app_handle)?;
    let python = crate::python_env::resolve_python();
    let mut child = Command::new(&python).no_window().python_utf8()
        .arg(script.to_string_lossy().to_string())
        .arg("--video").arg(&video_path)
        .arg("--out-dir").arg(tmp.to_string_lossy().to_string())
        .arg("--every-n").arg(every_n.max(1).to_string())
        .arg("--max-frames").arg(max_frames.clamp(1, 20000).to_string())
        .stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Bildextraktion ließ sich nicht starten: {}", e))?;

    if let Some(err) = child.stderr.take() {
        std::thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                eprintln!("[StudioFrames] {}", line);
            }
        });
    }

    let mut fehler: Option<String> = None;
    if let Some(out) = child.stdout.take() {
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            let Ok(v) = serde_json::from_str::<serde_json::Value>(line.trim()) else { continue };
            match v.get("type").and_then(|t| t.as_str()) {
                Some("progress") => {
                    let _ = app_handle.emit("studio-import-progress", serde_json::json!({
                        "project_id": project_id,
                        "current": v.get("current").and_then(|x| x.as_u64()).unwrap_or(0),
                        "total": v.get("total").and_then(|x| x.as_u64()).unwrap_or(0),
                    }));
                }
                Some("error") => {
                    fehler = Some(v.get("message").and_then(|m| m.as_str())
                        .unwrap_or("Bildextraktion fehlgeschlagen").to_string());
                }
                _ => {}
            }
        }
    }
    let _ = child.wait();
    if let Some(msg) = fehler {
        let _ = fs::remove_dir_all(&tmp);
        return Err(msg);
    }

    // Die geschriebenen Bilder wie einen Ordnerimport aufnehmen, nur ohne
    // Labelsuche — frische Einzelbilder bringen keine mit.
    let files = collect_images(&tmp);
    let existing = load_samples(&dir);
    let mut known: std::collections::HashSet<String> =
        existing.iter().map(|s| s.media.clone()).collect();
    let mut report = ImportReport { added: 0, duplicates: 0, unreadable: 0, with_labels: 0,
        classes_added: vec![], unknown_ids: vec![], labels_ignored: 0 };
    let now = Utc::now().to_rfc3339();

    for file in &files {
        let Ok(bytes) = fs::read(file) else { report.unreadable += 1; continue; };
        let Some((w, h)) = image_dimensions(&bytes) else { report.unreadable += 1; continue; };
        let hash = sha256_hex(&bytes);
        let rel = format!("{}/{}.jpg", &hash[..2], &hash);
        if known.contains(&rel) { report.duplicates += 1; continue; }

        let target = dir.join("media").join(&rel);
        if let Some(parent) = target.parent() { fs::create_dir_all(parent).ok(); }
        if !target.exists() {
            fs::write(&target, &bytes).map_err(|e| format!("Kopieren: {}", e))?;
        }

        append_jsonl(&samples_path(&dir), &StudioSample {
            id: format!("s_{}", &uuid::Uuid::new_v4().to_string().replace('-', "")[..10]),
            media: rel.clone(),
            mime: "image/jpeg".to_string(),
            content: None,
            status: "new".to_string(),
            ann: Annotation::default(),
            src: SampleSource { page: None,
                kind: "video".to_string(),
                origin: Some(format!("{} ({})", video_path,
                    file.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default())),
                license: None,
                at: now.clone(),
            },
            meta: SampleMeta { start: None, end: None, w, h, group: Some(gruppe.clone()), ..Default::default() },
            abs_path: String::new(),
            doubt: None,
        })?;
        known.insert(rel);
        report.added += 1;
    }

    let _ = fs::remove_dir_all(&tmp);
    project.updated_at = Utc::now().to_rfc3339();
    save_project(&dir, &project)?;
    let _ = app_handle.emit("studio-import-progress", serde_json::json!({
        "project_id": project_id, "current": files.len(), "total": files.len(), "done": true,
    }));
    Ok(report)
}

// ══════════════════════════════════════════════════════════════════
// SAMPLES
// ══════════════════════════════════════════════════════════════════

#[tauri::command]
pub async fn studio_list_samples(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    project_id: String, status: Option<String>, offset: usize, limit: usize,
) -> Result<SamplePage, String> {
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    repair_audio_exts(&dir);
    if let Ok(mut project) = load_project(&dir) { let _ = regeln::paare_reparieren(&dir, &mut project); }
    let media_dir = dir.join("media");
    let all = load_samples(&dir);
    let doubts = load_doubts(&dir);
    // Augmentierte Kopien stehen nicht in der Warteschlange — dort wird
    // gelabelt, und eine Kopie labelt man nicht, man erzeugt sie neu. Sie
    // haben einen eigenen Filter.
    if status.as_deref() == Some("augmented") {
        let kopien: Vec<&StudioSample> = all.iter().filter(|s| s.meta.augmented_from.is_some()).collect();
        let total = kopien.len();
        let items = kopien.into_iter().skip(offset).take(limit.clamp(1, 500)).map(|s| {
            let mut c = s.clone();
            c.abs_path = media_dir.join(&s.media).to_string_lossy().to_string();
            c
        }).collect();
        return Ok(SamplePage { total, items });
    }
    let all: Vec<StudioSample> = all.into_iter().filter(|s| s.meta.augmented_from.is_none()).collect();
    let filtered: Vec<&StudioSample> = match status.as_deref() {
        None | Some("") | Some("all") => all.iter().collect(),
        Some("open") => all.iter().filter(|s| s.status == "new" || s.status == "suggested").collect(),
        Some("doubt") => all.iter().filter(|s| doubts.contains_key(&s.id)).collect(),
        Some("uncertain") => unsicherste_zuerst(&all),
        Some(st) => all.iter().filter(|s| s.status == st).collect(),
    };
    let total = filtered.len();
    let items = filtered.into_iter().skip(offset).take(limit.clamp(1, 500))
        .map(|s| {
            let mut c = s.clone();
            c.abs_path = media_dir.join(&s.media).to_string_lossy().to_string();
            c.doubt = doubts.get(&s.id).cloned();
            c
        })
        .collect();
    Ok(SamplePage { total, items })
}

/// Aktives Lernen: die Vorschlaege, bei denen das Modell am wenigsten sicher
/// war, zuerst. Dort traegt ein Mensch am meisten bei — ein Vorschlag mit 98 %
/// ist fast immer richtig, einer mit 31 % oft nicht. Vorschlaege ohne
/// Sicherheitswert (aeltere Laeufe) kommen ans Ende.
fn unsicherste_zuerst(all: &[StudioSample]) -> Vec<&StudioSample> {
    let mut v: Vec<&StudioSample> = all.iter().filter(|s| s.status == "suggested").collect();
    v.sort_by(|a, b| {
        let ka = a.ann.confidence.unwrap_or(f64::INFINITY);
        let kb = b.ann.confidence.unwrap_or(f64::INFINITY);
        ka.partial_cmp(&kb).unwrap_or(std::cmp::Ordering::Equal)
    });
    v
}

/// Klasse aus dem Ordner, in dem eine Datei liegt — "Ordnername = Klasse".
/// Split-Ordner (train, val, test) sind keine Klasse; liegt die Datei direkt
/// im gewaehlten Ordner, hat sie keine.
fn klasse_aus_ordner(datei: &Path, wurzel: &Path) -> Option<String> {
    let parent = datei.parent().filter(|p| *p != wurzel)?;
    let name = parent.file_name()?.to_string_lossy().to_string();
    let klein = name.to_lowercase();
    if ["train", "training", "val", "valid", "validation", "test", "testing", "dev", "images"]
        .contains(&klein.as_str()) { return None; }
    Some(name)
}

#[tauri::command]
pub async fn studio_set_annotation(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    project_id: String, sample_id: String, boxes: Option<Vec<BoxAnn>>, status: String,
    label: Option<String>, target: Option<String>,
    // true (MCP): was nicht angegeben ist, bleibt wie es ist.
    keep: Option<bool>,
) -> Result<(), String> {
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    let project = load_project(&dir)?;
    let event = regeln::annotation_ereignis(&dir, &project, &sample_id,
        regeln::Wunsch { status, boxes, label, target, keep: keep.unwrap_or(false) })?;
    let sid = event.sample_id.clone();
    append_jsonl(&events_path(&dir), &event)?;
    maybe_compact(&dir)?;
    // Eine Entscheidung des Menschen erledigt den Zweifel der Modellpruefung.
    // Vorher blieb er stehen und studio_stats meldete ihn weiter (Benchmark 09.11.).
    let mut doubts = load_doubts(&dir);
    if doubts.remove(&sid).is_some() { save_doubts(&dir, &doubts)?; }
    Ok(())
}

#[tauri::command]
pub async fn studio_stats(
    app_handle: tauri::AppHandle, state: State<'_, AppState>, project_id: String,
) -> Result<StudioStats, String> {
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    let project = load_project(&dir)?;
    Ok(compute_stats(&project, &load_samples(&dir), load_doubts(&dir).len()))
}

/// Die Zahlen rechts in der Werkbank. Das Frontend fuehrt sie nach jeder
/// Aenderung selbst nach (studioStats.ts) und muss dabei genau so zaehlen.
fn compute_stats(project: &StudioProject, samples: &[StudioSample], doubts: usize) -> StudioStats {
    // Nur Boxenprojekte kennen "bestaetigt, aber leer". Bei Klassifikation
    // (Bild, Video) haengt am Sample ein Label, nie eine Box.
    let bild = project.modality == "image" && project.task != "classify";
    let mut stats = StudioStats {
        total: samples.len(), new: 0, suggested: 0, confirmed: 0, skipped: 0,
        boxes_total: 0, per_class: vec![0; project.classes.len()], empty_confirmed: 0,
        incomplete: 0, doubts, augmented: 0,
    };
    for s in samples {
        // Kopien zaehlen nur als Kopien: "120 von 480 bestaetigt" hiesse sonst,
        // es sei noch viel zu tun, obwohl nur Abwandlungen dazukamen.
        if s.meta.augmented_from.is_some() { stats.augmented += 1; stats.total -= 1; continue; }
        match s.status.as_str() {
            "new"       => stats.new += 1,
            "suggested" => stats.suggested += 1,
            "confirmed" => stats.confirmed += 1,
            "skipped"   => stats.skipped += 1,
            _ => {}
        }
        // "Bestaetigt ohne Box" ist nur bei Bildern ein Hinweis; ein Text
        // hat nie Boxen und waere sonst immer "leer".
        if bild && s.status == "confirmed" && s.ann.boxes.is_empty() { stats.empty_confirmed += 1; }
        if s.status == "confirmed" && !regeln::exportierbar(project, s) { stats.incomplete += 1; }
        for b in &s.ann.boxes {
            stats.boxes_total += 1;
            if b.cls < stats.per_class.len() { stats.per_class[b.cls] += 1; }
        }
        // Bei Text und Audio ist die Verteilung der Labels das, worauf es
        // ankommt. Gezaehlt wird nur Bestaetigtes — ein Modellvorschlag ist
        // noch keine Aussage darueber, wie ausgewogen der Datensatz ist.
        if s.status == "confirmed" {
            if let Some(i) = s.ann.label.as_deref().and_then(|l| class_index_for(l, &project.classes)) {
                stats.per_class[i] += 1;
            }
        }
    }
    stats
}

// ══════════════════════════════════════════════════════════════════
// TEXT
//
// Texte liegen nicht als Datei je Sample in media/, sondern in der Zeile
// selbst: eine CSV mit 20 000 Zeilen wuerde sonst 20 000 Dateien anlegen.
// Alles andere — Ereignisse, Status, Export, Statistik — ist dasselbe.
// ══════════════════════════════════════════════════════════════════

/// Zerlegt CSV-Text nach RFC 4180.
///
/// Selbst geschrieben, weil die Alternative eine weitere Abhaengigkeit waere
/// und der Fall klar umrissen ist: Anfuehrungszeichen schuetzen Kommas,
/// Zeilenumbrueche und verdoppelte Anfuehrungszeichen. Genau das produziert
/// auch der Export des Labors.
#[cfg(test)]
pub fn parse_csv(text: &str) -> Vec<Vec<String>> { parse_csv_mit(text, ',') }

/// Wie `parse_csv`, mit waehlbarem Trennzeichen ('\0' = eine Spalte).
pub fn parse_csv_mit(text: &str, trenner: char) -> Vec<Vec<String>> {
    let mut zeilen = Vec::new();
    let mut feld = String::new();
    let mut zeile: Vec<String> = Vec::new();
    let mut in_quotes = false;
    let mut chars = text.chars().peekable();

    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') { chars.next(); feld.push('"'); }
                else { in_quotes = false; }
            } else {
                feld.push(c);
            }
            continue;
        }
        match c {
            '"' if feld.is_empty() => in_quotes = true,
            c if c == trenner => zeile.push(std::mem::take(&mut feld)),
            '\r' => { if chars.peek() == Some(&'\n') { chars.next(); }
                      zeile.push(std::mem::take(&mut feld));
                      zeilen.push(std::mem::take(&mut zeile)); }
            '\n' => { zeile.push(std::mem::take(&mut feld));
                      zeilen.push(std::mem::take(&mut zeile)); }
            _ => feld.push(c),
        }
    }
    if !feld.is_empty() || !zeile.is_empty() {
        zeile.push(feld);
        zeilen.push(zeile);
    }
    // Leerzeilen am Ende sind kein Datensatz.
    zeilen.retain(|z| !(z.len() == 1 && z[0].trim().is_empty()));
    zeilen
}

/// Eine Textzeile aus der Quelle, noch ohne Projektbezug.
#[derive(Debug, Clone)]
pub struct TextRow {
    pub text:  String,
    pub label: Option<String>,
    pub origin: String,
}

/// Was eine Textquelle hergibt.
#[derive(Debug, Clone, Serialize)]
pub struct TextInspection {
    /// "csv" | "jsonl" | "folder"
    pub kind:       String,
    pub rows:       usize,
    /// Spaltennamen einer CSV, Schluessel einer JSONL — leer bei Ordnern.
    pub columns:    Vec<String>,
    /// Vorschlag, welche Spalte der Text ist.
    pub text_column:  Option<String>,
    /// Vorschlag, welche Spalte das Label ist.
    pub label_column: Option<String>,
    /// Die ersten Zeilen, damit man sieht, was ankommt.
    pub preview:    Vec<String>,
    /// Klassen, die in der Quelle vorkommen.
    pub labels:     Vec<String>,
    /// Die ersten Zeilen mit allen Spalten.
    pub samples:    Vec<Vec<String>>,
}

const TEXT_EXTS: &[&str] = &["txt", "md"];

#[tauri::command]
pub async fn studio_inspect_text(
    source_path: String, text_column: Option<String>, label_column: Option<String>, pairs: Option<bool>,
) -> Result<TextInspection, String> {
    let path = Path::new(&source_path);
    let paare = pairs.unwrap_or(false);
    if !path.exists() { return Err(format!("Nicht gefunden: {}", source_path)); }
    let q = textquelle::lesen(path, text_column.as_deref(), label_column.as_deref(), paare)?;
    if q.rows.is_empty() { return Err("Keine verwertbaren Texte gefunden".to_string()); }

    // Zieltexte sind keine Klassen — sie hier aufzuzaehlen, hiesse den halben
    // Datensatz als Klassenliste zu zeigen.
    let mut labels: Vec<String> = Vec::new();
    for r in q.rows.iter().filter(|_| !paare) {
        if let Some(l) = &r.label {
            if !labels.iter().any(|x| x.eq_ignore_ascii_case(l)) { labels.push(l.clone()); }
        }
    }
    labels.sort();

    Ok(TextInspection {
        preview: q.rows.iter().take(3)
            .map(|r| r.text.chars().take(140).collect::<String>()).collect(),
        rows: q.rows.len(),
        kind: q.kind, columns: q.spalten, labels,
        text_column: q.text_spalte, label_column: q.label_spalte,
        samples: q.proben,
    })
}

#[tauri::command]
pub async fn studio_import_text(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    project_id: String, source_path: String,
    text_column: Option<String>, label_column: Option<String>, ignore_labels: bool,
) -> Result<ImportReport, String> {
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    let mut project = load_project(&dir)?;
    regeln::medium_pruefen(&project, "text")?;
    let path = Path::new(&source_path);
    if !path.exists() { return Err(format!("Nicht gefunden: {}", source_path)); }

    let paare = project.task == "pairs";
    let textquelle::Quelle { kind, rows, .. } = textquelle::lesen(path, text_column.as_deref(), label_column.as_deref(), paare)?;
    if rows.is_empty() { return Err("Keine verwertbaren Texte gefunden".to_string()); }

    let existing = load_samples(&dir);
    // Gleicher Text zweimal ist auch hier ein Duplikat.
    let mut known: std::collections::HashSet<String> = existing.iter()
        .filter_map(|s| s.content.as_ref().map(|c| sha256_hex(c.as_bytes())))
        .collect();

    let mut report = ImportReport { added: 0, duplicates: 0, unreadable: 0, with_labels: 0,
        classes_added: vec![], unknown_ids: vec![], labels_ignored: 0 };
    let now = Utc::now().to_rfc3339();
    let total = rows.len();

    for (i, row) in rows.iter().enumerate() {
        if i % 100 == 0 {
            let _ = app_handle.emit("studio-import-progress", serde_json::json!({
                "project_id": project_id, "current": i, "total": total,
            }));
        }
        let hash = sha256_hex(row.text.as_bytes());
        if known.contains(&hash) { report.duplicates += 1; continue; }

        let mut label = row.label.clone();
        if ignore_labels && label.is_some() { report.labels_ignored += 1; label = None; }

        // In einem Paar-Projekt ist die zweite Spalte der Zieltext, keine
        // Klasse. Der Ordnername eines Textordners ist dort beides nicht.
        let target = if paare && kind != "folder" { label.take() } else { None };
        if paare { label = None; }

        // Klassen aus der Quelle uebernehmen — unter dem Namen, den das
        // Projekt schon fuehrt, damit "Spam" und "spam" nicht zweimal stehen.
        if let Some(l) = &label {
            match class_index_for(l, &project.classes) {
                Some(idx) => label = Some(project.classes[idx].clone()),
                None => {
                    project.classes.push(l.clone());
                    report.classes_added.push(l.clone());
                }
            }
        }
        let fertig = label.is_some() || target.is_some();
        if fertig { report.with_labels += 1; }

        append_jsonl(&samples_path(&dir), &StudioSample {
            id: format!("s_{}", &uuid::Uuid::new_v4().to_string().replace('-', "")[..10]),
            media: String::new(),
            mime: "text/plain".to_string(),
            content: Some(row.text.clone()),
            status: if fertig { "confirmed".to_string() } else { "new".to_string() },
            ann: Annotation { confidence: None, boxes: vec![], label, target },
            src: SampleSource { page: None,
                kind: "import".to_string(),
                origin: Some(row.origin.clone()),
                license: None,
                at: now.clone(),
            },
            meta: SampleMeta { start: None, end: None, w: 0, h: 0, group: None, ..Default::default() },
            abs_path: String::new(),
            doubt: None,
        })?;
        known.insert(hash);
        report.added += 1;
    }

    project.updated_at = Utc::now().to_rfc3339();
    save_project(&dir, &project)?;
    let _ = app_handle.emit("studio-import-progress", serde_json::json!({
        "project_id": project_id, "current": total, "total": total, "done": true,
    }));
    Ok(report)
}

// Web-Erfassung: eigenes Modul (studio_manager/web.rs).
pub mod web;
pub mod video;
pub mod quality;
pub mod transfer;
pub mod ablage;
pub mod regeln;
pub mod textquelle;
pub mod augmentieren;
#[cfg(test)]
use web::{robots_erlaubt, html_zu_text, ext_aus_typ};

// ══════════════════════════════════════════════════════════════════
// AUDIO
//
// Dieselbe Ablage wie Bilder: die Datei liegt inhaltsadressiert in media/,
// das Label in der Annotation. Unterschiedlich ist nur, was in der Mitte der
// Werkbank steht — ein Abspieler statt eines Bildes.
// ══════════════════════════════════════════════════════════════════

const AUDIO_EXTS: &[&str] = &["wav", "mp3", "flac", "ogg", "m4a", "aac", "webm", "aiff", "aif"];

/// Erkennt an den ersten Bytes, was wirklich in der Datei steht.
///
/// Der Name, den der Webview mitschickt, stimmt nicht: MediaRecorder liefert
/// auf macOS (WKWebView) MP4 und nennt es trotzdem webm, weil der Aufrufer es
/// so erwartet. Ein MP4 unter .webm kann weder der Abspieler in der Werkbank
/// noch der Dataset-Import spaeter oeffnen — dessen Audio-Liste kennt webm
/// nicht einmal. Also fragen wir die Datei selbst.
fn audio_ext_from_bytes(bytes: &[u8]) -> Option<&'static str> {
    let at = |off: usize, tag: &[u8]| {
        bytes.len() >= off + tag.len() && &bytes[off..off + tag.len()] == tag
    };
    if at(4, b"ftyp")                                       { return Some("m4a"); }
    if at(0, &[0x1A, 0x45, 0xDF, 0xA3])                     { return Some("webm"); }
    if at(0, b"OggS")                                       { return Some("ogg"); }
    if at(0, b"RIFF") && at(8, b"WAVE")                     { return Some("wav"); }
    if at(0, b"FORM") && (at(8, b"AIFF") || at(8, b"AIFC")) { return Some("aiff"); }
    if at(0, b"fLaC")                                       { return Some("flac"); }
    if at(0, b"ID3")                                        { return Some("mp3"); }
    if bytes.len() >= 2 && bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0 { return Some("mp3"); }
    None
}

/// Die ersten n Bytes einer Datei — mehr braucht die Erkennung nicht.
fn datei_kopf(p: &Path, n: usize) -> Option<Vec<u8>> {
    use std::io::Read;
    let mut f = fs::File::open(p).ok()?;
    let mut buf = vec![0u8; n];
    let gelesen = f.read(&mut buf).ok()?;
    buf.truncate(gelesen);
    Some(buf)
}

/// Einmal je Projekt: Aufnahmen unter falscher Endung richtigstellen.
///
/// Bis 1.2.93 hiess jede Aufnahme "webm", auch wenn MP4 darin lag. Wer damals
/// aufgenommen hat, hoert seine eigene Aufnahme sonst nie — deshalb benennen
/// wir die Dateien beim naechsten Oeffnen um, statt den Nutzer von vorne
/// anfangen zu lassen. Die Marke daneben verhindert, dass das bei jedem
/// Blaettern erneut ueber alle Dateien laeuft.
fn repair_audio_exts(dir: &Path) -> usize {
    let marke = dir.join(".medien_geprueft");
    if marke.exists() { return 0; }
    let media_dir = dir.join("media");
    let mut samples: Vec<StudioSample> = read_jsonl(&samples_path(dir));
    let mut korrigiert = 0usize;
    for s in samples.iter_mut() {
        if s.media.is_empty() || !s.mime.starts_with("audio/") { continue; }
        let alt = media_dir.join(&s.media);
        let Some(kopf) = datei_kopf(&alt, 16) else { continue };
        let Some(echt) = audio_ext_from_bytes(&kopf) else { continue };
        let ist = Path::new(&s.media).extension().and_then(|e| e.to_str()).unwrap_or("");
        if ist == echt { continue; }
        let neu_rel = Path::new(&s.media).with_extension(echt).to_string_lossy().to_string();
        if fs::rename(&alt, media_dir.join(&neu_rel)).is_ok() {
            s.media = neu_rel;
            s.mime = audio_mime(echt);
            korrigiert += 1;
        }
    }
    if korrigiert > 0 { let _ = write_jsonl(&samples_path(dir), &samples); }
    let _ = fs::write(&marke, b"1");
    korrigiert
}

fn audio_mime(ext: &str) -> String {
    match ext {
        "wav"          => "audio/wav",
        "mp3"          => "audio/mpeg",
        "flac"         => "audio/flac",
        "ogg"          => "audio/ogg",
        "m4a" | "aac"  => "audio/mp4",
        "webm"         => "audio/webm",
        "aiff" | "aif" => "audio/aiff",
        _              => "application/octet-stream",
    }.to_string()
}

// ══════════════════════════════════════════════════════════════════
// VIDEO — Erkennung an den Bytes
// ══════════════════════════════════════════════════════════════════

const VIDEO_EXTS: &[&str] = &["mp4", "mov", "m4v", "webm", "mkv", "avi"];

/// Was fuer ein Video in den Bytes steht. MP4 und MOV teilen sich den
/// ftyp-Kasten; "qt  " als Marke ist QuickTime. WebM und Matroska teilen sich
/// EBML, der Doctype sagt, welches.
fn video_ext_from_bytes(bytes: &[u8]) -> Option<&'static str> {
    let at = |off: usize, tag: &[u8]| {
        bytes.len() >= off + tag.len() && &bytes[off..off + tag.len()] == tag
    };
    if at(4, b"ftyp") { return Some(if at(8, b"qt  ") { "mov" } else { "mp4" }); }
    if at(0, &[0x1A, 0x45, 0xDF, 0xA3]) {
        let kopf = &bytes[..bytes.len().min(64)];
        let ist_webm = kopf.windows(4).any(|w| w == b"webm");
        return Some(if ist_webm { "webm" } else { "mkv" });
    }
    if at(0, b"RIFF") && at(8, b"AVI ") { return Some("avi"); }
    None
}

fn video_mime(ext: &str) -> String {
    match ext {
        "mp4" | "m4v" => "video/mp4",
        "mov"         => "video/quicktime",
        "webm"        => "video/webm",
        "mkv"         => "video/x-matroska",
        "avi"         => "video/x-msvideo",
        _             => "application/octet-stream",
    }.to_string()
}

fn collect_audio(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if !p.file_name().and_then(|n| n.to_str()).unwrap_or("").starts_with('.') {
                    stack.push(p);
                }
                continue;
            }
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
            if AUDIO_EXTS.contains(&ext.as_str()) { out.push(p); }
        }
    }
    out.sort();
    out
}

/// Findet den Transkript-Text zu einer Audiodatei: gleicher Name, .txt daneben.
fn transcript_for(audio: &Path) -> Option<String> {
    for ext in ["txt", "TXT"] {
        let p = audio.with_extension(ext);
        if let Ok(text) = fs::read_to_string(&p) {
            let text = text.trim().to_string();
            if !text.is_empty() { return Some(text); }
        }
    }
    None
}

#[tauri::command]
pub async fn studio_import_audio(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    project_id: String, source_path: String, ignore_labels: bool,
    // Einzelne Dateien statt eines Ordners (ins Fenster gezogen).
    files: Option<Vec<String>>,
) -> Result<ImportReport, String> {
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    let mut project = load_project(&dir)?;
    regeln::medium_pruefen(&project, "audio")?;
    let src = Path::new(&source_path);

    let (dateien, lose) = ablage::quellen(&source_path, files, AUDIO_EXTS, collect_audio)?;
    if dateien.is_empty() { return Err("Keine Audiodateien in diesem Ordner gefunden".to_string()); }

    let existing = load_samples(&dir);
    let mut known: std::collections::HashSet<String> =
        existing.iter().map(|s| s.media.clone()).collect();
    let transkript = project.task == "transcript";

    let mut report = ImportReport { added: 0, duplicates: 0, unreadable: 0, with_labels: 0,
        classes_added: vec![], unknown_ids: vec![], labels_ignored: 0 };
    let now = Utc::now().to_rfc3339();
    let total = dateien.len();

    for (i, datei) in dateien.iter().enumerate() {
        if i % 20 == 0 {
            let _ = app_handle.emit("studio-import-progress", serde_json::json!({
                "project_id": project_id, "current": i, "total": total,
            }));
        }
        let Ok(bytes) = fs::read(datei) else { report.unreadable += 1; continue; };
        if bytes.is_empty() { report.unreadable += 1; continue; }
        let ext = datei.extension().and_then(|e| e.to_str()).unwrap_or("wav").to_lowercase();
        let hash = sha256_hex(&bytes);
        let rel = format!("{}/{}.{}", &hash[..2], &hash, ext);
        if known.contains(&rel) { report.duplicates += 1; continue; }

        let ziel = dir.join("media").join(&rel);
        if let Some(parent) = ziel.parent() { fs::create_dir_all(parent).ok(); }
        if !ziel.exists() {
            fs::write(&ziel, &bytes).map_err(|e| format!("Kopieren: {}", e))?;
        }

        // Bei Transkription zaehlt die .txt daneben, bei Klassifikation der
        // Ordnername — dieselben Konventionen wie bei Bild und Text.
        let (mut label, mut target) = if transkript {
            (None, transcript_for(datei))
        } else {
            (if lose { None } else { klasse_aus_ordner(datei, src) }, None)
        };
        if ignore_labels { label = None; target = None; }

        if let Some(l) = &label {
            match class_index_for(l, &project.classes) {
                Some(idx) => label = Some(project.classes[idx].clone()),
                None => {
                    project.classes.push(l.clone());
                    report.classes_added.push(l.clone());
                }
            }
        }
        let fertig = label.is_some() || target.is_some();
        if fertig { report.with_labels += 1; }

        append_jsonl(&samples_path(&dir), &StudioSample {
            id: format!("s_{}", &uuid::Uuid::new_v4().to_string().replace('-', "")[..10]),
            media: rel.clone(),
            mime: audio_mime(&ext),
            content: None,
            status: if fertig { "confirmed".to_string() } else { "new".to_string() },
            ann: Annotation { confidence: None, boxes: vec![], label, target },
            src: SampleSource { page: None,
                kind: "import".to_string(),
                origin: Some(datei.to_string_lossy().to_string()),
                license: None,
                at: now.clone(),
            },
            meta: SampleMeta::default(),
            abs_path: String::new(),
            doubt: None,
        })?;
        known.insert(rel);
        report.added += 1;
    }

    project.updated_at = Utc::now().to_rfc3339();
    save_project(&dir, &project)?;
    let _ = app_handle.emit("studio-import-progress", serde_json::json!({
        "project_id": project_id, "current": total, "total": total, "done": true,
    }));
    Ok(report)
}

/// Eine Aufnahme aus der App ablegen.
#[tauri::command]
pub async fn studio_add_audio(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    project_id: String, bytes: Vec<u8>, ext: String, label: Option<String>,
) -> Result<ImportReport, String> {
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    let mut project = load_project(&dir)?;
    regeln::medium_pruefen(&project, "audio")?;
    if bytes.is_empty() { return Err("Die Aufnahme ist leer".to_string()); }

    let ext = ext.trim().trim_start_matches('.').to_lowercase();
    // Die Datei schlaegt den Namen: was der Webview "webm" nennt, ist auf
    // macOS MP4. Nur so liegt hinterher eine Endung im Projekt, die zum
    // Inhalt passt (siehe audio_ext_from_bytes).
    let ext = match audio_ext_from_bytes(&bytes) {
        Some(echt) => echt.to_string(),
        None if AUDIO_EXTS.contains(&ext.as_str()) => ext,
        None => "webm".to_string(),
    };
    let hash = sha256_hex(&bytes);
    let rel = format!("{}/{}.{}", &hash[..2], &hash, ext);

    let mut report = ImportReport { added: 0, duplicates: 0, unreadable: 0, with_labels: 0,
        classes_added: vec![], unknown_ids: vec![], labels_ignored: 0 };
    if load_samples(&dir).iter().any(|s| s.media == rel) {
        report.duplicates = 1;
        return Ok(report);
    }

    let ziel = dir.join("media").join(&rel);
    if let Some(parent) = ziel.parent() { fs::create_dir_all(parent).ok(); }
    fs::write(&ziel, &bytes).map_err(|e| format!("Speichern: {}", e))?;

    let label = match label.as_deref().map(str::trim).filter(|l| !l.is_empty()) {
        Some(l) => match class_index_for(l, &project.classes) {
            Some(i) => Some(project.classes[i].clone()),
            None => {
                project.classes.push(l.to_string());
                report.classes_added.push(l.to_string());
                Some(l.to_string())
            }
        },
        None => None,
    };
    if label.is_some() { report.with_labels += 1; }

    append_jsonl(&samples_path(&dir), &StudioSample {
        id: format!("s_{}", &uuid::Uuid::new_v4().to_string().replace('-', "")[..10]),
        media: rel,
        mime: audio_mime(&ext),
        content: None,
        status: if label.is_some() { "confirmed".to_string() } else { "new".to_string() },
        ann: Annotation { confidence: None, boxes: vec![], label, target: None },
        src: SampleSource { page: None,
            kind: "record".to_string(),
            origin: Some("Aufnahme".to_string()),
            license: None,
            at: Utc::now().to_rfc3339(),
        },
        meta: SampleMeta::default(),
        abs_path: String::new(),
        doubt: None,
    })?;
    report.added = 1;
    project.updated_at = Utc::now().to_rfc3339();
    save_project(&dir, &project)?;
    Ok(report)
}

// ══════════════════════════════════════════════════════════════════
// SELBST ERSTELLEN
//
// Nicht jeder Datensatz liegt schon irgendwo. Wer eine Klasse mit zwei
// Beispielen hat, braucht einen Weg, das dritte zu schreiben — ohne den Umweg
// ueber eine CSV in einem anderen Programm.
// ══════════════════════════════════════════════════════════════════

/// Texte von Hand anlegen. Mehrere auf einmal, weil man beim Schreiben selten
/// bei einem bleibt und eine eingefuegte Liste sonst Zeile fuer Zeile muesste.
// ══════════════════════════════════════════════════════════════════
// SAMPLES ENTFERNEN UND BEARBEITEN
//
// Beim Selbst-Erstellen entsteht auch Ausschuss: ein Tippfehler, ein
// schlechtes erzeugtes Beispiel, eine verpatzte Aufnahme. Ohne Entfernen
// wanderte all das in den Export.
// ══════════════════════════════════════════════════════════════════

/// Entfernt Samples aus dem Basiszustand. Ereignisse zu ihnen bleiben liegen,
/// werden beim Falten aber nicht mehr zugeordnet — und beim naechsten
/// Kompaktieren ohnehin verworfen. Eine Mediendatei wird nur geloescht, wenn
/// kein anderes Sample mehr auf sie zeigt.
fn remove_samples(dir: &Path, ids: &[String]) -> Result<usize, String> {
    let weg: std::collections::HashSet<&str> = ids.iter().map(String::as_str).collect();
    let alle: Vec<StudioSample> = read_jsonl(&samples_path(dir));
    // Augmentierte Kopien gehen mit ihrem Original: ohne es zeigen sie ein
    // Bild, das im Projekt nicht mehr vorkommt.
    let (raus, bleiben): (Vec<StudioSample>, Vec<StudioSample>) =
        alle.into_iter().partition(|s| weg.contains(s.id.as_str())
            || s.meta.augmented_from.as_deref().map(|o| weg.contains(o)).unwrap_or(false));
    if raus.is_empty() { return Ok(0); }
    write_jsonl(&samples_path(dir), &bleiben)?;

    let noch_benutzt: std::collections::HashSet<&str> =
        bleiben.iter().map(|s| s.media.as_str()).collect();
    for s in &raus {
        if !s.media.is_empty() && !noch_benutzt.contains(s.media.as_str()) {
            let _ = fs::remove_file(dir.join("media").join(&s.media));
            video::kopie_entfernen(dir, &s.media);
        }
    }

    let mut doubts = load_doubts(dir);
    let vorher = doubts.len();
    doubts.retain(|id, _| !weg.contains(id.as_str()));
    if doubts.len() != vorher { save_doubts(dir, &doubts)?; }
    Ok(raus.len())
}

#[tauri::command]
pub async fn studio_delete_samples(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    project_id: String, sample_ids: Vec<String>,
) -> Result<usize, String> {
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    let n = remove_samples(&dir, &sample_ids)?;
    let mut project = load_project(&dir)?;
    project.updated_at = Utc::now().to_rfc3339();
    save_project(&dir, &project)?;
    Ok(n)
}

/// Aendert den Text eines Samples. Der Text ist Teil des Basiszustands, kein
/// Ereignis — er wird deshalb in samples.jsonl ersetzt. Doppelte Texte
/// bleiben ausgeschlossen, genau wie beim Anlegen.
fn edit_text(dir: &Path, sample_id: &str, content: &str) -> Result<(), String> {
    let neu = content.trim();
    if neu.is_empty() { return Err("Ein leerer Text kann nicht gespeichert werden".to_string()); }
    let mut alle: Vec<StudioSample> = read_jsonl(&samples_path(dir));
    if alle.iter().any(|s| s.id != sample_id && s.content.as_deref().map(str::trim) == Some(neu)) {
        return Err("Diesen Text gibt es im Projekt schon".to_string());
    }
    let Some(s) = alle.iter_mut().find(|s| s.id == sample_id) else {
        return Err(format!("Sample nicht gefunden: {}", sample_id));
    };
    if s.content.is_none() { return Err("Nur Texte lassen sich bearbeiten".to_string()); }
    s.content = Some(neu.to_string());
    write_jsonl(&samples_path(dir), &alle)
}

#[tauri::command]
pub async fn studio_edit_text(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    project_id: String, sample_id: String, content: String,
) -> Result<(), String> {
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    edit_text(&dir, &sample_id, &content)?;
    // Die Projektliste sortiert nach letzter Aenderung — eine Korrektur ist eine.
    let mut project = load_project(&dir)?;
    project.updated_at = Utc::now().to_rfc3339();
    save_project(&dir, &project)
}

/// Eine selbst angelegte oder erzeugte Textzeile.
///
/// Label und Ziel stehen je Zeile, nicht je Aufruf: beim Schreiben von Hand
/// bekommt der ganze Block dieselbe Klasse, ein Generator liefert dagegen zu
/// jeder Zeile ihre eigene.
#[derive(Debug, Clone, Deserialize)]
pub struct NewText {
    pub text: String,
    #[serde(default)] pub label: Option<String>,
    #[serde(default)] pub target: Option<String>,
}

#[tauri::command]
pub async fn studio_add_texts(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    project_id: String, items: Vec<NewText>, origin: Option<String>,
) -> Result<ImportReport, String> {
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    let mut project = load_project(&dir)?;
    regeln::medium_pruefen(&project, "text")?;

    let sauber: Vec<NewText> = items.into_iter()
        .map(|i| NewText {
            text: i.text.trim().to_string(),
            label: i.label.map(|l| l.trim().to_string()).filter(|l| !l.is_empty()),
            target: i.target.map(|t| t.trim().to_string()).filter(|t| !t.is_empty()),
        })
        // Paare haben einen Zieltext, Klassenprojekte eine Klasse. Das jeweils
        // andere Feld ergaebe ein "bestaetigt" ohne Inhalt.
        .map(|mut i| {
            if regeln::mit_zieltext(&project) { i.label = None; } else { i.target = None; }
            i
        })
        .filter(|i| !i.text.is_empty())
        .collect();
    if sauber.is_empty() { return Err("Kein Text eingegeben".to_string()); }

    let existing = load_samples(&dir);
    let mut known: std::collections::HashSet<String> = existing.iter()
        .filter_map(|s| s.content.as_ref().map(|c| sha256_hex(c.as_bytes())))
        .collect();

    let mut report = ImportReport { added: 0, duplicates: 0, unreadable: 0, with_labels: 0,
        classes_added: vec![], unknown_ids: vec![], labels_ignored: 0 };
    let now = Utc::now().to_rfc3339();
    // Woher die Zeilen stammen, steht spaeter in PROVENANCE.csv. Erzeugter
    // Text muss dort als erzeugt zu erkennen sein — sonst sieht ein Datensatz
    // aus wie gesammelte Wirklichkeit, obwohl ihn ein Modell geschrieben hat.
    let origin = origin.map(|o| o.trim().to_string()).filter(|o| !o.is_empty())
        .unwrap_or_else(|| "von Hand angelegt".to_string());

    for item in sauber {
        let hash = sha256_hex(item.text.as_bytes());
        if known.contains(&hash) { report.duplicates += 1; continue; }

        // Die Klasse muss es im Projekt geben — sonst steht im Export ein Name,
        // den die Klassenliste nicht kennt.
        let label = match item.label.as_deref() {
            Some(l) => match class_index_for(l, &project.classes) {
                Some(i) => Some(project.classes[i].clone()),
                None => {
                    project.classes.push(l.to_string());
                    report.classes_added.push(l.to_string());
                    Some(l.to_string())
                }
            },
            None => None,
        };
        let fertig = label.is_some() || item.target.is_some();
        if fertig { report.with_labels += 1; }

        append_jsonl(&samples_path(&dir), &StudioSample {
            id: format!("s_{}", &uuid::Uuid::new_v4().to_string().replace('-', "")[..10]),
            media: String::new(),
            mime: "text/plain".to_string(),
            content: Some(item.text),
            status: if fertig { "confirmed".to_string() } else { "new".to_string() },
            ann: Annotation { confidence: None, boxes: vec![], label, target: item.target },
            src: SampleSource { page: None,
                kind: "create".to_string(),
                origin: Some(origin.clone()),
                license: None,
                at: now.clone(),
            },
            meta: SampleMeta::default(),
            abs_path: String::new(),
            doubt: None,
        })?;
        known.insert(hash);
        report.added += 1;
    }

    project.updated_at = Utc::now().to_rfc3339();
    save_project(&dir, &project)?;
    Ok(report)
}

/// Ein Bild aus der Zwischenablage oder von einem Drop ins Projekt legen.
///
/// Derselbe Weg wie beim Ordnerimport: inhaltsadressiert, Masse aus dem
/// Dateikopf, Duplikate kosten nichts.
#[tauri::command]
pub async fn studio_add_image(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    project_id: String, bytes: Vec<u8>, origin: Option<String>,
) -> Result<ImportReport, String> {
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    regeln::medium_pruefen(&load_project(&dir)?, "image")?;

    let Some((w, h)) = image_dimensions(&bytes) else {
        return Err("Das ist kein lesbares Bild (PNG, JPEG, GIF, BMP oder WebP).".to_string());
    };
    let ext = image_ext_from_bytes(&bytes);

    let existing = load_samples(&dir);
    let hash = sha256_hex(&bytes);
    let rel = format!("{}/{}.{}", &hash[..2], &hash, ext);
    let mut report = ImportReport { added: 0, duplicates: 0, unreadable: 0, with_labels: 0,
        classes_added: vec![], unknown_ids: vec![], labels_ignored: 0 };
    if existing.iter().any(|s| s.media == rel) {
        report.duplicates = 1;
        return Ok(report);
    }

    let target = dir.join("media").join(&rel);
    if let Some(parent) = target.parent() { fs::create_dir_all(parent).ok(); }
    fs::write(&target, &bytes).map_err(|e| format!("Speichern: {}", e))?;

    append_jsonl(&samples_path(&dir), &StudioSample {
        id: format!("s_{}", &uuid::Uuid::new_v4().to_string().replace('-', "")[..10]),
        media: rel,
        mime: mime_for(ext),
        content: None,
        status: "new".to_string(),
        ann: Annotation::default(),
        src: SampleSource { page: None,
            kind: "create".to_string(),
            origin: origin.or_else(|| Some("Zwischenablage".to_string())),
            license: None,
            at: Utc::now().to_rfc3339(),
        },
        meta: SampleMeta { start: None, end: None, w, h, group: None, ..Default::default() },
        abs_path: String::new(),
        doubt: None,
    })?;
    report.added = 1;
    Ok(report)
}

// ══════════════════════════════════════════════════════════════════
// VORSCHLAEGE (Stufe 2)
//
// Ein bereits trainiertes Modell laeuft ueber die noch offenen Bilder und
// legt Boxen als Vorschlag hin. Bestaetigen ist schneller als zeichnen —
// aber der Vorschlag wird nie von allein zur Wahrheit: er bekommt den Status
// "suggested", und der Export nimmt ihn nur auf ausdruecklichen Wunsch mit.
//
// Benutzt wird derselbe Inferenz-Server wie im Labor (yolo_inference_server.py,
// stdin/stdout, gemessene 45-57 ms je Bild). Ein zweiter Weg zum Modell waere
// ein zweiter Weg, auf dem etwas anderes herauskommen kann.
// ══════════════════════════════════════════════════════════════════

#[derive(Debug, Clone, Serialize)]
pub struct SuggestReport {
    /// Bilder, die der Server gesehen hat.
    pub processed:         usize,
    /// Davon mit mindestens einer uebernommenen Box.
    pub with_boxes:        usize,
    pub boxes_total:       usize,
    /// Bestaetigte Bilder werden nie angefasst.
    pub left_confirmed:    usize,
    /// Bilder, bei denen das Modell nichts gefunden hat — sie bleiben offen,
    /// statt als "nichts drauf" bestaetigt zu werden.
    pub without_boxes:     usize,
    /// Klassen des Modells, fuer die es im Projekt keine Entsprechung gibt.
    pub unmapped_classes:  Vec<String>,
    pub classes_added:     Vec<String>,
    pub model_classes:     Vec<String>,
    pub failed:            usize,
}

/// Klassenindex im Projekt zu einem Label des Modells.
///
/// Verglichen wird ohne Ruecksicht auf Gross- und Kleinschreibung: das
/// Ski-Modell meldet "Tree", "Person", "Generallobstacle", im Projekt stehen
/// "tree", "person", "generallobstacle". Bei genauem Vergleich waere von
/// sechs Projektklassen genau eine getroffen worden.
///
/// to_lowercase statt eq_ignore_ascii_case, damit "Bäume" und "bäume"
/// ebenfalls zusammenfinden — deutsche Klassennamen sind der Normalfall.
pub fn class_index_for(label: &str, classes: &[String]) -> Option<usize> {
    let needle = label.trim().to_lowercase();
    classes.iter().position(|c| c.trim().to_lowercase() == needle)
}

struct InferenceServer {
    child: std::process::Child,
    stdin: std::io::BufWriter<std::process::ChildStdin>,
    rx:    Receiver<String>,
}

impl InferenceServer {
    /// Eine Zeile mit JSON-Objekt abwarten; alles andere (Ladeausgaben von
    /// Ultralytics) wird uebersprungen.
    fn next_json(&self, timeout: Duration) -> Result<serde_json::Value, String> {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let rest = deadline.saturating_duration_since(std::time::Instant::now());
            if rest.is_zero() { return Err("Zeitüberschreitung beim Warten auf den Modell-Server".to_string()); }
            let line = self.rx.recv_timeout(rest)
                .map_err(|_| "Zeitüberschreitung beim Warten auf den Modell-Server".to_string())?;
            let trimmed = line.trim();
            if !trimmed.starts_with('{') { continue; }
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) { return Ok(v); }
        }
    }

    fn send(&mut self, payload: &serde_json::Value) -> Result<(), String> {
        writeln!(self.stdin, "{}", payload).map_err(|e| format!("Schreiben an den Server: {}", e))?;
        self.stdin.flush().map_err(|e| format!("Flush: {}", e))
    }

    fn shutdown(mut self) {
        let _ = self.send(&serde_json::json!({ "cmd": "shutdown" }));
        std::thread::sleep(Duration::from_millis(120));
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Startet den passenden Inferenz-Server zu einer trainierten Version.
///
/// Welcher es ist, entscheidet das Modell, nicht der Aufrufer: liegt ein
/// Ultralytics-Checkpoint im Ordner, ist es Objekterkennung, sonst ein
/// HuggingFace-Modell. Dieselbe Unterscheidung trifft das Labor — sie hier zu
/// wiederholen hiesse, zwei Stellen koennten sich uneinig werden.
///
/// Rueckgabe: Server, bekannte Klassen (nur YOLO meldet sie vorab) und die
/// Modalitaet, die der Server selbst nennt.
fn start_inference_server(
    app_handle: &tauri::AppHandle, version_id: &str,
) -> Result<(InferenceServer, Vec<String>, String), String> {
    let (version_path, model_id) = crate::laboratory_manager::get_version_info(app_handle, version_id)?;
    let vp = PathBuf::from(&version_path);
    let model_dir_of_model = app_handle.path().app_data_dir()
        .map_err(|e| format!("AppDataDir: {}", e))?
        .join("models").join(&model_id);

    // Die Gewichte des eigenen Laufs haben Vorrang vor dem Ausgangsmodell.
    let (script, pfad_arg, pfad) = if crate::model_manager::dir_has_ultralytics_checkpoint(&vp) {
        (crate::laboratory_manager::get_yolo_server_path(app_handle)?, "--model-dir", vp.clone())
    } else if crate::model_manager::dir_has_ultralytics_checkpoint(&model_dir_of_model) {
        (crate::laboratory_manager::get_yolo_server_path(app_handle)?, "--model-dir", model_dir_of_model)
    } else if vp.join("config.json").exists() {
        (crate::laboratory_manager::get_model_server_path(app_handle)?, "--model-path", vp.clone())
    } else {
        return Err("Zu dieser Version liess sich kein Modell laden — weder ein YOLO-Checkpoint noch eine config.json.".to_string());
    };

    let python = crate::python_env::resolve_python();

    let mut child = Command::new(&python).no_window().python_utf8()
        .arg(script.to_string_lossy().to_string())
        .arg(pfad_arg).arg(pfad.to_string_lossy().to_string())
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Modell-Server ließ sich nicht starten: {}", e))?;

    let stdout = child.stdout.take().ok_or("Kein stdout des Modell-Servers")?;
    let (tx, rx) = channel::<String>();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if tx.send(line).is_err() { break; }
        }
    });
    // stderr muss gelesen werden, sonst blockiert der Server, sobald die Pipe voll ist.
    if let Some(err) = child.stderr.take() {
        std::thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                eprintln!("[StudioSuggest] {}", line);
            }
        });
    }

    let stdin = std::io::BufWriter::new(child.stdin.take().ok_or("Kein stdin des Modell-Servers")?);
    let server = InferenceServer { child, stdin, rx };

    // Das Laden der Gewichte dauert; drei Minuten sind grosszuegig, aber ein
    // haengender Start soll nicht ewig blockieren.
    let ready = server.next_json(Duration::from_secs(180))?;
    match ready.get("type").and_then(|t| t.as_str()) {
        Some("ready") => {
            let classes = ready.get("classes").and_then(|c| c.as_array())
                .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                .unwrap_or_default();
            let modalitaet = ready.get("modality").and_then(|m| m.as_str())
                .unwrap_or("detect").to_string();
            Ok((server, classes, modalitaet))
        }
        _ => {
            let msg = ready.get("message").and_then(|m| m.as_str())
                .unwrap_or("Der Modell-Server meldete einen Fehler").to_string();
            server.shutdown();
            Err(msg)
        }
    }
}

/// Welche Samples ein Vorschlagslauf anfasst.
///
/// Bestaetigte Arbeit wird nie ueberschrieben. Unter den offenen kommen die
/// noch nie gesehenen zuerst, dann uebersprungene, zuletzt schon
/// vorgeschlagene — wer "die naechsten 20" waehlt, will neue Vorschlaege, nicht
/// dieselben 20 noch einmal. Ohne Grenze laeuft es wie bisher ueber alle.
fn fuer_vorschlag(samples: &[StudioSample], limit: Option<usize>) -> Vec<&StudioSample> {
    let rang = |s: &StudioSample| match s.status.as_str() { "new" => 0, "skipped" => 1, _ => 2 };
    let mut offen: Vec<&StudioSample> = samples.iter().filter(|s| s.status != "confirmed").collect();
    offen.sort_by_key(|s| rang(s));
    if let Some(n) = limit.filter(|n| *n > 0) { offen.truncate(n); }
    offen
}

/// Was ein Modell zu einem Projekt beitragen kann.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Vorschlagsart {
    /// Objekterkennung: Boxen auf Bildern.
    Boxen,
    /// Eine Klasse je Sample: Text, Bild-, Audio- und Videoklassifikation.
    Klasse,
    /// Ein Zieltext: Transkript (Whisper & Co.) oder Seq2Seq-Paar.
    Ziel,
}

fn vorschlagsart(project: &StudioProject) -> Vorschlagsart {
    match (project.modality.as_str(), project.task.as_str()) {
        ("text", "pairs") | ("audio", "transcript") => Vorschlagsart::Ziel,
        ("image", t) if t != "classify" => Vorschlagsart::Boxen,
        _ => Vorschlagsart::Klasse,
    }
}

/// Passt das Modell zum Projekt? Der Server nennt seine Modalitaet beim
/// Start. Ohne diese Pruefung lief ein Bildklassifikator ueber ein
/// Boxenprojekt, lieferte keine einzige Box und meldete "0 Vorschlaege" —
/// ohne zu sagen, warum.
fn modell_passt(art: Vorschlagsart, project: &StudioProject, modalitaet: &str) -> Result<(), String> {
    let ok = match art {
        Vorschlagsart::Boxen => modalitaet == "detect",
        Vorschlagsart::Ziel if project.modality == "audio" => modalitaet == "asr",
        // Zieltexte schreibt ein Seq2Seq-Modell ebenso wie ein Decoder-LLM.
        Vorschlagsart::Ziel => modalitaet == "seq2seq" || modalitaet == "causal_lm",
        Vorschlagsart::Klasse => modalitaet == project.modality,
    };
    if ok { return Ok(()); }
    let was = match modalitaet {
        "detect" => "ein Objekterkennungs-Modell (Boxen)",
        "asr" => "ein Spracherkennungs-Modell (Transkripte)",
        "seq2seq" => "ein Text-zu-Text-Modell",
        "causal_lm" => "ein Sprachmodell (LLM)",
        "image" => "ein Bildklassifikator",
        "audio" => "ein Audioklassifikator",
        "video" => "ein Videoklassifikator",
        _ => "ein Textklassifikator",
    };
    let braucht = match art {
        Vorschlagsart::Boxen => "ein Objekterkennungs-Modell wie YOLO",
        Vorschlagsart::Ziel if project.modality == "audio" => "ein Spracherkennungs-Modell wie Whisper",
        Vorschlagsart::Ziel => "ein Text-zu-Text-Modell wie T5",
        Vorschlagsart::Klasse => match project.modality.as_str() {
            "image" => "einen Bildklassifikator", "audio" => "einen Audioklassifikator",
            "video" => "einen Videoklassifikator", _ => "einen Textklassifikator",
        },
    };
    Err(format!("Das gewählte Modell ist {}. Dieses Projekt braucht {}.", was, braucht))
}

/// Die Anfrage an den Server: Text schickt den Inhalt, alles andere den Pfad —
/// Videoabschnitte zusaetzlich Start und Ende.
fn anfrage_fuer(sample: &StudioSample, media_dir: &Path) -> Option<serde_json::Value> {
    if sample.media.is_empty() {
        return sample.content.as_ref().map(|t| serde_json::json!({ "text": t }));
    }
    let mut v = serde_json::json!({ "file_path": media_dir.join(&sample.media).to_string_lossy() });
    if let Some(a) = sample.meta.start { v["start"] = serde_json::json!(a); }
    if let Some(e) = sample.meta.end { v["end"] = serde_json::json!(e); }
    Some(v)
}

#[tauri::command]
pub async fn studio_suggest(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    project_id: String, version_id: String,
    min_confidence: f64, add_unknown_classes: bool, limit: Option<usize>,
    class_map: Option<HashMap<String, Option<String>>>,
) -> Result<SuggestReport, String> {
    let zuordnung = regeln::Zuordnung::neu(class_map);
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    let mut project = load_project(&dir)?;
    let samples = load_samples(&dir);
    let media_dir = dir.join("media");
    let art = vorschlagsart(&project);

    let left_confirmed = samples.iter().filter(|s| s.status == "confirmed").count();
    let offen = fuer_vorschlag(&samples, limit);
    if offen.is_empty() {
        return Err("Alles ist bereits bestätigt — es gibt nichts vorzuschlagen.".to_string());
    }

    let (mut server, model_classes, modalitaet) = start_inference_server(&app_handle, &version_id)?;
    if let Err(e) = modell_passt(art, &project, &modalitaet) {
        server.shutdown();
        return Err(e);
    }

    let mut report = SuggestReport {
        processed: 0, with_boxes: 0, boxes_total: 0, left_confirmed,
        without_boxes: 0, unmapped_classes: vec![], classes_added: vec![],
        model_classes: model_classes.clone(), failed: 0,
    };
    let total = offen.len();

    for (i, sample) in offen.iter().enumerate() {
        let _ = app_handle.emit("studio-suggest-progress", serde_json::json!({
            "project_id": project_id, "current": i, "total": total,
        }));

        let Some(anfrage) = anfrage_fuer(sample, &media_dir) else { report.failed += 1; continue };
        if server.send(&anfrage).is_err() {
            report.failed += 1;
            continue;
        }
        // Whisper auf einer langen Aufnahme oder ein Video brauchen laenger als ein Bild.
        let answer = match server.next_json(Duration::from_secs(300)) {
            Ok(v) => v,
            Err(_) => { report.failed += 1; continue; }
        };
        if answer.get("type").and_then(|t| t.as_str()) == Some("error") {
            report.failed += 1;
            continue;
        }
        report.processed += 1;
        let konfidenz = answer.get("confidence").and_then(|v| v.as_f64());

        match art {
            Vorschlagsart::Ziel => {
                let text = answer.get("predicted").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
                if text.is_empty() { report.without_boxes += 1; continue; }
                report.with_boxes += 1;
                append_jsonl(&events_path(&dir), &AnnEvent {
                    sample_id: sample.id.clone(), status: "suggested".to_string(),
                    boxes: vec![], label: None, target: Some(text), confidence: konfidenz,
                    at: Utc::now().to_rfc3339(),
                })?;
            }
            Vorschlagsart::Klasse => {
                let konfidenz = konfidenz.unwrap_or(1.0);
                let Some(roh) = answer.get("predicted").and_then(|v| v.as_str()) else {
                    report.without_boxes += 1; continue;
                };
                if konfidenz < min_confidence { report.without_boxes += 1; continue; }
                // Ausdruecklich "ignorieren" ist keine fehlende Zuordnung.
                let Some(vorhersage) = zuordnung.ziel(roh) else { report.without_boxes += 1; continue };
                let vorhersage = vorhersage.as_str();

                let name = match class_index_for(vorhersage, &project.classes) {
                    Some(i) => project.classes[i].clone(),
                    None if add_unknown_classes => {
                        project.classes.push(vorhersage.to_string());
                        report.classes_added.push(vorhersage.to_string());
                        vorhersage.to_string()
                    }
                    None => {
                        if !report.unmapped_classes.iter().any(|c| c == vorhersage) {
                            report.unmapped_classes.push(vorhersage.to_string());
                        }
                        report.without_boxes += 1;
                        continue;
                    }
                };

                report.with_boxes += 1;
                append_jsonl(&events_path(&dir), &AnnEvent {
                    sample_id: sample.id.clone(), status: "suggested".to_string(),
                    boxes: vec![], label: Some(name), target: None, confidence: Some(konfidenz),
                    at: Utc::now().to_rfc3339(),
                })?;
            }
            Vorschlagsart::Boxen => {
                // Die Masse des Servers zaehlen; kennt er sie nicht, die aus dem Import.
                let width  = answer.get("image_width").and_then(|v| v.as_f64()).filter(|v| *v > 0.0)
                    .unwrap_or(sample.meta.w as f64);
                let height = answer.get("image_height").and_then(|v| v.as_f64()).filter(|v| *v > 0.0)
                    .unwrap_or(sample.meta.h as f64);

                let mut boxes: Vec<BoxAnn> = Vec::new();
                // Die unsicherste uebernommene Box bestimmt die Sicherheit des
                // Bildes: dort lohnt der Blick eines Menschen.
                let mut unsicherste: Option<f64> = None;
                for b in answer.get("boxes").and_then(|v| v.as_array()).map(|a| a.as_slice()).unwrap_or(&[]) {
                    let conf = b.get("confidence").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    if conf < min_confidence { continue; }
                    let Some(label) = b.get("label").and_then(|v| v.as_str()).and_then(|l| zuordnung.ziel(l)) else { continue; };
                    let label = label.as_str();

                    let cls = match class_index_for(label, &project.classes) {
                        Some(idx) => idx,
                        None if add_unknown_classes => {
                            project.classes.push(label.to_string());
                            report.classes_added.push(label.to_string());
                            project.classes.len() - 1
                        }
                        None => {
                            if !report.unmapped_classes.iter().any(|c| c == label) {
                                report.unmapped_classes.push(label.to_string());
                            }
                            continue;
                        }
                    };

                    let (x1, y1, x2, y2) = (
                        b.get("x1").and_then(|v| v.as_f64()).unwrap_or(0.0),
                        b.get("y1").and_then(|v| v.as_f64()).unwrap_or(0.0),
                        b.get("x2").and_then(|v| v.as_f64()).unwrap_or(0.0),
                        b.get("y2").and_then(|v| v.as_f64()).unwrap_or(0.0),
                    );
                    if let Some(n) = crate::yolo_export::normalize_box(cls, x1, y1, x2, y2, width, height) {
                        boxes.push(BoxAnn { cls: n.cls, x: n.x, y: n.y, w: n.w, h: n.h });
                        unsicherste = Some(unsicherste.map_or(conf, |u: f64| u.min(conf)));
                    }
                }

                // Ohne Fund bleibt das Bild offen. Es als "Vorschlag: nichts drauf" zu
                // markieren wuerde dazu einladen, ein uebersehenes Objekt wegzudruecken.
                if boxes.is_empty() { report.without_boxes += 1; continue; }

                report.with_boxes += 1;
                report.boxes_total += boxes.len();
                append_jsonl(&events_path(&dir), &AnnEvent {
                    sample_id: sample.id.clone(), status: "suggested".to_string(),
                    boxes, label: None, target: None, confidence: unsicherste,
                    at: Utc::now().to_rfc3339(),
                })?;
            }
        }
    }

    server.shutdown();
    maybe_compact(&dir)?;
    if !report.classes_added.is_empty() {
        project.updated_at = Utc::now().to_rfc3339();
        save_project(&dir, &project)?;
    }
    let _ = app_handle.emit("studio-suggest-progress", serde_json::json!({
        "project_id": project_id, "current": total, "total": total, "done": true,
    }));
    Ok(report)
}

/// Prueft die bestaetigten Labels gegen das Modell.
///
/// Bei uebernommenen Fremdlabels ist das oft wertvoller als neue Labels: wo
/// Modell und Label sich widersprechen, steckt haeufig ein Fehler im Label.
/// Geaendert wird dabei nichts — nur markiert.
#[tauri::command]
pub async fn studio_review(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    project_id: String, version_id: String, min_confidence: f64,
    // Modellklasse -> Projektklasse (null: ignorieren), wenn die Namen abweichen.
    class_map: Option<HashMap<String, Option<String>>>,
) -> Result<ReviewReport, String> {
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    let project = load_project(&dir)?;
    let samples = load_samples(&dir);
    let media_dir = dir.join("media");
    let art = vorschlagsart(&project);
    if art == Vorschlagsart::Ziel {
        return Err("Prüfen vergleicht Klassen und Boxen. Bei Transkripten und Paaren gibt es keine eindeutige Antwort, gegen die sich prüfen ließe.".to_string());
    }

    let bestaetigt: Vec<&StudioSample> = samples.iter()
        .filter(|s| s.status == "confirmed" && s.meta.augmented_from.is_none()).collect();
    if bestaetigt.is_empty() {
        return Err("Es gibt noch nichts Bestätigtes zum Prüfen.".to_string());
    }

    let (mut server, model_classes, modalitaet) = start_inference_server(&app_handle, &version_id)?;
    if let Err(e) = modell_passt(art, &project, &modalitaet) {
        server.shutdown();
        return Err(e);
    }
    // Was das Modell nie gelernt hat, kann es auch nicht widerlegen. Vorher galt
    // jedes Label mit so einer Klasse als Zweifel (Testlauf 22.11.: 26 von 27).
    let zuordnung = regeln::Zuordnung::neu(class_map);
    let bekannt = zuordnung.bekannte_klassen(&model_classes, &project.classes);
    if !model_classes.is_empty() && bekannt.is_empty() {
        server.shutdown();
        return Err(format!("Das Modell kennt keine Klasse dieses Projekts (Modell: {}). Ordne die Klassen zu oder nimm ein Modell, das auf diese Klassen trainiert ist.",
            model_classes.join(", ")));
    }
    let kennt = |k: &str| model_classes.is_empty() || bekannt.iter().any(|b| b.eq_ignore_ascii_case(k));
    let mut doubts: HashMap<String, Doubt> = HashMap::new();
    let mut report = ReviewReport { checked: 0, doubts: 0, agree: 0, failed: 0, not_comparable: 0,
        unknown_classes: project.classes.iter().filter(|c| !kennt(c)).cloned().collect() };
    let total = bestaetigt.len();
    let now = Utc::now().to_rfc3339();

    for (i, sample) in bestaetigt.iter().enumerate() {
        let _ = app_handle.emit("studio-review-progress", serde_json::json!({
            "project_id": project_id, "current": i, "total": total,
        }));

        let Some(anfrage) = anfrage_fuer(sample, &media_dir) else { report.failed += 1; continue };
        if server.send(&anfrage).is_err() {
            report.failed += 1;
            continue;
        }
        let answer = match server.next_json(Duration::from_secs(300)) {
            Ok(v) => v,
            Err(_) => { report.failed += 1; continue; }
        };
        if answer.get("type").and_then(|t| t.as_str()) == Some("error") {
            report.failed += 1;
            continue;
        }
        report.checked += 1;

        if art == Vorschlagsart::Klasse {
            // Klassifikation: das Modell sagt eine Klasse, im Label steht eine.
            let roh = answer.get("predicted").and_then(|v| v.as_str()).unwrap_or("");
            let vorhersage = zuordnung.ziel(roh).unwrap_or_default();
            let konfidenz = answer.get("confidence").and_then(|v| v.as_f64()).unwrap_or(1.0);
            let im_label = sample.ann.label.clone().unwrap_or_default();
            if !kennt(&im_label) { report.not_comparable += 1; continue; }
            let einig = konfidenz < min_confidence
                || vorhersage.trim().to_lowercase() == im_label.trim().to_lowercase();
            if einig {
                report.agree += 1;
            } else {
                report.doubts += 1;
                doubts.insert(sample.id.clone(), Doubt {
                    missing: vec![vorhersage.to_string()],
                    extra:   vec![im_label],
                    at:      now.clone(),
                });
            }
            continue;
        }

        // Was das Modell sieht — nur Klassen, die das Projekt ueberhaupt kennt.
        // Sonst stuende bei jedem Bild "Offroad fehlt", obwohl das Projekt die
        // Klasse gar nicht fuehrt.
        let mut gesehen: Vec<String> = Vec::new();
        for b in answer.get("boxes").and_then(|v| v.as_array()).map(|a| a.as_slice()).unwrap_or(&[]) {
            if b.get("confidence").and_then(|v| v.as_f64()).unwrap_or(0.0) < min_confidence { continue; }
            let Some(label) = b.get("label").and_then(|v| v.as_str()).and_then(|l| zuordnung.ziel(l)) else { continue; };
            if let Some(idx) = class_index_for(&label, &project.classes) {
                gesehen.push(project.classes[idx].clone());
            }
        }

        let im_label: Vec<String> = sample.ann.boxes.iter()
            .filter_map(|b| project.classes.get(b.cls).cloned())
            .filter(|k| kennt(k))
            .collect();
        if im_label.is_empty() && gesehen.is_empty() && !sample.ann.boxes.is_empty() {
            report.not_comparable += 1;
            continue;
        }

        let (missing, extra) = compare_class_sets(&im_label, &gesehen);
        if missing.is_empty() && extra.is_empty() {
            report.agree += 1;
        } else {
            report.doubts += 1;
            doubts.insert(sample.id.clone(), Doubt { missing, extra, at: now.clone() });
        }
    }

    server.shutdown();
    save_doubts(&dir, &doubts)?;
    let _ = app_handle.emit("studio-review-progress", serde_json::json!({
        "project_id": project_id, "current": total, "total": total, "done": true,
    }));
    Ok(report)
}

// ══════════════════════════════════════════════════════════════════
// EXPORT
// ══════════════════════════════════════════════════════════════════

fn csv_field(v: &str) -> String {
    if v.contains(',') || v.contains('"') || v.contains('\n') {
        format!("\"{}\"", v.replace('"', "\"\""))
    } else {
        v.to_string()
    }
}

/// Schreibt das Projekt als ungeteiltes YOLO-Dataset. Bewusst ohne Split: die
/// App teilt typbewusst und paarerhaltend bereits auf, ein zweiter Splitter im
/// Studio waere eine Kopie mit eigenen Fehlern. Der gruppenbewusste Split
/// kommt dort, nicht hier.
///
/// images/, labels/ und classes.txt schreibt `yolo_export` — derselbe Weg, den
/// auch der Korrektur-Export des Labors nimmt. Studio-eigen sind nur die
/// beiden Beipackzettel darunter.
fn write_yolo_export(
    project: &StudioProject, samples: &[&StudioSample], media_dir: &Path, out: &Path,
    train_ratio: f64, val_ratio: f64,
) -> Result<Vec<Option<String>>, String> {
    // Gruppenbewusst aufteilen: Einzelbilder eines Videos duerfen nicht
    // gleichzeitig in Train und Val landen. Ohne Gruppe steht jedes Bild fuer
    // sich, dann ist es ein gewoehnlicher Zufallssplit.
    let splits = gruppen_splits(samples, train_ratio, val_ratio);

    let items: Vec<crate::yolo_export::ExportItem> = samples.iter().zip(splits.clone())
        .map(|(s, split)| crate::yolo_export::ExportItem {
            source: media_dir.join(&s.media),
            stem:   s.id.clone(),
            boxes:  s.ann.boxes.iter()
                .filter_map(|b| crate::yolo_export::norm_box(b.cls, b.x, b.y, b.w, b.h))
                .collect(),
            split,
        })
        .collect();
    let file_names = crate::yolo_export::write_yolo_layout(out, &items, &project.classes)?;

    let mut provenance = String::from("sample_id,datei,herkunft,lizenz,status,boxen\n");
    for ((s, item), file_name) in samples.iter().zip(items.iter()).zip(file_names.iter()) {
        provenance.push_str(&format!("{},{},{},{},{},{}\n",
            csv_field(&s.id),
            csv_field(file_name),
            csv_field(s.src.origin.as_deref().unwrap_or("")),
            csv_field(s.src.license.as_deref().unwrap_or("")),
            csv_field(&s.status),
            item.boxes.len()));
    }
    fs::write(out.join("PROVENANCE.csv"), provenance)
        .map_err(|e| format!("PROVENANCE.csv: {}", e))?;

    let confirmed = samples.iter().filter(|s| s.status == "confirmed").count();
    let suggested = samples.len() - confirmed;
    // Dieselbe Quelle wie PROVENANCE.csv: eine entartete Box zaehlt in
    // beiden Dateien nicht mit, sonst widersprechen sich die Zahlen.
    let boxes: usize = items.iter().map(|i| i.boxes.len()).sum();
    let card = format!(
"# {name}

Erzeugt vom FrameTrain Dataset Studio am {date}.

- Bilder: {count}
- davon bestaetigt: {confirmed}
- davon uebernommene Vorschlaege: {suggested}
- Boxen insgesamt: {boxes}
- Klassen: {classes}

{split_hinweis}

Herkunft je Bild steht in PROVENANCE.csv.
",
        name = project.name,
        date = Utc::now().format("%Y-%m-%d"),
        count = samples.len(),
        confirmed = confirmed,
        suggested = suggested,
        boxes = boxes,
        classes = project.classes.join(", "),
        split_hinweis = if train_ratio > 0.0 && train_ratio < 1.0 {
            "Aufgeteilt in train/val/test. Bilder derselben Gruppe (z. B. eines Videos)\nliegen immer im selben Teil, damit die Validierung aussagekräftig bleibt."
        } else {
            "Aufteilung in train/val/test ist noch nicht erfolgt — dafür den Split im\nDataset-Bereich nutzen, er hält Bild- und Labelpaare zusammen."
        });
    fs::write(out.join("DATA_CARD.md"), card).map_err(|e| format!("DATA_CARD.md: {}", e))?;
    Ok(splits)
}

/// Wonach geschichtet wird: die Klasse, bei Boxen die seltenste im Bild — eine
/// haeufige verteilt sich von allein.
fn schichten(samples: &[&StudioSample]) -> Vec<Option<String>> {
    let mut zahl: HashMap<usize, usize> = HashMap::new();
    for s in samples { for b in &s.ann.boxes { *zahl.entry(b.cls).or_default() += 1; } }
    samples.iter().map(|s| {
        if let Some(l) = &s.ann.label { return Some(l.trim().to_lowercase()); }
        s.ann.boxes.iter().map(|b| b.cls).min_by_key(|c| (zahl.get(c).copied().unwrap_or(0), *c)).map(|c| format!("#{}", c))
    }).collect()
}

/// Aufteilung nach Gruppen und Klassen, oder keine, wenn alles in train soll.
///
/// Augmentierte Kopien zaehlen bei der Aufteilung nicht mit: sie folgen der
/// Gruppe ihres Originals. Sonst verschoebe jede Kopie die Quoten, und ein
/// Export mit Kopien teilte die Originale anders auf als einer ohne.
fn gruppen_splits(samples: &[&StudioSample], train_ratio: f64, val_ratio: f64) -> Vec<Option<String>> {
    if train_ratio > 0.0 && train_ratio < 1.0 {
        let gruppe = |s: &StudioSample| s.meta.group.clone()
            .unwrap_or_else(|| s.meta.augmented_from.clone().unwrap_or_else(|| s.id.clone()));
        let originale: Vec<&StudioSample> = samples.iter().copied()
            .filter(|s| s.meta.augmented_from.is_none()).collect();
        let gruppen: Vec<String> = originale.iter().map(|s| gruppe(s)).collect();
        let teile = crate::yolo_export::assign_splits_je_klasse(&gruppen, &schichten(&originale), train_ratio, val_ratio);
        let teil_der_gruppe: HashMap<&String, &String> = gruppen.iter().zip(&teile).collect();
        let mut naechstes = teile.iter();
        samples.iter().map(|s| {
            if s.meta.augmented_from.is_none() { return naechstes.next().cloned(); }
            // Kopie ohne exportiertes Original: sie kann nichts verfaelschen,
            // was nicht ohnehin im Training liegt.
            Some(teil_der_gruppe.get(&gruppe(s)).map(|t| (*t).clone()).unwrap_or_else(|| "train".to_string()))
        }).collect()
    } else {
        vec![None; samples.len()]
    }
}

/// Augmentierte Kopien, die mit ihrem Original in val oder test fielen,
/// fliegen raus: dort soll gemessen werden, wie das Modell echte Bilder sieht,
/// nicht wie gut es Abwandlungen seiner Trainingsbilder wiedererkennt.
fn kopien_nur_in_train<'a>(samples: Vec<&'a StudioSample>, train_ratio: f64, val_ratio: f64) -> (Vec<&'a StudioSample>, usize) {
    if samples.iter().all(|s| s.meta.augmented_from.is_none()) { return (samples, 0); }
    let teile = gruppen_splits(&samples, train_ratio, val_ratio);
    let vorher = samples.len();
    let bleiben: Vec<&StudioSample> = samples.into_iter().zip(teile)
        .filter(|(s, t)| s.meta.augmented_from.is_none() || t.as_deref().map(|t| t == "train").unwrap_or(true))
        .map(|(s, _)| s).collect();
    let weg = vorher - bleiben.len();
    (bleiben, weg)
}

/// Ein Ordner je Klasse — fuer Bild-Klassifikation, Audio-Klassen und Video.
///
/// Mit Aufteilung liegt darunter train/, val/ und test/ (vom Dataset-Import
/// als bereits geteilt erkannt), sonst direkt die Klassenordner. Beides steht
/// in `<out>/dataset/`, die Beipackzettel eine Ebene darueber: im Wurzelordner
/// eines Klassen-Datasets darf keine Datei liegen, sonst kippt die Erkennung
/// auf "flat_file".
///
/// Videoabschnitte werden hier erst zu eigenen Dateien geschnitten.
/// Rueckgabe: registrierter Ordner, exportierte Samples mit ihrem Teil, Hinweise.
fn write_class_export<'a>(
    app_handle: Option<&tauri::AppHandle>, project: &StudioProject, samples: &[&'a StudioSample],
    media_dir: &Path, out: &Path, train_ratio: f64, val_ratio: f64,
) -> Result<(PathBuf, Vec<&'a StudioSample>, Vec<Option<String>>, Vec<quality::Hinweis>), String> {
    let mit_label: Vec<&StudioSample> = samples.iter().copied().filter(|s| s.ann.label.is_some()).collect();
    let splits = gruppen_splits(&mit_label, train_ratio, val_ratio);
    // Landet alles in einem Teil (nur eine Gruppe), bleibt der Ordner flach:
    // train/ allein erkennt die App weder als Split noch als Klassenordner.
    // Der Bericht warnt trotzdem vor dem leeren Teil.
    let teile: std::collections::HashSet<&str> = splits.iter().flatten().map(String::as_str).collect();
    let in_teilen = teile.len() >= 2;
    let daten = out.join("dataset");
    fs::create_dir_all(&daten).map_err(|e| format!("mkdir: {}", e))?;

    let mut jobs: Vec<serde_json::Value> = Vec::new();
    let mut ziele: Vec<(PathBuf, String)> = Vec::new();   // (Datei, Name fuer PROVENANCE)
    for (s, split) in mit_label.iter().zip(&splits) {
        let klasse = s.ann.label.as_deref().unwrap_or("").replace(['/', '\\', ':'], "_");
        let mut ordner = daten.clone();
        if let (true, Some(sp)) = (in_teilen, split) { ordner = ordner.join(sp); }
        let ordner = ordner.join(&klasse);
        fs::create_dir_all(&ordner).map_err(|e| format!("mkdir: {}", e))?;
        let quelle = media_dir.join(&s.media);
        let abschnitt = s.mime.starts_with("video/") && (s.meta.start.is_some() || s.meta.end.is_some());
        let ext = if abschnitt { "mp4".to_string() } else {
            Path::new(&s.media).extension().and_then(|e| e.to_str()).unwrap_or("bin").to_string()
        };
        let ziel = ordner.join(format!("{}.{}", s.id, ext));
        if abschnitt {
            jobs.push(serde_json::json!({
                "src": quelle.to_string_lossy(), "start": s.meta.start.unwrap_or(0.0),
                "end": s.meta.end.unwrap_or(0.0), "out": ziel.to_string_lossy(),
            }));
        } else {
            fs::copy(&quelle, &ziel).map_err(|e| format!("Kopieren: {}", e))?;
        }
        let name = ziel.strip_prefix(&daten).map(|p| p.to_string_lossy().to_string()).unwrap_or_default();
        ziele.push((ziel, name));
    }

    let mut hinweise: Vec<quality::Hinweis> = Vec::new();
    let fehlgeschlagen: std::collections::HashSet<String> = match app_handle {
        Some(h) => video::clips_schneiden(h, &jobs, out)?.into_iter().collect(),
        None if jobs.is_empty() => Default::default(),
        None => return Err("Videoabschnitte brauchen zum Schneiden die App".to_string()),
    };
    if !fehlgeschlagen.is_empty() {
        hinweise.push(quality::clips_fehlgeschlagen(fehlgeschlagen.len()));
    }

    let mut provenance = String::from("sample_id,datei,teil,herkunft,fundseite,lizenz,status,label,start,ende\n");
    let mut exportiert: Vec<&StudioSample> = Vec::new();
    let mut exp_splits: Vec<Option<String>> = Vec::new();
    for ((s, split), (ziel, name)) in mit_label.iter().zip(&splits).zip(&ziele) {
        if fehlgeschlagen.contains(&ziel.to_string_lossy().to_string()) { continue; }
        provenance.push_str(&format!("{},{},{},{},{},{},{},{},{},{}\n",
            csv_field(&s.id), csv_field(name), split.as_deref().unwrap_or(""),
            csv_field(s.src.origin.as_deref().unwrap_or("")),
            csv_field(s.src.page.as_deref().unwrap_or("")),
            csv_field(s.src.license.as_deref().unwrap_or("")),
            csv_field(&s.status), csv_field(s.ann.label.as_deref().unwrap_or("")),
            s.meta.start.map(|v| format!("{:.3}", v)).unwrap_or_default(),
            s.meta.end.map(|v| format!("{:.3}", v)).unwrap_or_default()));
        exportiert.push(s);
        exp_splits.push(split.clone());
    }
    fs::write(out.join("PROVENANCE.csv"), provenance).map_err(|e| format!("PROVENANCE.csv: {}", e))?;

    let was = match project.modality.as_str() { "audio" => "Aufnahmen", "video" => "Videoclips", _ => "Bilder" };
    let card = format!(
"# {name}

Erzeugt vom FrameTrain Dataset Studio am {date}.

- {was}: {count}
- Klassen: {classes}
- Form: dataset/{form}<klasse>/<datei>

{split}

Herkunft je Datei steht in PROVENANCE.csv, Verteilung und Prüfungen in EXPORT_REPORT.md.
",
        name = project.name, date = Utc::now().format("%Y-%m-%d"), was = was,
        count = exportiert.len(), classes = project.classes.join(", "),
        form = if exp_splits.iter().any(|s| s.is_some()) { "<teil>/" } else { "" },
        split = if exp_splits.iter().any(|s| s.is_some()) {
            "Aufgeteilt in train/val/test. Samples derselben Gruppe (Video, Seite, Aufnahme)\nliegen immer im selben Teil."
        } else {
            "Noch nicht aufgeteilt — dafür den Split im Dataset-Bereich nutzen."
        });
    fs::write(out.join("DATA_CARD.md"), card).map_err(|e| format!("DATA_CARD.md: {}", e))?;
    Ok((daten, exportiert, exp_splits, hinweise))
}

/// Schreibt das Projekt als Textdatensatz.
///
/// Die Spalten sind nicht frei gewaehlt: die Train Engine liest bei
/// Klassifikation text/label aus einer CSV und bei Seq2Seq source/target aus
/// einer JSONL. Was hier entsteht, muss dort ohne Zwischenschritt passen.
///
/// Die Daten liegen in `<out>/dataset/`, die Beipackzettel eine Ebene darueber.
/// Die Train Engine liest bei ungeteiltem Text *jede* CSV im Ordner
/// (seq_classification: `path.glob("*.csv")`) — PROVENANCE.csv neben data.csv
/// waere als Trainingsdaten mitgelaufen. Zurueckgegeben wird der Ordner, der
/// registriert werden soll.
fn write_text_export(
    project: &StudioProject, samples: &[&StudioSample], out: &Path,
    train_ratio: f64, val_ratio: f64,
) -> Result<(PathBuf, Vec<Option<String>>), String> {
    let seq2seq = project.task == "pairs";
    let mut provenance = String::from("sample_id,herkunft,lizenz,status\n");
    let daten = out.join("dataset");
    fs::create_dir_all(&daten).map_err(|e| format!("mkdir: {}", e))?;

    // Wie beim Bild-Export gruppenbewusst aufteilen. Vorher landete alles in
    // einer data.csv ohne Split, obwohl der Export "train/val/test" versprach
    // (Benchmark 09.11.).
    let splits: Vec<Option<String>> = if samples.len() >= 3 {
        gruppen_splits(samples, train_ratio, val_ratio)
    } else {
        vec![None; samples.len()]
    };
    let mut teile: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    let kopf = if seq2seq { "" } else { "text,label\n" };

    for (s, split) in samples.iter().zip(&splits) {
        let zeile = if seq2seq {
            let (Some(quelle), Some(ziel)) = (s.content.as_ref(), s.ann.target.as_ref()) else { continue };
            format!("{}\n", serde_json::json!({ "source": quelle, "target": ziel }))
        } else {
            let (Some(text), Some(label)) = (s.content.as_ref(), s.ann.label.as_ref()) else { continue };
            format!("{},{}\n", csv_field(text), csv_field(label))
        };
        let key = split.clone().unwrap_or_default();
        teile.entry(key).or_insert_with(|| kopf.to_string()).push_str(&zeile);
        provenance.push_str(&format!("{},{},{},{}\n", csv_field(&s.id),
            csv_field(s.src.origin.as_deref().unwrap_or("")),
            csv_field(s.src.license.as_deref().unwrap_or("")),
            csv_field(&s.status)));
    }
    let datei = if seq2seq { "data.jsonl" } else { "data.csv" };
    for (split, inhalt) in &teile {
        let ziel = if split.is_empty() { daten.clone() } else { daten.join(split) };
        fs::create_dir_all(&ziel).map_err(|e| format!("mkdir: {}", e))?;
        fs::write(ziel.join(datei), inhalt).map_err(|e| format!("{}: {}", datei, e))?;
    }

    fs::write(out.join("PROVENANCE.csv"), provenance)
        .map_err(|e| format!("PROVENANCE.csv: {}", e))?;

    let card = format!(
"# {name}

Erzeugt vom FrameTrain Dataset Studio am {date}.

- Texte: {count}
- Klassen: {classes}
- Format: {format}

Herkunft je Text steht in PROVENANCE.csv.
",
        name = project.name,
        date = Utc::now().format("%Y-%m-%d"),
        count = samples.len(),
        classes = if project.classes.is_empty() { "—".to_string() } else { project.classes.join(", ") },
        format = format!("{}, {}",
            match (splits.iter().any(|s| s.is_some()), seq2seq) {
                (true, true) => "dataset/<teil>/data.jsonl", (true, false) => "dataset/<teil>/data.csv",
                (false, true) => "dataset/data.jsonl", (false, false) => "dataset/data.csv",
            },
            if seq2seq { "Felder source und target" } else { "Spalten text und label" }));
    fs::write(out.join("DATA_CARD.md"), card).map_err(|e| format!("DATA_CARD.md: {}", e))?;
    Ok((daten, splits))
}

/// Schreibt das Projekt als Audiodatensatz.
///
/// Zwei Formen, beide erkennt der Dataset-Import von selbst: Klassifikation
/// als Ordner je Klasse (FolderClass), Transkription als Audiodatei mit
/// gleichnamiger .txt daneben (AudioTranscript).
fn write_audio_export(
    project: &StudioProject, samples: &[&StudioSample], media_dir: &Path, out: &Path,
    train_ratio: f64, val_ratio: f64,
) -> Result<(PathBuf, Vec<Option<String>>), String> {
    let transkript = project.task == "transcript";
    let splits: Vec<Option<String>> = if samples.len() >= 3 {
        gruppen_splits(samples, train_ratio, val_ratio)
    } else { vec![None; samples.len()] };
    let mut provenance = String::from("sample_id,datei,herkunft,lizenz,status,label\n");

    // Klassenordner werden nur erkannt, wenn im Wurzelordner keine Dateien
    // liegen — PROVENANCE.csv und DATA_CARD.md dort wuerden die Erkennung auf
    // "flat_file" kippen und das Training blockieren. Deshalb liegen die
    // Daten eine Ebene tiefer, die Beipackzettel bleiben darueber. Fuer
    // Transkripte gilt dasselbe: im registrierten Ordner liegt nur, was
    // trainiert werden soll.
    let daten = out.join("dataset");
    fs::create_dir_all(&daten).map_err(|e| format!("mkdir: {}", e))?;

    for (s, split) in samples.iter().zip(&splits) {
        let ext = Path::new(&s.media).extension().and_then(|e| e.to_str()).unwrap_or("wav");
        let quelle = media_dir.join(&s.media);

        let teil = split.as_ref().map(|t| daten.join(t)).unwrap_or_else(|| daten.clone());
        let (ordner, name) = if transkript {
            (teil, format!("{}.{}", s.id, ext))
        } else {
            // Ohne Klasse waere der Ordnername leer — solche Samples gehoeren
            // nicht in einen Klassifikations-Export.
            let Some(klasse) = s.ann.label.as_ref() else { continue };
            (teil.join(klasse.replace('/', "_")), format!("{}.{}", s.id, ext))
        };
        fs::create_dir_all(&ordner).map_err(|e| format!("mkdir: {}", e))?;
        fs::copy(&quelle, ordner.join(&name)).map_err(|e| format!("Audio kopieren: {}", e))?;

        if transkript {
            let Some(text) = s.ann.target.as_ref() else { continue };
            fs::write(ordner.join(format!("{}.txt", s.id)), text)
                .map_err(|e| format!("Transkript schreiben: {}", e))?;
        }

        provenance.push_str(&format!("{},{},{},{},{},{}\n",
            csv_field(&s.id), csv_field(&name),
            csv_field(s.src.origin.as_deref().unwrap_or("")),
            csv_field(s.src.license.as_deref().unwrap_or("")),
            csv_field(&s.status),
            csv_field(s.ann.label.as_deref().unwrap_or(""))));
    }

    fs::write(out.join("PROVENANCE.csv"), provenance)
        .map_err(|e| format!("PROVENANCE.csv: {}", e))?;

    let card = format!(
"# {name}

Erzeugt vom FrameTrain Dataset Studio am {date}.

- Aufnahmen: {count}
- Form: {form}
{klassen}
Herkunft je Aufnahme steht in PROVENANCE.csv.
",
        name = project.name,
        date = Utc::now().format("%Y-%m-%d"),
        count = samples.len(),
        form = format!("{}{}",
            if transkript { "Audiodatei mit gleichnamiger .txt daneben" } else { "ein Ordner je Klasse" },
            if splits.iter().any(|s| s.is_some()) { ", aufgeteilt in train/val/test" } else { "" }),
        klassen = if transkript { String::new() }
                  else { format!("- Klassen: {}\n", project.classes.join(", ")) });
    fs::write(out.join("DATA_CARD.md"), card).map_err(|e| format!("DATA_CARD.md: {}", e))?;
    Ok((daten, splits))
}

/// Herkunft nach einem Import aus einem Dataset richtigstellen.
///
/// Der Import laeuft ueber einen Zwischenordner, der danach verschwindet. Ohne
/// das stuende in PROVENANCE.csv ein Pfad, den es nicht mehr gibt.
pub fn herkunft_umschreiben(dir: &Path, vorsatz: &str, name: &str) -> Result<usize, String> {
    if vorsatz.trim().is_empty() { return Ok(0); }
    let mut alle: Vec<StudioSample> = read_jsonl(&samples_path(dir));
    let mut n = 0;
    for s in alle.iter_mut() {
        let Some(o) = s.src.origin.as_deref() else { continue };
        if !o.starts_with(vorsatz) { continue; }
        let datei = Path::new(o).file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default();
        // Der Zwischenordner zaehlt durch ("000012_bild.jpg"); die Nummer gehoert
        // nicht zum Original.
        let ohne_nr = match datei.split_once('_') {
            Some((nr, rest)) if nr.len() == 6 && nr.bytes().all(|b| b.is_ascii_digit()) && !rest.is_empty() => rest.to_string(),
            _ => datei,
        };
        s.src.origin = Some(if ohne_nr == "data.jsonl" { format!("Dataset: {}", name) } else { format!("Dataset: {}/{}", name, ohne_nr) });
        n += 1;
    }
    if n > 0 { write_jsonl(&samples_path(dir), &alle)?; }
    Ok(n)
}

#[tauri::command]
pub async fn studio_rewrite_origin(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    project_id: String, prefix: String, dataset_name: String,
) -> Result<usize, String> {
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    herkunft_umschreiben(&dir, &prefix, &dataset_name)
}

/// Was ein Export zurueckgibt: der registrierte Datensatz und sein Bericht.
#[derive(Debug, Clone, Serialize)]
pub struct ExportResult {
    pub dataset: crate::dataset_manager::DatasetInfo,
    pub report:  quality::ExportReport,
    /// Ordner mit PROVENANCE.csv, DATA_CARD.md und EXPORT_REPORT.md.
    pub path:    String,
}

#[tauri::command]
pub async fn studio_export(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    project_id: String, model_id: String, dataset_name: String, include_suggested: bool,
    train_ratio: f64, val_ratio: f64,
) -> Result<ExportResult, String> {
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    let mut project = load_project(&dir)?;
    regeln::paare_reparieren(&dir, &mut project)?;
    if project.classes.is_empty() && project.task != "pairs" && project.task != "transcript" {
        return Err("Das Projekt hat noch keine Klassen".to_string());
    }

    let samples = load_samples(&dir);
    let selected: Vec<&StudioSample> = samples.iter()
        .filter(|s| s.status == "confirmed" || (include_suggested && s.status == "suggested"))
        .collect();
    if selected.is_empty() {
        return Err("Keine bestätigten Samples — es gibt nichts zu exportieren".to_string());
    }

    // Nur was vollstaendig ist, zaehlt — vorher nannte der Bericht auch Samples,
    // die in keiner Datei standen.
    let ausgewaehlt = selected.len();
    let selected: Vec<&StudioSample> = selected.into_iter()
        .filter(|s| regeln::exportierbar(&project, s)).collect();
    let unvollstaendig = ausgewaehlt - selected.len();
    if selected.is_empty() {
        return Err("Keines der bestätigten Samples ist vollständig (Klasse, Zieltext oder passendes Medium fehlt) – es gibt nichts zu exportieren".to_string());
    }
    let (sauber, fremde_boxen) = regeln::fuer_export(&project, &selected);
    let selected: Vec<&StudioSample> = sauber.iter().collect();
    let (selected, _kopien_nicht_in_train) = kopien_nur_in_train(selected, train_ratio, val_ratio);

    let out = regeln::export_ordner(&dir)?;
    let media_dir = dir.join("media");

    // Welcher Ordner am Ende registriert wird, entscheidet der Writer: bei
    // Klassenordnern muss die Wurzel dateifrei bleiben, sonst wird der Typ
    // falsch erkannt.
    let (zu_registrieren, exportiert, splits, hinweise): (PathBuf, Vec<&StudioSample>, Vec<Option<String>>, Vec<quality::Hinweis>) =
        match (project.modality.as_str(), project.task.as_str()) {
            ("text", _) => {
                let (d, sp) = write_text_export(&project, &selected, &out, train_ratio, val_ratio)?;
                (d, selected.clone(), sp, vec![])
            }
            ("audio", "transcript") => {
                let (d, sp) = write_audio_export(&project, &selected, &media_dir, &out, train_ratio, val_ratio)?;
                (d, selected.clone(), sp, vec![])
            }
            ("image", t) if t != "classify" => {
                let sp = write_yolo_export(&project, &selected, &media_dir, &out, train_ratio, val_ratio)?;
                (out.clone(), selected.clone(), sp, vec![])
            }
            _ => write_class_export(Some(&app_handle), &project, &selected, &media_dir, &out, train_ratio, val_ratio)?,
        };
    if exportiert.is_empty() {
        return Err("Keines der Samples ließ sich exportieren".to_string());
    }

    let mut report = quality::baue_report(&project, &exportiert, &splits, &quality::load_hashes(&dir));
    // Was fehlt, steht vor dem, was nur unausgewogen ist.
    if fremde_boxen > 0 { report.melde_zuerst(quality::boxen_ohne_klasse(fremde_boxen)); }
    if unvollstaendig > 0 { report.melde_zuerst(quality::unvollstaendig(unvollstaendig)); }
    for h in hinweise.into_iter().rev() { report.melde_zuerst(h); }
    fs::write(out.join("EXPORT_REPORT.md"), quality::report_markdown(&project, &report))
        .map_err(|e| format!("EXPORT_REPORT.md: {}", e))?;
    fs::write(out.join("export_report.json"), serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?)
        .map_err(|e| format!("export_report.json: {}", e))?;

    let name = if dataset_name.trim().is_empty() { project.name.clone() } else { dataset_name };
    let dataset = crate::dataset_manager::import_local_dataset(
        app_handle, state, zu_registrieren.to_string_lossy().to_string(), name, model_id,
    ).await?;
    Ok(ExportResult { dataset, report, path: out.to_string_lossy().to_string() })
}

// ══════════════════════════════════════════════════════════════════
// TESTS
// ══════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_masse_aus_dem_kopf() {
        let mut b = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        b.extend_from_slice(&[0, 0, 0, 13]);
        b.extend_from_slice(b"IHDR");
        b.extend_from_slice(&640u32.to_be_bytes());
        b.extend_from_slice(&480u32.to_be_bytes());
        assert_eq!(image_dimensions(&b), Some((640, 480)));
    }

    #[test]
    fn jpeg_masse_ueberspringt_vorspann() {
        // FFD8, dann ein APP0-Segment das uebersprungen werden muss, dann SOF0.
        let mut b = vec![0xFF, 0xD8];
        b.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x08, 1, 2, 3, 4, 5, 6]);
        b.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x11, 0x08]);
        b.extend_from_slice(&1080u16.to_be_bytes());
        b.extend_from_slice(&1920u16.to_be_bytes());
        b.extend_from_slice(&[0; 8]);
        assert_eq!(image_dimensions(&b), Some((1920, 1080)));
    }

    #[test]
    fn unbekannte_bytes_geben_nichts_zurueck() {
        assert_eq!(image_dimensions(b"nur irgendein textinhalt hier"), None);
        assert_eq!(image_dimensions(b"kurz"), None);
    }

    #[test]
    fn yolo_zeile_wird_begrenzt() {
        let b = BoxAnn { cls: 2, x: 0.5, y: 0.25, w: 1.5, h: 0.1 };
        let n = crate::yolo_export::norm_box(b.cls, b.x, b.y, b.w, b.h).unwrap();
        assert_eq!(crate::yolo_export::label_line(&n), "2 0.500000 0.250000 1.000000 0.100000");
    }

    #[test]
    fn yolo_datei_lesen_inklusive_polygon() {
        let text = "0 0.5 0.5 0.2 0.4\n\
                    # Kommentar wird ignoriert\n\
                    1 0.1 0.1 0.3 0.1 0.3 0.5 0.1 0.5\n\
                    kaputt\n";
        let boxes = parse_yolo_label(text);
        assert_eq!(boxes.len(), 2);
        assert_eq!(boxes[0], BoxAnn { cls: 0, x: 0.5, y: 0.5, w: 0.2, h: 0.4 });
        // Das Polygon bekommt seine umschliessende Box.
        let p = boxes[1];
        assert_eq!(p.cls, 1);
        assert!((p.x - 0.2).abs() < 1e-9, "x war {}", p.x);
        assert!((p.w - 0.2).abs() < 1e-9, "w war {}", p.w);
        assert!((p.h - 0.4).abs() < 1e-9, "h war {}", p.h);
    }

    #[test]
    fn labelpfade_folgen_der_ultralytics_konvention() {
        let paths = label_paths_for_image(Path::new("/daten/train/images/bild_01.jpg"));
        assert!(paths.iter().any(|p| p.ends_with("train/images/bild_01.txt")));
        assert!(paths.iter().any(|p| p.ends_with("train/labels/bild_01.txt")));
    }

    #[test]
    fn klassennamen_aus_yaml_in_allen_schreibweisen() {
        assert_eq!(class_names_from_yaml("names: [Lift, Sky]"), vec!["Lift", "Sky"]);
        assert_eq!(class_names_from_yaml("nc: 2\nnames:\n  - Lift\n  - Sky\n"), vec!["Lift", "Sky"]);
        assert_eq!(class_names_from_yaml("names:\n  0: Lift\n  1: Sky\n"), vec!["Lift", "Sky"]);
        assert!(class_names_from_yaml("path: /daten\n").is_empty());
    }

    #[test]
    fn klassenluecke_im_mapping_bekommt_platzhalter() {
        let names = class_names_from_yaml("names:\n  0: Lift\n  2: Mast\n");
        assert_eq!(names, vec!["Lift", "Klasse 1", "Mast"]);
    }

    /// Eigener Temp-Ordner, damit die Tests nichts im Projekt hinterlassen.
    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("ft_studio_{}_{}", tag, uuid::Uuid::new_v4()));
            fs::create_dir_all(&dir).unwrap();
            TempDir(dir)
        }
        fn path(&self) -> &Path { &self.0 }
    }
    impl Drop for TempDir {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }

    fn sample(id: &str, status: &str) -> StudioSample {
        StudioSample {
            id: id.to_string(), media: format!("ab/{}.jpg", id), mime: "image/jpeg".to_string(),
            content: None, status: status.to_string(), ann: Annotation::default(),
            src: SampleSource { page: None, kind: "import".to_string(), origin: Some(format!("/daten/{}.jpg", id)),
                license: None, at: "2026-09-16T08:00:00Z".to_string() },
            meta: SampleMeta { start: None, end: None, w: 1000, h: 500, group: None, ..Default::default() },
            abs_path: String::new(), doubt: None,
        }
    }

    #[test]
    fn angehaengte_events_ueberschreiben_den_basiszustand() {
        // Das ist der Kern der Ablage: samples.jsonl bleibt beim Labeln
        // unberuehrt, die Aenderung steht in events.jsonl. Wird beides nicht
        // zusammengefaltet, sieht der Nutzer nach dem Neustart seine Arbeit nicht.
        let dir = TempDir::new("events");
        append_jsonl(&samples_path(dir.path()), &sample("s_1", "new")).unwrap();
        append_jsonl(&samples_path(dir.path()), &sample("s_2", "new")).unwrap();
        append_jsonl(&events_path(dir.path()), &AnnEvent { confidence: None,
            sample_id: "s_2".to_string(), status: "confirmed".to_string(),
            boxes: vec![BoxAnn { cls: 1, x: 0.5, y: 0.5, w: 0.2, h: 0.2 }],
            label: None, target: None,
            at: "2026-09-16T09:00:00Z".to_string(),
        }).unwrap();

        let loaded = load_samples(dir.path());
        assert_eq!(loaded.len(), 2, "kein Sample darf durch ein Event dazukommen");
        assert_eq!(loaded[0].status, "new");
        assert_eq!(loaded[1].status, "confirmed");
        assert_eq!(loaded[1].ann.boxes.len(), 1);
    }

    #[test]
    fn spaeteres_event_gewinnt() {
        let dir = TempDir::new("letztes");
        append_jsonl(&samples_path(dir.path()), &sample("s_1", "new")).unwrap();
        for status in ["confirmed", "skipped"] {
            append_jsonl(&events_path(dir.path()), &AnnEvent { confidence: None,
                sample_id: "s_1".to_string(), status: status.to_string(),
                boxes: vec![], label: None, target: None,
                at: "2026-09-16T09:00:00Z".to_string(),
            }).unwrap();
        }
        assert_eq!(load_samples(dir.path())[0].status, "skipped");
    }

    #[test]
    fn halbe_zeile_macht_das_projekt_nicht_unlesbar() {
        // Stromausfall mitten im Schreiben: die kaputte Zeile faellt weg,
        // der Rest bleibt lesbar.
        let dir = TempDir::new("kaputt");
        append_jsonl(&samples_path(dir.path()), &sample("s_1", "new")).unwrap();
        let mut f = OpenOptions::new().append(true).open(samples_path(dir.path())).unwrap();
        write!(f, "{{\"id\":\"s_2\",\"med").unwrap();
        drop(f);
        assert_eq!(load_samples(dir.path()).len(), 1);
    }

    fn textsample(id: &str, text: &str, label: Option<&str>) -> StudioSample {
        StudioSample {
            id: id.to_string(), media: String::new(), mime: "text/plain".to_string(),
            content: Some(text.to_string()), status: "confirmed".to_string(),
            ann: Annotation { confidence: None, boxes: vec![], label: label.map(str::to_string), target: None },
            src: SampleSource { page: None, kind: "import".to_string(), origin: Some("/daten/x.csv".to_string()),
                license: None, at: "2026-09-20T08:00:00Z".to_string() },
            meta: SampleMeta::default(), abs_path: String::new(), doubt: None,
        }
    }

    fn audiosample(id: &str, label: Option<&str>, ziel: Option<&str>) -> StudioSample {
        StudioSample {
            id: id.to_string(), media: format!("ab/{}.wav", id), mime: "audio/wav".to_string(),
            content: None, status: "confirmed".to_string(),
            ann: Annotation { confidence: None, boxes: vec![], label: label.map(str::to_string),
                target: ziel.map(str::to_string) },
            src: SampleSource { page: None, kind: "record".to_string(), origin: Some("Aufnahme".to_string()),
                license: None, at: "2026-09-20T08:00:00Z".to_string() },
            meta: SampleMeta::default(), abs_path: String::new(), doubt: None,
        }
    }

    #[test]
    fn robots_untersagtes_bleibt_untersagt() {
        let robots = "User-agent: *\nDisallow: /privat/\nDisallow: /intern\n";
        assert!(!robots_erlaubt(robots, "FrameTrain", "/privat/bild.jpg"));
        assert!(!robots_erlaubt(robots, "FrameTrain", "/intern/seite"));
        assert!(robots_erlaubt(robots, "FrameTrain", "/oeffentlich/bild.jpg"));
    }

    #[test]
    fn robots_laengere_regel_gewinnt() {
        // Eine Ausnahme innerhalb eines gesperrten Bereichs muss greifen.
        let robots = "User-agent: *\nDisallow: /bilder/\nAllow: /bilder/frei/\n";
        assert!(!robots_erlaubt(robots, "FrameTrain", "/bilder/geheim.jpg"));
        assert!(robots_erlaubt(robots, "FrameTrain", "/bilder/frei/a.jpg"));
    }

    #[test]
    fn robots_gruppe_fuer_uns_schlaegt_die_allgemeine() {
        let robots = "User-agent: *\nDisallow: /\n\nUser-agent: frametrain-datasetstudio\nDisallow:\n";
        assert!(robots_erlaubt(robots, "FrameTrain-DatasetStudio", "/irgendwas"));
        // Ein anderer Name faellt unter die allgemeine Sperre.
        assert!(!robots_erlaubt(robots, "EinAndererBot", "/irgendwas"));
    }

    #[test]
    fn ohne_robots_ist_nichts_gesperrt() {
        assert!(robots_erlaubt("", "FrameTrain", "/a/b.jpg"));
        assert!(robots_erlaubt("# nur ein Kommentar\n", "FrameTrain", "/a"));
    }

    #[test]
    fn html_wird_zu_lesbarem_text() {
        let html = "<html><head><style>p{color:red}</style><script>alert(1)</script></head>\
                    <body><h1>Der Lift</h1><p>steht &amp; wartet.</p></body></html>";
        let text = html_zu_text(html);
        assert!(text.contains("Der Lift"), "{}", text);
        assert!(text.contains("steht & wartet."), "{}", text);
        assert!(!text.contains("alert"), "Skript blieb stehen: {}", text);
        assert!(!text.contains("color:red"), "Stil blieb stehen: {}", text);
    }

    #[test]
    fn dateiendung_kommt_aus_dem_typ_sonst_aus_der_adresse() {
        assert_eq!(ext_aus_typ("image/jpeg", "https://x.de/a"), Some("jpg".to_string()));
        assert_eq!(ext_aus_typ("", "https://x.de/a.PNG?v=2"), Some("png".to_string()));
        assert_eq!(ext_aus_typ("text/html", "https://x.de/seite"), None);
    }

    #[test]
    fn audioexport_klassifikation_wird_als_klassenordner_erkannt() {
        let dir = TempDir::new("audioklassen");
        let media = dir.path().join("media/ab");
        fs::create_dir_all(&media).unwrap();
        for id in ["s_1", "s_2"] {
            fs::write(media.join(format!("{}.wav", id)), vec![0u8; 32]).unwrap();
        }
        let project = StudioProject {
            id: "sp_a".to_string(), name: "Ansagen".to_string(), modality: "audio".to_string(),
            task: "classification".to_string(), target_format: "folder_class".to_string(),
            classes: vec!["ansage".to_string(), "stoerung".to_string()],
            created_at: "x".to_string(), updated_at: "x".to_string(),
        };
        let s1 = audiosample("s_1", Some("ansage"), None);
        let s2 = audiosample("s_2", Some("stoerung"), None);
        // Ohne Klasse gehoert die Aufnahme nicht in einen Klassifikations-Export.
        let s3 = audiosample("s_3", None, None);
        let out = dir.path().join("out");
        fs::create_dir_all(&out).unwrap();
        let daten = write_audio_export(&project, &[&s1, &s2, &s3], &dir.path().join("media"), &out, 0.0, 0.0).unwrap().0;

        assert!(daten.join("ansage/s_1.wav").exists());
        assert!(daten.join("stoerung/s_2.wav").exists());
        assert!(!daten.join("s_3.wav").exists(), "Aufnahme ohne Klasse darf nicht mit");
        // Die Beipackzettel liegen ueber dem registrierten Ordner, damit dessen
        // Wurzel dateifrei bleibt.
        assert!(out.join("PROVENANCE.csv").exists());
        assert!(!daten.join("PROVENANCE.csv").exists());

        let analysis = crate::dataset_manager::detect_dataset_type(&daten);
        assert_eq!(analysis.detected_type.as_str(), "folder_class",
            "erkannt als {:?}", analysis.detected_type);
    }

    #[test]
    fn audioexport_transkript_legt_die_txt_daneben() {
        let dir = TempDir::new("audiotext");
        let media = dir.path().join("media/ab");
        fs::create_dir_all(&media).unwrap();
        fs::write(media.join("s_1.wav"), vec![0u8; 32]).unwrap();
        let project = StudioProject {
            id: "sp_t".to_string(), name: "Durchsagen".to_string(), modality: "audio".to_string(),
            task: "transcript".to_string(), target_format: "audio_transcript".to_string(),
            classes: vec![], created_at: "x".to_string(), updated_at: "x".to_string(),
        };
        let s1 = audiosample("s_1", None, Some("Der Lift faehrt gleich weiter"));
        let out = dir.path().join("out");
        fs::create_dir_all(&out).unwrap();
        let daten = write_audio_export(&project, &[&s1], &dir.path().join("media"), &out, 0.0, 0.0).unwrap().0;

        assert!(daten.join("s_1.wav").exists());
        assert_eq!(fs::read_to_string(daten.join("s_1.txt")).unwrap(),
            "Der Lift faehrt gleich weiter");
        assert!(out.join("PROVENANCE.csv").exists());
        assert!(!daten.join("PROVENANCE.csv").exists(), "Beipackzettel gehoert nicht zu den Daten");

        let analysis = crate::dataset_manager::detect_dataset_type(&daten);
        assert_eq!(analysis.detected_type.as_str(), "audio_transcript",
            "erkannt als {:?}", analysis.detected_type);
    }

    #[test]
    fn textexport_schreibt_die_spalten_der_train_engine() {
        // text,label ist nicht frei gewaehlt — seq_classification liest genau
        // diese Spalten. Und ein Komma im Text darf die Datei nicht zerreissen.
        let dir = TempDir::new("textexport");
        let project = StudioProject {
            id: "sp_t".to_string(), name: "Rueckmeldungen".to_string(),
            modality: "text".to_string(), task: "classification".to_string(),
            target_format: "flat_file".to_string(),
            classes: vec!["beschwerde".to_string(), "lob".to_string()],
            created_at: "x".to_string(), updated_at: "x".to_string(),
        };
        let s1 = textsample("s_1", "Der Lift stand still, zweimal", Some("beschwerde"));
        let s2 = textsample("s_2", "Tolle Piste", Some("lob"));
        let out = dir.path().join("out");
        fs::create_dir_all(&out).unwrap();
        let (daten, _) = write_text_export(&project, &[&s1, &s2], &out, 0.8, 0.1).unwrap();

        let csv = fs::read_to_string(daten.join("data.csv")).unwrap();
        let tabelle = parse_csv(&csv);
        assert_eq!(tabelle[0], vec!["text", "label"]);
        assert_eq!(tabelle[1], vec!["Der Lift stand still, zweimal", "beschwerde"]);
        assert_eq!(tabelle[2], vec!["Tolle Piste", "lob"]);
        assert!(out.join("PROVENANCE.csv").exists());
        assert!(out.join("DATA_CARD.md").exists());
    }

    #[test]
    fn textexport_legt_nur_trainingsdaten_in_den_registrierten_ordner() {
        // Die Train Engine liest bei ungeteiltem Text jede CSV im Ordner. Lag
        // PROVENANCE.csv neben data.csv, lief die Herkunftstabelle als
        // Trainingsdaten mit — und die App warnte vor gemischten Dateitypen.
        let dir = TempDir::new("textexport_ordner");
        let project = StudioProject {
            id: "sp_t".to_string(), name: "Rueckmeldungen".to_string(),
            modality: "text".to_string(), task: "classification".to_string(),
            target_format: "flat_file".to_string(),
            classes: vec!["lob".to_string()],
            created_at: "x".to_string(), updated_at: "x".to_string(),
        };
        let s1 = textsample("s_1", "Tolle Piste", Some("lob"));
        let out = dir.path().join("out");
        fs::create_dir_all(&out).unwrap();
        let (daten, _) = write_text_export(&project, &[&s1], &out, 0.8, 0.1).unwrap();

        assert_ne!(daten, out, "registriert werden darf nicht der Ordner mit den Beipackzetteln");
        let dateien: Vec<String> = fs::read_dir(&daten).unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string()).collect();
        assert_eq!(dateien, vec!["data.csv".to_string()]);

        let analysis = crate::dataset_manager::detect_dataset_type(&daten);
        assert_eq!(analysis.detected_type.as_str(), "flat_file");
        assert!(analysis.warnings.iter().all(|w| !w.contains("gemischte")),
            "Warnungen: {:?}", analysis.warnings);
    }

    #[test]
    fn textexport_teilt_in_train_val_test() {
        // Vorher kam eine einzige data.csv heraus, obwohl der Export einen Split versprach.
        let dir = TempDir::new("textexport_split");
        let project = StudioProject {
            id: "sp_t".to_string(), name: "Stimmung".to_string(),
            modality: "text".to_string(), task: "classification".to_string(),
            target_format: "flat_file".to_string(),
            classes: vec!["neg".to_string(), "pos".to_string()],
            created_at: "x".to_string(), updated_at: "x".to_string(),
        };
        let samples: Vec<StudioSample> = (0..40)
            .map(|i| textsample(&format!("s_{}", i), &format!("Text {}", i), Some(if i % 2 == 0 { "neg" } else { "pos" })))
            .collect();
        let refs: Vec<&StudioSample> = samples.iter().collect();
        let out = dir.path().join("out");
        fs::create_dir_all(&out).unwrap();
        let (daten, splits) = write_text_export(&project, &refs, &out, 0.8, 0.1).unwrap();
        assert_eq!(splits.len(), 40);
        let zeilen = |sp: &str| fs::read_to_string(daten.join(sp).join("data.csv")).map(|c| c.lines().count() - 1).unwrap_or(0);
        assert_eq!(zeilen("train") + zeilen("val") + zeilen("test"), 40);
        assert!(zeilen("train") > zeilen("val") && zeilen("val") > 0 && zeilen("test") > 0);
        assert_eq!(crate::dataset_manager::detect_dataset_type(&daten).detected_type.as_str(), "pre_split");
    }

    #[test]
    fn textexport_schreibt_paare_als_jsonl() {
        let dir = TempDir::new("paare");
        let project = StudioProject {
            id: "sp_p".to_string(), name: "Umformulieren".to_string(),
            modality: "text".to_string(), task: "pairs".to_string(),
            target_format: "flat_file".to_string(), classes: vec![],
            created_at: "x".to_string(), updated_at: "x".to_string(),
        };
        let mut s1 = textsample("s_1", "Der Lift steht", None);
        s1.ann.target = Some("Die Bahn ist ausser Betrieb".to_string());
        // Ohne Zieltext gehoert die Zeile nicht in den Export.
        let s2 = textsample("s_2", "Ohne Ziel", None);
        let out = dir.path().join("out");
        fs::create_dir_all(&out).unwrap();
        let (daten, _) = write_text_export(&project, &[&s1, &s2], &out, 0.8, 0.1).unwrap();

        let jsonl = fs::read_to_string(daten.join("data.jsonl")).unwrap();
        let zeilen: Vec<&str> = jsonl.lines().filter(|l| !l.trim().is_empty()).collect();
        assert_eq!(zeilen.len(), 1, "die Zeile ohne Ziel darf nicht mit");
        let v: serde_json::Value = serde_json::from_str(zeilen[0]).unwrap();
        assert_eq!(v["source"], "Der Lift steht");
        assert_eq!(v["target"], "Die Bahn ist ausser Betrieb");
    }

    #[test]
    fn export_wird_als_yolo_wiedererkannt() {
        // Der Export ist nur dann etwas wert, wenn die App ihn hinterher als
        // YOLO erkennt — sonst bleibt das Training gesperrt.
        let dir = TempDir::new("export");
        let media = dir.path().join("media/ab");
        fs::create_dir_all(&media).unwrap();
        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        png.extend_from_slice(&[0, 0, 0, 13]);
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&64u32.to_be_bytes());
        png.extend_from_slice(&64u32.to_be_bytes());

        let mut s1 = sample("s_1", "confirmed");
        s1.media = "ab/s_1.png".to_string();
        s1.ann.boxes = vec![BoxAnn { cls: 0, x: 0.5, y: 0.5, w: 0.25, h: 0.5 }];
        let mut s2 = sample("s_2", "confirmed");
        s2.media = "ab/s_2.png".to_string();
        s2.src.origin = Some("/daten/mit,komma.png".to_string());
        fs::write(media.join("s_1.png"), &png).unwrap();
        fs::write(media.join("s_2.png"), &png).unwrap();

        let project = StudioProject {
            id: "sp_1".to_string(), name: "Ski".to_string(), modality: "image".to_string(),
            task: "bbox".to_string(), target_format: "yolo_bbox".to_string(),
            classes: vec!["Lift".to_string(), "Sky".to_string()],
            created_at: "x".to_string(), updated_at: "x".to_string(),
        };
        let out = dir.path().join("out");
        fs::create_dir_all(&out).unwrap();
        write_yolo_export(&project, &[&s1, &s2], &dir.path().join("media"), &out, 0.0, 0.0).unwrap();

        let analysis = crate::dataset_manager::detect_dataset_type(&out);
        assert!(matches!(analysis.detected_type, crate::dataset_manager::DatasetType::YoloBbox),
            "erkannt als {:?}", analysis.detected_type);

        assert_eq!(fs::read_to_string(out.join("labels/s_1.txt")).unwrap(),
            "0 0.500000 0.500000 0.250000 0.500000\n");
        // Ein Bild ohne Box bekommt eine leere Labeldatei, keine fehlende —
        // sonst gilt es als unbeschriftet statt als Negativbeispiel.
        assert_eq!(fs::read_to_string(out.join("labels/s_2.txt")).unwrap(), "");
        assert_eq!(fs::read_to_string(out.join("classes.txt")).unwrap(), "Lift\nSky\n");

        let prov = fs::read_to_string(out.join("PROVENANCE.csv")).unwrap();
        assert!(prov.contains("\"/daten/mit,komma.png\""), "Herkunft fehlt oder ist unquotiert: {}", prov);
        assert!(out.join("DATA_CARD.md").exists());
    }

    #[test]
    fn csv_lesen_haelt_kommas_und_anfuehrungszeichen_zusammen() {
        let t = "text,label\n\"Hallo, Welt\",gruss\n\"er sagte \"\"hi\"\"\",zitat\n";
        let tabelle = parse_csv(t);
        assert_eq!(tabelle.len(), 3);
        assert_eq!(tabelle[1], vec!["Hallo, Welt", "gruss"]);
        assert_eq!(tabelle[2], vec!["er sagte \"hi\"", "zitat"]);
    }

    #[test]
    fn csv_lesen_kommt_mit_zeilenumbruch_im_feld_klar() {
        // Ein Textfeld darf einen Absatz enthalten — das zerriss frueher jede
        // selbstgebaute Zerlegung an \n.
        let tabelle = parse_csv("text,label\n\"Zeile eins\nZeile zwei\",lang\n");
        assert_eq!(tabelle.len(), 2);
        assert_eq!(tabelle[1][0], "Zeile eins\nZeile zwei");
        assert_eq!(tabelle[1][1], "lang");
    }

    #[test]
    fn csv_lesen_versteht_windows_zeilenenden() {
        let tabelle = parse_csv("a,b\r\n1,2\r\n");
        assert_eq!(tabelle, vec![vec!["a", "b"], vec!["1", "2"]]);
    }

    #[test]
    fn textquelle_csv_erkennt_spalten_und_labels() {
        let dir = TempDir::new("csv");
        let datei = dir.path().join("daten.csv");
        fs::write(&datei, "text,label\nDer Lift steht,defekt\nSchoene Piste,ok\n").unwrap();

        let textquelle::Quelle { kind, spalten, rows, .. } = textquelle::lesen(&datei, None, None, false).unwrap();
        assert_eq!(kind, "csv");
        assert_eq!(spalten, vec!["text", "label"]);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].text, "Der Lift steht");
        assert_eq!(rows[0].label.as_deref(), Some("defekt"));
    }

    #[test]
    fn textquelle_ohne_kopfzeile_nimmt_die_erste_spalte() {
        let dir = TempDir::new("nokopf");
        let datei = dir.path().join("roh.csv");
        fs::write(&datei, "Der Lift steht\nSchoene Piste\n").unwrap();

        let textquelle::Quelle { kind: _, spalten, rows, .. } = textquelle::lesen(&datei, None, None, false).unwrap();
        assert_eq!(spalten, vec!["Spalte 1"]);
        assert_eq!(rows.len(), 2, "beide Zeilen sind Daten, keine davon ist ein Kopf");
        assert_eq!(rows[0].text, "Der Lift steht");
        assert!(rows[0].label.is_none());
    }

    #[test]
    fn textquelle_ordner_nimmt_den_unterordner_als_klasse() {
        let dir = TempDir::new("ordner");
        fs::create_dir_all(dir.path().join("beschwerde")).unwrap();
        fs::create_dir_all(dir.path().join("lob")).unwrap();
        fs::write(dir.path().join("beschwerde/a.txt"), "Der Lift stand still").unwrap();
        fs::write(dir.path().join("lob/b.txt"), "Tolle Piste").unwrap();
        // Direkt im Wurzelordner: kein Unterordner, also kein Label.
        fs::write(dir.path().join("c.txt"), "Ohne Zuordnung").unwrap();

        let textquelle::Quelle { kind, spalten: _, rows, .. } = textquelle::lesen(dir.path(), None, None, false).unwrap();
        assert_eq!(kind, "folder");
        assert_eq!(rows.len(), 3);
        let label_von = |t: &str| rows.iter().find(|r| r.text.contains(t))
            .and_then(|r| r.label.clone());
        assert_eq!(label_von("Lift").as_deref(), Some("beschwerde"));
        assert_eq!(label_von("Piste").as_deref(), Some("lob"));
        assert_eq!(label_von("Zuordnung"), None);
    }

    #[test]
    fn textquelle_jsonl_liest_source_und_target() {
        let dir = TempDir::new("jsonl");
        let datei = dir.path().join("paare.jsonl");
        fs::write(&datei, "{\"source\":\"Hallo\",\"target\":\"Moin\"}\n{\"source\":\"Tschuess\",\"target\":\"Ciao\"}\n").unwrap();

        let textquelle::Quelle { kind, spalten, rows, .. } = textquelle::lesen(&datei, None, None, false).unwrap();
        assert_eq!(kind, "jsonl");
        assert!(spalten.contains(&"source".to_string()));
        assert_eq!(rows[0].text, "Hallo");
        assert_eq!(rows[0].label.as_deref(), Some("Moin"));
    }

    #[test]
    fn textquelle_paare_liest_den_zieltext_und_seine_spaltennamen() {
        let dir = TempDir::new("paarquelle");
        let f = dir.path().join("a.csv");
        fs::write(&f, "source,target\nHow are you?,Wie geht es dir?\n").unwrap();
        let textquelle::Quelle { kind: _, spalten: _, rows, .. } = textquelle::lesen(&f, None, None, true).unwrap();
        assert_eq!((rows[0].text.as_str(), rows[0].label.as_deref()), ("How are you?", Some("Wie geht es dir?")));
        // Frage/Antwort ist in einem Klassenprojekt keine bekannte Kopfzeile, bei Paaren schon.
        fs::write(&f, "question,answer\nWas ist 6 mal 7?,42\n").unwrap();
        let textquelle::Quelle { kind: _, spalten: _, rows, .. } = textquelle::lesen(&f, None, None, true).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].label.as_deref(), Some("42"));
        // Eine Antwort als Zahl geht in JSONL nicht verloren.
        let j = dir.path().join("a.jsonl");
        fs::write(&j, "{\"prompt\":\"6*7\",\"completion\":42}\n").unwrap();
        let textquelle::Quelle { kind: _, spalten: _, rows, .. } = textquelle::lesen(&j, None, None, true).unwrap();
        assert_eq!((rows[0].text.as_str(), rows[0].label.as_deref()), ("6*7", Some("42")));
        // Auch Klassen als Zahl kommen an.
        fs::write(&j, "{\"text\":\"hallo\",\"label\":0}\n").unwrap();
        let textquelle::Quelle { kind: _, spalten: _, rows, .. } = textquelle::lesen(&j, None, None, false).unwrap();
        assert_eq!(rows[0].label.as_deref(), Some("0"));
    }

    #[test]
    fn ordner_pruefen_kennt_audio_und_text() {
        let dir = TempDir::new("inspect_media");
        for (d, f) in [("eins", "a.wav"), ("eins", "b.wav"), ("zwei", "c.wav")] {
            fs::create_dir_all(dir.path().join(d)).unwrap();
            fs::write(dir.path().join(d).join(f), b"RIFF").unwrap();
        }
        fs::write(dir.path().join("eins/a.txt"), "hallo").unwrap();
        let r = inspect_media(dir.path()).unwrap();
        assert_eq!((r.audio, r.images, r.transcripts), (3, 0, 1));
        assert_eq!(r.class_folders.get("eins"), Some(&2));
        let t = TempDir::new("inspect_text");
        fs::create_dir_all(t.path().join("lob")).unwrap();
        fs::write(t.path().join("lob/a.txt"), "gut").unwrap();
        assert_eq!(inspect_media(t.path()).unwrap().texts, 1);
        assert!(inspect_media(TempDir::new("leer").path()).is_err());
    }

    #[test]
    fn herkunft_zeigt_nach_dem_datasetimport_nicht_auf_den_zwischenordner() {
        let dir = TempDir::new("herkunft");
        let mut a = sample("s_1", "confirmed");
        a.src.origin = Some("/cache/fetch/abc/staged/images/000012_hund.jpg".to_string());
        let mut b = sample("s_2", "confirmed");
        b.src.origin = Some("/daten/eigenes.jpg".to_string());
        append_jsonl(&samples_path(dir.path()), &a).unwrap();
        append_jsonl(&samples_path(dir.path()), &b).unwrap();
        assert_eq!(herkunft_umschreiben(dir.path(), "/cache/fetch/abc", "coco128").unwrap(), 1);
        let s = load_samples(dir.path());
        assert_eq!(s[0].src.origin.as_deref(), Some("Dataset: coco128/hund.jpg"));
        assert_eq!(s[1].src.origin.as_deref(), Some("/daten/eigenes.jpg"));
    }

    #[test]
    fn mengenvergleich_meldet_nur_echte_widersprueche() {
        let v = |xs: &[&str]| -> Vec<String> { xs.iter().map(|s| s.to_string()).collect() };

        // Drei Baeume statt zwei sind kein Widerspruch — verglichen werden
        // Mengen, nicht Anzahlen.
        let (missing, extra) = compare_class_sets(&v(&["tree", "tree"]), &v(&["Tree", "Tree", "Tree"]));
        assert!(missing.is_empty() && extra.is_empty(), "missing {:?}, extra {:?}", missing, extra);

        // Das Modell sieht einen Lift, im Label steht keiner.
        let (missing, _) = compare_class_sets(&v(&["tree"]), &v(&["Tree", "Lift"]));
        assert_eq!(missing, vec!["lift"]);

        // Im Label steht Ski, das Modell sieht keinen.
        let (_, extra) = compare_class_sets(&v(&["Ski", "tree"]), &v(&["tree"]));
        assert_eq!(extra, vec!["ski"]);
    }

    #[test]
    fn labels_werden_ueber_namen_umgeschrieben_nicht_ueber_zahlen() {
        // Der echte Fall: die Labeldateien in yolo8n_data stammen aus einem
        // Datensatz mit 13 Klassen, das Projekt hat sechs in anderer Reihenfolge.
        // Eine 0 heisst dort "Tree" und hier "Ski" — wer die Zahl uebernimmt,
        // beschriftet 463 Bilder falsch und merkt es erst im Training.
        let quelle: Vec<String> = ["Tree", "Stone", "Person", "Hole", "Building", "Stick",
            "Emptyspace", "Lift", "Slopesign", "Slopeborder", "Sky", "Generallobstacle", "Offroad"]
            .iter().map(|s| s.to_string()).collect();
        let mut projekt: Vec<String> = ["Ski", "Emptyspace", "generallobstacle", "tree", "person", "sky"]
            .iter().map(|s| s.to_string()).collect();

        let b = |cls: usize| BoxAnn { cls, x: 0.5, y: 0.5, w: 0.2, h: 0.2 };
        let (boxen, neu, unbekannt) = remap_boxes(&[b(0), b(2), b(10), b(1)], &quelle, &mut projekt);

        // Tree -> "tree" (Index 3), Person -> "person" (4), Sky -> "sky" (5).
        assert_eq!(boxen[0].cls, 3, "Tree landete auf {}", projekt[boxen[0].cls]);
        assert_eq!(boxen[1].cls, 4);
        assert_eq!(boxen[2].cls, 5);
        // Stone kennt das Projekt nicht und bekommt einen eigenen Platz.
        assert_eq!(projekt[boxen[3].cls], "Stone");
        assert_eq!(neu, vec!["Stone"]);
        assert!(unbekannt.is_empty());

        // Und das Entscheidende: keine Box ist auf "Ski" gelandet.
        assert!(boxen.iter().all(|x| x.cls != 0), "eine Box wurde zu Ski");
    }

    #[test]
    fn geometrie_bleibt_beim_umschreiben_unangetastet() {
        let mut projekt = vec!["a".to_string()];
        let quelle = vec!["b".to_string()];
        let (boxen, _, _) = remap_boxes(
            &[BoxAnn { cls: 0, x: 0.25, y: 0.75, w: 0.1, h: 0.2 }], &quelle, &mut projekt);
        assert_eq!(boxen[0].x, 0.25);
        assert_eq!(boxen[0].y, 0.75);
        assert_eq!(boxen[0].w, 0.1);
        assert_eq!(boxen[0].h, 0.2);
    }

    #[test]
    fn id_jenseits_der_namensliste_wird_gemeldet_statt_verschluckt() {
        let mut projekt: Vec<String> = vec![];
        let quelle = vec!["Tree".to_string()];
        let (boxen, neu, unbekannt) = remap_boxes(
            &[BoxAnn { cls: 4, x: 0.5, y: 0.5, w: 0.2, h: 0.2 }], &quelle, &mut projekt);
        assert_eq!(boxen.len(), 1, "die Box darf nicht verschwinden");
        assert_eq!(projekt[boxen[0].cls], "Klasse 4");
        assert_eq!(neu, vec!["Klasse 4"]);
        assert_eq!(unbekannt, vec![4]);
    }

    #[test]
    fn modellklassen_finden_die_projektklassen_trotz_schreibweise() {
        // Die echten Namen: links was das Ski-Modell meldet, rechts was im
        // Projekt steht. Ohne den Vergleich ohne Gross-/Kleinschreibung haette
        // von sechs Klassen nur "Emptyspace" gepasst.
        let projekt: Vec<String> = ["Ski", "Emptyspace", "generallobstacle", "tree", "person", "sky"]
            .iter().map(|s| s.to_string()).collect();

        assert_eq!(class_index_for("Tree", &projekt), Some(3));
        assert_eq!(class_index_for("Person", &projekt), Some(4));
        assert_eq!(class_index_for("Sky", &projekt), Some(5));
        assert_eq!(class_index_for("Emptyspace", &projekt), Some(1));
        assert_eq!(class_index_for("Generallobstacle", &projekt), Some(2));

        // Was das Modell kennt und das Projekt nicht, darf nicht auf gut Glueck
        // irgendeiner Klasse zugeschlagen werden.
        assert_eq!(class_index_for("Offroad", &projekt), None);
        assert_eq!(class_index_for("Slopeborder", &projekt), None);
    }

    #[test]
    fn zuordnung_kommt_mit_umlauten_und_leerzeichen_klar() {
        let projekt = vec!["Bäume".to_string(), "Piste".to_string()];
        assert_eq!(class_index_for("BÄUME", &projekt), Some(0));
        assert_eq!(class_index_for("  piste  ", &projekt), Some(1));
        assert_eq!(class_index_for("Baeume", &projekt), None);
    }

    #[test]
    fn die_liste_liefert_die_zaehler_mit() {
        // Genau das fehlte: project.json soll die Zaehler nicht enthalten,
        // die Antwort an die Oberflaeche aber sehr wohl. Ein serde-Attribut
        // am Projekt-Typ trifft beides — deshalb zwei Typen, und deshalb
        // dieser Test.
        let project = StudioProject {
            id: "sp_1".to_string(), name: "Ski".to_string(), modality: "image".to_string(),
            task: "bbox".to_string(), target_format: "yolo_bbox".to_string(),
            classes: vec!["Ski".to_string()],
            created_at: "x".to_string(), updated_at: "y".to_string(),
        };

        let gespeichert = serde_json::to_value(&project).unwrap();
        assert!(gespeichert.get("sample_count").is_none(),
            "Zaehler haben in project.json nichts verloren: {}", gespeichert);

        let antwort = serde_json::to_value(StudioProjectView {
            project, sample_count: 11, confirmed_count: 10,
        }).unwrap();
        assert_eq!(antwort["sample_count"], 11);
        assert_eq!(antwort["confirmed_count"], 10);
        // flatten darf die Projektfelder nicht verschlucken.
        assert_eq!(antwort["name"], "Ski");
        assert_eq!(antwort["classes"][0], "Ski");
    }

    // ── Audio: die Endung muss zum Inhalt passen ────────────────────────
    //
    // Der Webview nennt jede Aufnahme "webm". Auf macOS ist es MP4. Wer sich
    // auf den Namen verlaesst, legt ein MP4 als .webm ab: der Abspieler bleibt
    // stumm und der Dataset-Import erkennt den Ordner spaeter gar nicht als
    // Audio, weil dessen Liste webm nicht enthaelt.

    fn mp4_kopf() -> Vec<u8> {
        let mut b = vec![0, 0, 0, 0x20];
        b.extend_from_slice(b"ftypiso5");
        b.extend_from_slice(&[0; 8]);
        b
    }

    #[test]
    fn mp4_aufnahme_wird_nicht_webm_genannt() {
        assert_eq!(audio_ext_from_bytes(&mp4_kopf()), Some("m4a"));
        assert_eq!(audio_ext_from_bytes(&[0x1A, 0x45, 0xDF, 0xA3, 1, 2]), Some("webm"));
        assert_eq!(audio_ext_from_bytes(b"OggS\0\0\0\0"), Some("ogg"));
        assert_eq!(audio_ext_from_bytes(b"RIFF\0\0\0\0WAVEfmt "), Some("wav"));
        assert_eq!(audio_ext_from_bytes(b"fLaC\0\0\0\0"), Some("flac"));
        assert_eq!(audio_ext_from_bytes(b"ID3\x04\0\0\0"), Some("mp3"));
        // Nichts Bekanntes: lieber nichts behaupten als raten.
        assert_eq!(audio_ext_from_bytes(b"einfach nur text"), None);
        assert_eq!(audio_ext_from_bytes(b"ab"), None);
    }

    #[test]
    fn falsch_benannte_aufnahmen_werden_beim_oeffnen_richtiggestellt() {
        let dir = TempDir::new("audio_reparatur");
        let d = dir.path();
        fs::create_dir_all(d.join("media").join("ab")).unwrap();
        fs::write(d.join("media").join("ab").join("h.webm"), mp4_kopf()).unwrap();

        let mut s = sample("s_1", "new");
        s.media = "ab/h.webm".to_string();
        s.mime = "audio/webm".to_string();
        write_jsonl(&samples_path(d), &[s]).unwrap();

        assert_eq!(repair_audio_exts(d), 1);
        assert!(d.join("media").join("ab").join("h.m4a").exists(), "Datei nicht umbenannt");
        assert!(!d.join("media").join("ab").join("h.webm").exists(), "alter Name blieb liegen");
        let danach: Vec<StudioSample> = read_jsonl(&samples_path(d));
        assert_eq!(danach[0].media, "ab/h.m4a");
        assert_eq!(danach[0].mime, "audio/mp4");

        // Zweiter Aufruf laeuft nicht noch einmal ueber alle Dateien.
        assert_eq!(repair_audio_exts(d), 0);
    }

    #[test]
    fn richtige_endungen_bleiben_unangetastet() {
        let dir = TempDir::new("audio_heil");
        let d = dir.path();
        fs::create_dir_all(d.join("media").join("cd")).unwrap();
        let mut wav = b"RIFF\0\0\0\0WAVE".to_vec();
        wav.extend_from_slice(&[0; 8]);
        fs::write(d.join("media").join("cd").join("h.wav"), &wav).unwrap();

        let mut s = sample("s_1", "new");
        s.media = "cd/h.wav".to_string();
        s.mime = "audio/wav".to_string();
        write_jsonl(&samples_path(d), &[s]).unwrap();

        assert_eq!(repair_audio_exts(d), 0);
        assert!(d.join("media").join("cd").join("h.wav").exists());
    }

    #[test]
    fn zaehlt_bestaetigte_labels_je_klasse() {
        // Bei Text und Audio stand in der Seitenleiste keine Verteilung —
        // das Backend zaehlte nur Boxen. Ob eine Klassifikation ausgewogen
        // ist, sah man nicht.
        let project = StudioProject {
            id: "sp_t".to_string(), name: "Meldungen".to_string(), modality: "text".to_string(),
            task: "classification".to_string(), target_format: "flat_file".to_string(),
            classes: vec!["Request".to_string(), "Error".to_string()],
            created_at: "x".to_string(), updated_at: "x".to_string(),
        };
        let a = textsample("s_1", "a", Some("request"));
        let b = textsample("s_2", "b", Some("Error"));
        let mut c = textsample("s_3", "c", Some("Error"));
        c.status = "suggested".to_string();
        let st = compute_stats(&project, &[a, b, c], 0);
        // Gross/klein wie beim Import egal; der Vorschlag zaehlt nicht mit.
        assert_eq!(st.per_class, vec![1, 1]);
        assert_eq!(st.confirmed, 2);
        // Ein Text hat nie Boxen — "bestaetigt ohne Box" ist dort kein Hinweis.
        assert_eq!(st.empty_confirmed, 0);
    }

    #[test]
    fn entfernte_samples_verschwinden_samt_datei() {
        let dir = TempDir::new("entfernen");
        let d = dir.path();
        fs::create_dir_all(d.join("media/ab")).unwrap();
        fs::write(d.join("media/ab/s_1.jpg"), b"x").unwrap();
        fs::write(d.join("media/ab/s_2.jpg"), b"y").unwrap();
        write_jsonl(&samples_path(d), &[sample("s_1", "new"), sample("s_2", "confirmed")]).unwrap();
        // Ein spaeteres Ereignis zum entfernten Sample darf es nicht zurueckholen.
        append_jsonl(&events_path(d), &AnnEvent { confidence: None,
            sample_id: "s_1".to_string(), status: "confirmed".to_string(),
            boxes: vec![], label: None, target: None, at: "x".to_string(),
        }).unwrap();

        assert_eq!(remove_samples(d, &["s_1".to_string()]).unwrap(), 1);
        let rest = load_samples(d);
        assert_eq!(rest.len(), 1);
        assert_eq!(rest[0].id, "s_2");
        assert!(!d.join("media/ab/s_1.jpg").exists(), "Datei blieb liegen");
        assert!(d.join("media/ab/s_2.jpg").exists());
    }

    #[test]
    fn text_bearbeiten_ersetzt_ihn_und_verweigert_dubletten() {
        let dir = TempDir::new("bearbeiten");
        let d = dir.path();
        write_jsonl(&samples_path(d), &[
            textsample("s_1", "Lift kaputt", Some("beschwerde")),
            textsample("s_2", "Piste top", Some("lob")),
        ]).unwrap();

        edit_text(d, "s_1", "  Der Lift ist kaputt  ").unwrap();
        let alle = load_samples(d);
        assert_eq!(alle[0].content.as_deref(), Some("Der Lift ist kaputt"));
        // Label bleibt, nur der Text aendert sich.
        assert_eq!(alle[0].ann.label.as_deref(), Some("beschwerde"));

        assert!(edit_text(d, "s_1", "Piste top").is_err(), "Dublette haette abgelehnt werden muessen");
        assert!(edit_text(d, "s_1", "   ").is_err(), "leerer Text haette abgelehnt werden muessen");
    }

    #[test]
    fn vorschlag_nimmt_zuerst_die_neuen_und_haelt_die_grenze() {
        let samples = vec![
            sample("s_1", "suggested"), sample("s_2", "confirmed"),
            sample("s_3", "new"), sample("s_4", "skipped"), sample("s_5", "new"),
        ];
        let alle: Vec<&str> = fuer_vorschlag(&samples, None).iter().map(|s| s.id.as_str()).collect();
        assert_eq!(alle, vec!["s_3", "s_5", "s_4", "s_1"], "Bestaetigtes nie, Neues zuerst");
        let zwei: Vec<&str> = fuer_vorschlag(&samples, Some(2)).iter().map(|s| s.id.as_str()).collect();
        assert_eq!(zwei, vec!["s_3", "s_5"]);
    }

    #[test]
    fn csv_feld_mit_komma_wird_gequotet() {
        assert_eq!(csv_field("a,b"), "\"a,b\"");
        assert_eq!(csv_field("sagt \"hallo\""), "\"sagt \"\"hallo\"\"\"");
        assert_eq!(csv_field("schlicht"), "schlicht");
    }

    fn klassen_sample(id: &str, label: &str, group: &str) -> StudioSample {
        let mut s = sample(id, "confirmed");
        s.ann.label = Some(label.to_string());
        s.meta.group = Some(group.to_string());
        s
    }

    #[test]
    fn bildklassen_export_wird_mit_und_ohne_aufteilung_erkannt() {
        let dir = TempDir::new("bildklassen");
        let media = dir.path().join("media");
        let mut samples = Vec::new();
        for i in 0..20 {
            let id = format!("s_{}", i);
            fs::create_dir_all(media.join("ab")).unwrap();
            fs::write(media.join(format!("ab/{}.jpg", id)), b"jpg").unwrap();
            samples.push(klassen_sample(&id, if i % 2 == 0 { "katze" } else { "hund" }, &format!("g{}", i / 2)));
        }
        let p = StudioProject { id: "p".into(), name: "Tiere".into(), modality: "image".into(), task: "classify".into(),
            target_format: "folder_class".into(), classes: vec!["katze".into(), "hund".into()],
            created_at: String::new(), updated_at: String::new() };
        let refs: Vec<&StudioSample> = samples.iter().collect();

        let out = dir.path().join("ohne");
        let (daten, exp, splits, _) = write_class_export(None, &p, &refs, &media, &out, 0.0, 0.0).unwrap();
        assert_eq!(exp.len(), 20);
        assert!(splits.iter().all(|s| s.is_none()));
        let a = crate::dataset_manager::detect_dataset_type(&daten);
        assert!(matches!(a.detected_type, crate::dataset_manager::DatasetType::FolderClass), "erkannt als {:?}", a.detected_type);
        assert!(out.join("PROVENANCE.csv").exists() && !daten.join("PROVENANCE.csv").exists());

        let out = dir.path().join("mit");
        let (daten, _, splits, _) = write_class_export(None, &p, &refs, &media, &out, 0.6, 0.4).unwrap();
        let a = crate::dataset_manager::detect_dataset_type(&daten);
        assert!(matches!(a.detected_type, crate::dataset_manager::DatasetType::PreSplit), "erkannt als {:?}", a.detected_type);
        // Beide Samples einer Gruppe liegen im selben Teil.
        for g in 0..10 {
            assert_eq!(splits[2 * g], splits[2 * g + 1], "Gruppe g{} zerrissen", g);
        }
        let r = quality::baue_report(&p, &refs, &splits, &HashMap::new());
        assert!(r.group_leaks.is_empty());
        assert_eq!(r.per_class, vec![("katze".to_string(), 10), ("hund".to_string(), 10)]);
    }

    #[test]
    fn eine_gruppe_mit_aufteilung_bleibt_ein_erkennbarer_klassenordner() {
        // Ein einziges Video in Abschnitten: 80/20 kann nichts in val legen.
        // Frueher entstand dataset/train/<klasse> allein — "Typ nicht erkannt".
        let dir = TempDir::new("einegruppe");
        let media = dir.path().join("media");
        fs::create_dir_all(media.join("ab")).unwrap();
        let mut samples = Vec::new();
        for i in 0..4 {
            let id = format!("s_{}", i);
            fs::write(media.join(format!("ab/{}.jpg", id)), b"jpg").unwrap();
            samples.push(klassen_sample(&id, if i % 2 == 0 { "katze" } else { "hund" }, "eine"));
        }
        let p = StudioProject { id: "p".into(), name: "Eins".into(), modality: "image".into(), task: "classify".into(),
            target_format: "folder_class".into(), classes: vec!["katze".into(), "hund".into()],
            created_at: String::new(), updated_at: String::new() };
        let refs: Vec<&StudioSample> = samples.iter().collect();
        let out = dir.path().join("o");
        let (daten, _, splits, _) = write_class_export(None, &p, &refs, &media, &out, 0.8, 0.2).unwrap();
        let a = crate::dataset_manager::detect_dataset_type(&daten);
        assert!(matches!(a.detected_type, crate::dataset_manager::DatasetType::FolderClass), "erkannt als {:?}", a.detected_type);
        let r = quality::baue_report(&p, &refs, &splits, &HashMap::new());
        assert!(r.hints.iter().any(|h| h.code == "split_empty"), "der leere Teil wird trotzdem gemeldet");
    }

    #[test]
    fn videoabschnitte_ohne_app_werden_nicht_still_verschluckt() {
        let dir = TempDir::new("videoohneapp");
        let media = dir.path().join("media");
        fs::create_dir_all(media.join("ab")).unwrap();
        fs::write(media.join("ab/v.mp4"), b"mp4").unwrap();
        let mut s = klassen_sample("s_v", "springt", "video:ab");
        s.media = "ab/v.mp4".into();
        s.mime = "video/mp4".into();
        s.meta.start = Some(1.0);
        s.meta.end = Some(3.0);
        let p = StudioProject { id: "p".into(), name: "V".into(), modality: "video".into(), task: "classify".into(),
            target_format: "folder_class".into(), classes: vec!["springt".into()],
            created_at: String::new(), updated_at: String::new() };
        assert!(write_class_export(None, &p, &[&s], &media, &dir.path().join("o"), 0.0, 0.0).is_err());
    }

    #[test]
    fn vorschlagsart_und_passendes_modell() {
        let p = |m: &str, t: &str| StudioProject { id: "p".into(), name: "P".into(), modality: m.into(), task: t.into(),
            target_format: String::new(), classes: vec![], created_at: String::new(), updated_at: String::new() };
        assert_eq!(vorschlagsart(&p("image", "bbox")), Vorschlagsart::Boxen);
        assert_eq!(vorschlagsart(&p("image", "classify")), Vorschlagsart::Klasse);
        assert_eq!(vorschlagsart(&p("video", "classify")), Vorschlagsart::Klasse);
        assert_eq!(vorschlagsart(&p("audio", "transcript")), Vorschlagsart::Ziel);
        assert_eq!(vorschlagsart(&p("text", "pairs")), Vorschlagsart::Ziel);
        assert!(modell_passt(Vorschlagsart::Boxen, &p("image", "bbox"), "detect").is_ok());
        let e = modell_passt(Vorschlagsart::Boxen, &p("image", "bbox"), "image").unwrap_err();
        assert!(e.contains("Bildklassifikator") && e.contains("YOLO"), "{}", e);
        assert!(modell_passt(Vorschlagsart::Ziel, &p("audio", "transcript"), "asr").is_ok());
        assert!(modell_passt(Vorschlagsart::Ziel, &p("text", "pairs"), "causal_lm").is_ok());
        assert!(modell_passt(Vorschlagsart::Klasse, &p("text", "classify"), "causal_lm").is_err());
        assert!(modell_passt(Vorschlagsart::Ziel, &p("audio", "transcript"), "audio").is_err());
        assert!(modell_passt(Vorschlagsart::Klasse, &p("video", "classify"), "video").is_ok());
        assert!(modell_passt(Vorschlagsart::Klasse, &p("image", "classify"), "detect").is_err());
    }

    #[test]
    fn unsicherste_vorschlaege_zuerst() {
        let mut a = sample("a", "suggested"); a.ann.confidence = Some(0.9);
        let mut b = sample("b", "suggested"); b.ann.confidence = Some(0.3);
        let c = sample("c", "suggested");
        let d = sample("d", "confirmed");
        let alle = vec![a, b, c, d];
        let ids: Vec<&str> = unsicherste_zuerst(&alle).iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, vec!["b", "a", "c"]);
    }

    #[test]
    fn ordnername_ist_klasse_aber_kein_split() {
        let w = Path::new("/daten");
        assert_eq!(klasse_aus_ordner(Path::new("/daten/katze/a.jpg"), w).as_deref(), Some("katze"));
        assert_eq!(klasse_aus_ordner(Path::new("/daten/train/katze/a.jpg"), w).as_deref(), Some("katze"));
        assert_eq!(klasse_aus_ordner(Path::new("/daten/train/a.jpg"), w), None);
        assert_eq!(klasse_aus_ordner(Path::new("/daten/a.jpg"), w), None);
    }
}
