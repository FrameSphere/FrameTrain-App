// augmentieren.rs – Ein fertiges Dataset augmentieren
//
// Das Original bleibt unberuehrt. Es entsteht ein neues Dataset, in dem jedes
// Bild aus train zusaetzlich N abgewandelte Kopien hat; val und test bleiben,
// wie sie sind — dort soll gemessen werden, wie das Modell echte Bilder sieht.
//
// Unterstuetzt: YOLO (Boxen und Segmentierungs-Polygone) und Klassenordner.
// Nicht unterstuetzt: Keypoints (die Punktreihenfolge links/rechts muesste
// beim Spiegeln getauscht werden), Masken, COCO-JSON, Pascal VOC.

use std::path::{Path, PathBuf};

use serde::Serialize;
use tauri::{Emitter, State};

use super::*;
use crate::augment::{self, AugmentProgress, PreviewBox, Recipe, Shape};

#[derive(Debug, Clone, Serialize)]
pub struct ProbeSample { pub image_path: String, pub boxes: Vec<PreviewBox> }

/// Was vor dem Augmentieren ueber ein Dataset bekannt sein muss.
#[derive(Debug, Clone, Serialize)]
pub struct DatasetAugmentProbe {
    /// "boxes" (YOLO) oder "classes" (Klassenordner).
    pub kind:         String,
    pub train_images: usize,
    pub total_images: usize,
    /// Einige Bilder aus train fuer die Vorschau.
    pub samples:      Vec<ProbeSample>,
    /// Warum es nicht geht — dann ist der Rest leer.
    pub problem:      Option<String>,
    /// Derselbe Grund als Code fuer die Uebersetzung (mask, coco_voc, not_image,
    /// keypoints, no_images, not_split).
    pub problem_code: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DatasetAugmentReport {
    pub dataset:       DatasetInfo,
    pub train_images:  usize,
    pub created:       usize,
    pub dropped_boxes: usize,
    pub unreadable:    usize,
    /// Kopien, die einer anderen Kopie desselben Bildes glichen und wegfielen.
    pub identical:     usize,
}

#[derive(Debug)]
struct Ziel { image: PathBuf, label: Option<PathBuf> }

#[derive(Debug)]
struct Ziele { kind: &'static str, train: Vec<Ziel>, total: usize }

fn liegt_in_train(path: &Path, base: &Path) -> bool {
    path.strip_prefix(base).ok()
        .map(|rel| rel.components().any(|c| canonical_split_name(&c.as_os_str().to_string_lossy()) == Some("train")))
        .unwrap_or(false)
}

/// Warum sich ein Dataset nicht augmentieren laesst. Der Code geht an die
/// Oberflaeche (die uebersetzt ihn), der Text an Fehlermeldungen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Problem { Mask, CocoVoc, NotImage, Keypoints, NoImages, NotSplit }

impl Problem {
    pub fn code(self) -> &'static str {
        match self {
            Problem::Mask => "mask", Problem::CocoVoc => "coco_voc", Problem::NotImage => "not_image",
            Problem::Keypoints => "keypoints", Problem::NoImages => "no_images", Problem::NotSplit => "not_split",
        }
    }
    pub fn text(self) -> &'static str {
        match self {
            Problem::Mask => "Masken-Datasets (Segmentierung mit PNG-Masken) lassen sich noch nicht augmentieren.",
            Problem::CocoVoc => "COCO- und Pascal-VOC-Datasets lassen sich nicht direkt augmentieren. Über den Dataset Builder importieren, dort augmentieren und exportieren.",
            Problem::NotImage => "Augmentieren gibt es für Bild-Datasets (YOLO oder Klassenordner).",
            Problem::Keypoints => "Keypoint-Datasets (Pose) lassen sich nicht augmentieren: beim Spiegeln müssten linke und rechte Punkte getauscht werden.",
            Problem::NoImages => "Im Dataset liegen keine Bilder (JPG, PNG, BMP, WebP).",
            Problem::NotSplit => "Das Dataset ist nicht in train/val/test aufgeteilt. Erst aufteilen – sonst landen Kopien auch in der Validierung, und sie misst nur noch Wiedererkennen.",
        }
    }
}

fn yaml_hat_keypoints(base: &Path) -> bool {
    collect_files_recursive(base).iter()
        .filter(|p| p.extension().and_then(|e| e.to_str()).map(|e| e == "yaml" || e == "yml").unwrap_or(false))
        .any(|p| fs::read_to_string(p).map(|t| t.contains("kpt_shape")).unwrap_or(false))
}

/// Findet die Bilder in train und ihre Labels — oder sagt, warum es nicht geht.
fn ziele(base: &Path, typ: &DatasetType) -> Result<Ziele, Problem> {
    match typ {
        DatasetType::YoloBbox | DatasetType::FolderClass | DatasetType::PreSplit | DatasetType::Unknown => {}
        DatasetType::ImageMask => return Err(Problem::Mask),
        DatasetType::CocoJson | DatasetType::PascalVoc =>
            return Err(Problem::CocoVoc),
        _ => return Err(Problem::NotImage),
    }
    if yaml_hat_keypoints(base) {
        return Err(Problem::Keypoints);
    }
    let mut train = Vec::new();
    let mut total = 0;
    let mut mit_label = 0;
    let mut bilder: Vec<PathBuf> = collect_files_recursive(base).into_iter()
        .filter(|p| augment::is_image_ext(p))
        .filter(|p| !p.file_name().map(|n| n.to_string_lossy().starts_with('.')).unwrap_or(true))
        .filter(|p| !p.components().any(|c| c.as_os_str().to_string_lossy().eq_ignore_ascii_case("__MACOSX")))
        .collect();
    bilder.sort();
    for img in bilder {
        total += 1;
        if !liegt_in_train(&img, base) { continue; }
        let label = crate::studio_manager::label_paths_for_image(&img).into_iter().find(|p| p.is_file());
        if label.is_some() { mit_label += 1; }
        train.push(Ziel { image: img, label });
    }
    if total == 0 { return Err(Problem::NoImages); }
    if train.is_empty() {
        return Err(Problem::NotSplit);
    }
    let kind = if matches!(typ, DatasetType::YoloBbox) || mit_label > 0 { "boxes" } else { "classes" };
    Ok(Ziele { kind, train, total })
}

fn shapes_aus(label: &Option<PathBuf>) -> Result<Vec<Shape>, String> {
    match label {
        None => Ok(vec![]),
        Some(p) => {
            let t = fs::read_to_string(p).map_err(|e| format!("{}: {}", p.display(), e))?;
            augment::parse_yolo(&t).map_err(|e| format!("{}: {}", p.file_name().unwrap_or_default().to_string_lossy(), e))
        }
    }
}

fn finde_dataset(datasets_dir: &Path, dataset_id: &str) -> Result<DatasetInfo, String> {
    if !is_safe_id(dataset_id) { return Err("Ungültige Dataset-ID".to_string()); }
    load_metadata(datasets_dir).into_iter().find(|d| d.id == dataset_id)
        .ok_or_else(|| format!("Dataset nicht gefunden: {}", dataset_id))
}

fn ordner(datasets_dir: &Path, ds: &DatasetInfo) -> PathBuf {
    let p = PathBuf::from(&ds.storage_path);
    if !ds.storage_path.is_empty() && p.is_dir() { p } else { datasets_dir.join(&ds.id) }
}

#[tauri::command]
pub async fn dataset_augment_probe(
    app_handle: tauri::AppHandle, state: State<'_, AppState>, dataset_id: String,
) -> Result<DatasetAugmentProbe, String> {
    let user_id = get_user_id(&state)?;
    let datasets_dir = get_datasets_dir(&app_handle, &user_id)?;
    let ds = finde_dataset(&datasets_dir, &dataset_id)?;
    let base = ordner(&datasets_dir, &ds);
    tauri::async_runtime::spawn_blocking(move || {
        Ok(match ziele(&base, &ds.dataset_type) {
            Err(p) => DatasetAugmentProbe { kind: String::new(), train_images: 0, total_images: 0, samples: vec![],
                problem: Some(p.text().to_string()), problem_code: Some(p.code().to_string()) },
            Ok(z) => {
                // Gleichmaessig verteilt, nicht die ersten acht — die liegen oft
                // alle in derselben Klasse.
                let schritt = (z.train.len() / 8).max(1);
                let samples = z.train.iter().step_by(schritt).take(8).map(|t| ProbeSample {
                    image_path: t.image.to_string_lossy().to_string(),
                    boxes: shapes_aus(&t.label).unwrap_or_default().iter().filter_map(|s| match s {
                        Shape::Box { cls, x, y, w, h } => Some(PreviewBox { cls: *cls, x: *x, y: *y, w: *w, h: *h }),
                        Shape::Poly { cls, pts } => {
                            let (x0, x1) = pts.iter().fold((1.0f64, 0.0f64), |(a, b), p| (a.min(p.0), b.max(p.0)));
                            let (y0, y1) = pts.iter().fold((1.0f64, 0.0f64), |(a, b), p| (a.min(p.1), b.max(p.1)));
                            Some(PreviewBox { cls: *cls, x: (x0 + x1) / 2.0, y: (y0 + y1) / 2.0, w: x1 - x0, h: y1 - y0 })
                        }
                    }).collect(),
                }).collect();
                DatasetAugmentProbe { kind: z.kind.to_string(), train_images: z.train.len(), total_images: z.total, samples, problem: None, problem_code: None }
            }
        })
    }).await.map_err(|e| e.to_string())?
}

/// Freier Dateiname neben dem Original: bild_aug1.jpg, bild_aug1_2.jpg, …
fn freier_name(dir: &Path, stem: &str, k: u32, ext: &str) -> PathBuf {
    let mut p = dir.join(format!("{}_aug{}.{}", stem, k, ext));
    let mut n = 2;
    while p.exists() { p = dir.join(format!("{}_aug{}_{}.{}", stem, k, n, ext)); n += 1; }
    p
}

/// Schreibt die Kopien in den (bereits kopierten) Ordner. Ohne Tauri, damit
/// es sich testen laesst. Rueckgabe: (Bilder in train, Kopien, weggefallene Boxen, unlesbar).
/// Ergebnis von kopien_schreiben.
#[derive(Debug, Default)]
pub struct Geschrieben { pub train: usize, pub erzeugt: usize, pub weg: usize, pub unlesbar: usize, pub gleich: usize }

pub fn kopien_schreiben(base: &Path, typ: &DatasetType, recipe: &Recipe, copies: u32, seed: u64,
    mut fortschritt: impl FnMut(usize, usize)) -> Result<Geschrieben, String>
{
    let z = ziele(base, typ).map_err(|p| p.text().to_string())?;
    let gesamt = z.train.len() * copies as usize;
    let mut g = Geschrieben { train: z.train.len(), ..Default::default() };
    let mut fertig = 0usize;
    fortschritt(0, gesamt);
    for t in &z.train {
        let shapes = shapes_aus(&t.label)?;
        let img = match augment::open_image(&t.image) {
            Ok(i) => i,
            Err(_) => { g.unlesbar += 1; fertig += copies as usize; fortschritt(fertig, gesamt); continue; }
        };
        let key = t.image.strip_prefix(base).unwrap_or(&t.image).to_string_lossy().to_string();
        let stem = t.image.file_stem().unwrap_or_default().to_string_lossy().to_string();
        let img_dir = t.image.parent().unwrap_or(base);
        // Schalter ohne Staerke (Spiegeln, Schwarz-weiss) ergeben bei wenigen
        // Abwandlungen oft dieselbe Kopie zweimal — die bringt nichts.
        let mut schon: Vec<Vec<u8>> = Vec::new();
        for k in 0..copies {
            let (bytes, neue, w, _, _) = augment::augment_one(&img, &shapes, recipe, &key, k, seed)?;
            fertig += 1;
            if schon.contains(&bytes) { g.gleich += 1; fortschritt(fertig, gesamt); continue; }
            let ziel = freier_name(img_dir, &stem, k + 1, "jpg");
            fs::write(&ziel, &bytes).map_err(|e| format!("{}: {}", ziel.display(), e))?;
            if let Some(lbl) = &t.label {
                let neuer_stem = ziel.file_stem().unwrap_or_default().to_string_lossy().to_string();
                let lbl_ziel = lbl.parent().unwrap_or(base).join(format!("{}.txt", neuer_stem));
                fs::write(&lbl_ziel, augment::format_yolo(&neue)).map_err(|e| format!("{}: {}", lbl_ziel.display(), e))?;
            }
            schon.push(bytes);
            g.weg += w;
            g.erzeugt += 1;
            fortschritt(fertig, gesamt);
        }
    }
    // Ultralytics merkt sich die Label-Liste in *.cache — eine alte Liste
    // passt nicht mehr zu den neuen Dateien.
    for p in collect_files_recursive(base) {
        if p.extension().and_then(|e| e.to_str()) == Some("cache") { let _ = fs::remove_file(p); }
    }
    Ok(g)
}

#[tauri::command]
pub async fn dataset_augment(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    dataset_id: String, recipe: Recipe, copies: u32, name: Option<String>, seed: Option<u64>,
) -> Result<DatasetAugmentReport, String> {
    let recipe = recipe.clamped();
    if recipe.is_empty() { return Err("Keine Abwandlung ausgewählt.".to_string()); }
    let copies = copies.clamp(1, 20);
    let user_id = get_user_id(&state)?;
    let datasets_dir = get_datasets_dir(&app_handle, &user_id)?;
    let ds = finde_dataset(&datasets_dir, &dataset_id)?;
    let base = ordner(&datasets_dir, &ds);
    // Erst pruefen, dann kopieren: ein ungeteiltes Dataset soll nicht erst
    // vollstaendig kopiert werden, um dann abzubrechen.
    { let b = base.clone(); let t = ds.dataset_type.clone();
      tauri::async_runtime::spawn_blocking(move || ziele(&b, &t).map(|_| ()).map_err(|p| p.text().to_string())).await.map_err(|e| e.to_string())??; }

    let name = name.map(|n| n.trim().to_string()).filter(|n| !n.is_empty())
        .unwrap_or_else(|| format!("{} (augmentiert)", ds.name));
    let neu = import_local_dataset(app_handle.clone(), state, base.to_string_lossy().to_string(), name, ds.model_id.clone()).await?;
    let neu_dir = ordner(&datasets_dir, &neu);
    let typ = if matches!(neu.dataset_type, DatasetType::Unknown) { ds.dataset_type.clone() } else { neu.dataset_type.clone() };

    let app = app_handle.clone();
    let neu_id = neu.id.clone();
    let dir = neu_dir.clone();
    let rezept = recipe.clone();
    let ergebnis = tauri::async_runtime::spawn_blocking(move || {
        let mut zuletzt = std::time::Instant::now() - std::time::Duration::from_secs(1);
        kopien_schreiben(&dir, &typ, &rezept, copies, seed.unwrap_or(0), |done, total| {
            if done == total || zuletzt.elapsed().as_millis() >= 100 {
                zuletzt = std::time::Instant::now();
                let _ = app.emit(augment::PROGRESS_EVENT, AugmentProgress {
                    scope: "dataset".to_string(), id: neu_id.clone(), done, total });
            }
        })
    }).await.map_err(|e| e.to_string())?;

    let Geschrieben { train: train_images, erzeugt: created, weg: dropped_boxes, unlesbar: unreadable, gleich: identical } = match ergebnis {
        Ok(r) => r,
        Err(e) => {
            // Ein halb augmentiertes Dataset ist schlimmer als keines.
            let _ = fs::remove_dir_all(&neu_dir);
            let _ = update_metadata(&datasets_dir, |all| all.retain(|d| d.id != neu.id));
            return Err(e);
        }
    };

    let (size, files) = dir_size(&neu_dir);
    let mut info = neu.clone();
    info.size_bytes = size;
    info.file_count = files;
    info.extensions = collect_extensions(&neu_dir);
    if let Some(si) = info.split_info.as_mut() {
        // Gezaehlt werden Bilder (bei YOLO) bzw. Dateien — die Kopien gehoeren zu train.
        si.train_count += created;
        let total = (si.train_count + si.val_count + si.test_count).max(1) as f64;
        si.train_ratio = si.train_count as f64 / total;
        si.val_ratio = si.val_count as f64 / total;
        si.test_ratio = si.test_count as f64 / total;
    }
    let gespeichert = info.clone();
    update_metadata(&datasets_dir, |all| {
        if let Some(d) = all.iter_mut().find(|d| d.id == gespeichert.id) { *d = gespeichert.clone(); }
    })?;
    Ok(DatasetAugmentReport { dataset: info, train_images, created, dropped_boxes, unreadable, identical })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    struct Tmp(PathBuf);
    impl Drop for Tmp { fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); } }

    fn png(p: &Path) {
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        RgbImage::from_pixel(40, 30, Rgb([200, 30, 30])).save(p).unwrap();
    }

    #[test]
    fn yolo_nur_train_bekommt_kopien_mit_labels() {
        let t = Tmp(std::env::temp_dir().join(format!("ft_dsaug_{}", uuid::Uuid::new_v4())));
        for (split, n) in [("train", 3), ("val", 2)] {
            for i in 0..n {
                png(&t.0.join(format!("images/{}/b{}.png", split, i)));
                fs::create_dir_all(t.0.join(format!("labels/{}", split))).unwrap();
                fs::write(t.0.join(format!("labels/{}/b{}.txt", split, i)), "0 0.5 0.5 0.4 0.4\n1 0.2 0.2 0.3 0.2 0.3 0.4 0.2 0.4\n").unwrap();
            }
        }
        fs::write(t.0.join("labels/train.cache"), "alt").unwrap();
        let r = Recipe { flip_h: true, rotate: 5.0, ..Default::default() };
        let Geschrieben { train, erzeugt, unlesbar, .. } = kopien_schreiben(&t.0, &DatasetType::YoloBbox, &r, 2, 1, |_, _| {}).unwrap();
        assert_eq!((train, erzeugt, unlesbar), (3, 6, 0));
        assert!(t.0.join("images/train/b0_aug1.jpg").is_file());
        assert!(t.0.join("images/train/b0_aug2.jpg").is_file());
        let lbl = fs::read_to_string(t.0.join("labels/train/b0_aug1.txt")).unwrap();
        let shapes = augment::parse_yolo(&lbl).unwrap();
        assert_eq!(shapes.len(), 2, "Box und Polygon bleiben: {}", lbl);
        assert!(matches!(shapes[1], Shape::Poly { .. }));
        assert!(!t.0.join("images/val/b0_aug1.jpg").exists(), "val bleibt unberuehrt");
        assert!(!t.0.join("labels/train.cache").exists());
    }

    #[test]
    fn gleiche_kopien_werden_nicht_geschrieben() {
        let t = Tmp(std::env::temp_dir().join(format!("ft_dsaug_{}", uuid::Uuid::new_v4())));
        png(&t.0.join("train/katze/a.png"));
        png(&t.0.join("test/katze/b.png"));
        // Nur Schwarz-weiss: jede Kopie ist dieselbe.
        let r = Recipe { grayscale: true, ..Default::default() };
        let g = kopien_schreiben(&t.0, &DatasetType::FolderClass, &r, 3, 0, |_, _| {}).unwrap();
        assert_eq!((g.erzeugt, g.gleich), (1, 2));
        assert!(!t.0.join("train/katze/a_aug2.jpg").exists());
    }

    #[test]
    fn klassenordner_ohne_labels() {
        let t = Tmp(std::env::temp_dir().join(format!("ft_dsaug_{}", uuid::Uuid::new_v4())));
        png(&t.0.join("train/katze/a.png"));
        png(&t.0.join("test/katze/b.png"));
        let r = Recipe { grayscale: true, ..Default::default() };
        let z = ziele(&t.0, &DatasetType::FolderClass).unwrap();
        assert_eq!((z.kind, z.train.len(), z.total), ("classes", 1, 2));
        let Geschrieben { erzeugt, .. } = kopien_schreiben(&t.0, &DatasetType::FolderClass, &r, 1, 0, |_, _| {}).unwrap();
        assert_eq!(erzeugt, 1);
        assert!(t.0.join("train/katze/a_aug1.jpg").is_file());
        assert!(!t.0.join("train/katze/a_aug1.txt").exists());
    }

    #[test]
    fn ungeteilt_und_keypoints_werden_abgelehnt() {
        let t = Tmp(std::env::temp_dir().join(format!("ft_dsaug_{}", uuid::Uuid::new_v4())));
        png(&t.0.join("images/a.png"));
        assert!(ziele(&t.0, &DatasetType::YoloBbox).unwrap_err() == Problem::NotSplit);
        png(&t.0.join("images/train/a.png"));
        fs::write(t.0.join("data.yaml"), "kpt_shape: [17, 3]\n").unwrap();
        assert!(ziele(&t.0, &DatasetType::YoloBbox).unwrap_err() == Problem::Keypoints);
        assert!(ziele(&t.0, &DatasetType::CocoJson).is_err());
    }
}
