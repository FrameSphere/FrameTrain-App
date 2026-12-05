// augmentieren.rs – Augmentierte Kopien im Dataset Builder
//
// Aus bestaetigten Bildern werden abgewandelte Kopien (siehe crate::augment).
// Eine Kopie ist ein eigenes Sample mit eigenem Bild, aber:
//   * sie traegt `meta.augmented_from` = Original und dessen Gruppe,
//   * sie steht nicht in der Warteschlange und nicht in den Zaehlern,
//   * der Export legt sie nur nach train (val/test messen echte Bilder),
//   * sie verschwindet mit ihrem Original.
// Erneutes Augmentieren ersetzt die alten Kopien der gewaehlten Originale —
// sonst stapeln sich nach drei Versuchen neun Kopien je Bild.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use chrono::Utc;
use serde::Serialize;
use tauri::{Emitter, State};

use super::*;
use crate::augment::{self, AugmentProgress, Recipe, Shape};

#[derive(Debug, Clone, Serialize, Default)]
pub struct StudioAugmentReport {
    /// Originale, von denen Kopien entstanden.
    pub originals:      usize,
    /// Mit Ausgleich: alle Klassen waren schon gleich gross, nichts erzeugt.
    pub nothing_to_balance: bool,
    /// Neu angelegte Kopien.
    pub created:        usize,
    /// Alte Kopien, die ersetzt wurden.
    pub removed:        usize,
    /// Boxen, die nach Drehen/Zoomen kaum noch im Bild lagen und wegfielen.
    pub dropped_boxes:  usize,
    /// Bilder, die sich nicht lesen liessen.
    pub unreadable:     usize,
    /// Kopien, die einer anderen aufs Pixel glichen und deshalb wegfielen
    /// (zu wenige Abwandlungen fuer so viele Kopien).
    pub identical:      usize,
    /// Bestaetigt, aber ohne Klasse (Klassifikation): nichts zu kopieren.
    pub skipped_unlabeled: usize,
    /// Zuwachs je Klasse (Klassifikation: neue Bilder, Boxen: neue Boxen).
    pub per_class:      Vec<(String, usize)>,
    /// Alle Kopien im Projekt nach dem Lauf.
    pub total_copies:   usize,
}

/// Wonach beim Ausgleichen gezaehlt wird: die Klasse, bei Boxen die seltenste
/// im Bild (eine haeufige kommt durch die anderen Bilder ohnehin mit).
fn ausgleichs_klasse(project: &StudioProject, s: &StudioSample, box_zahl: &HashMap<usize, usize>) -> Option<String> {
    if project.task == "classify" {
        return s.ann.label.as_deref().and_then(|l| class_index_for(l, &project.classes)).map(|i| project.classes[i].clone());
    }
    s.ann.boxes.iter().map(|b| b.cls)
        .filter(|c| *c < project.classes.len())
        .min_by_key(|c| (box_zahl.get(c).copied().unwrap_or(0), *c))
        .map(|c| project.classes[c].clone())
}

/// Ausgleich fuer Boxen-Projekte.
///
/// Jede Kopie vervielfacht alle Boxen eines Bildes, nicht nur die seltene
/// Klasse. Deshalb bekommen die Bilder Kopien, in denen der Anteil der
/// zurueckliegenden Klassen am groessten ist — Runde fuer Runde je eine, bis
/// jede Klasse die anfangs groesste erreicht oder `copies` ausgeschoepft ist.
pub fn kopien_fuer_boxen(je_bild: &[HashMap<usize, usize>], copies: u32) -> Vec<u32> {
    let mut zahl: HashMap<usize, usize> = HashMap::new();
    for m in je_bild { for (c, n) in m { *zahl.entry(*c).or_default() += n; } }
    let ziel = zahl.values().copied().max().unwrap_or(0);
    let mut plan = vec![0u32; je_bild.len()];
    for _ in 0..copies {
        let zurueck: HashSet<usize> = zahl.iter().filter(|(_, n)| **n < ziel).map(|(c, _)| *c).collect();
        if zurueck.is_empty() { break; }
        let mut reihe: Vec<(f64, usize)> = je_bild.iter().enumerate().filter_map(|(i, m)| {
            let alle: usize = m.values().sum();
            let selten: usize = m.iter().filter(|(c, _)| zurueck.contains(c)).map(|(_, n)| *n).sum();
            (selten > 0).then(|| (selten as f64 / alle as f64, i))
        }).collect();
        reihe.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
        let mut etwas = false;
        for (_, i) in reihe {
            // Nur solange das Bild noch einer zurueckliegenden Klasse hilft.
            if !je_bild[i].keys().any(|c| zahl[c] < ziel) { continue; }
            plan[i] += 1;
            etwas = true;
            for (c, n) in &je_bild[i] { *zahl.get_mut(c).unwrap() += n; }
        }
        if !etwas { break; }
    }
    plan
}

/// Wie viele Kopien jedes Original bekommt.
///
/// Ohne Ausgleich: `copies` fuer jedes. Mit Ausgleich: so viele, dass jede
/// Klasse an die groesste herankommt, hoechstens `copies` je Bild. Die
/// groesste Klasse selbst bekommt keine — sie ist schon gross genug.
pub fn kopien_je_original(klassen: &[Option<String>], copies: u32, ausgleich: bool) -> Vec<u32> {
    if !ausgleich { return vec![copies; klassen.len()]; }
    let mut zahl: HashMap<&str, usize> = HashMap::new();
    for k in klassen.iter().flatten() { *zahl.entry(k.as_str()).or_default() += 1; }
    let ziel = zahl.values().copied().max().unwrap_or(0);
    let mut schon: HashMap<&str, usize> = HashMap::new();
    klassen.iter().map(|k| {
        let Some(k) = k.as_deref() else { return 0 };
        let n = zahl[k];
        let fehlt = ziel - n;
        // Gleichmaessig verteilen: die ersten (fehlt % n) Bilder bekommen eine mehr.
        let i = { let e = schon.entry(k).or_default(); *e += 1; *e - 1 };
        let je = fehlt / n + usize::from(i < fehlt % n);
        je.min(copies as usize) as u32
    }).collect()
}

fn shapes_of(s: &StudioSample) -> Vec<Shape> {
    s.ann.boxes.iter().map(|b| Shape::Box { cls: b.cls, x: b.x, y: b.y, w: b.w, h: b.h }).collect()
}

fn boxes_of(shapes: &[Shape]) -> Vec<BoxAnn> {
    shapes.iter().filter_map(|s| match s {
        Shape::Box { cls, x, y, w, h } => Some(BoxAnn { cls: *cls, x: *x, y: *y, w: *w, h: *h }),
        Shape::Poly { .. } => None,
    }).collect()
}

/// Die eigentliche Arbeit, ohne Tauri — damit sie sich testen laesst.
#[allow(clippy::too_many_arguments)]
pub fn augmentieren(
    dir: &Path, recipe: &Recipe, copies: u32, balance: bool, sample_ids: Option<&[String]>,
    include_suggested: bool, replace: bool, seed: u64, mut fortschritt: impl FnMut(usize, usize),
) -> Result<StudioAugmentReport, String> {
    let project = load_project(dir)?;
    if project.modality != "image" || !(project.task == "bbox" || project.task == "classify") {
        return Err("Augmentieren gibt es für Bildprojekte (Boxen oder Klassifikation).".to_string());
    }
    let recipe = recipe.clamped();
    if recipe.is_empty() { return Err("Keine Abwandlung ausgewählt.".to_string()); }
    let copies = copies.clamp(1, 20);
    let boxen = project.task != "classify";
    if boxen && recipe.enabled().iter().any(|o| Recipe::is_geometric(o)) && project.classes.is_empty() {
        return Err("Das Projekt hat noch keine Klassen.".to_string());
    }

    let samples = load_samples(dir);
    let wahl: Option<HashSet<&str>> = sample_ids.map(|v| v.iter().map(String::as_str).collect());
    let mut report = StudioAugmentReport::default();
    let originale: Vec<&StudioSample> = samples.iter()
        .filter(|s| s.meta.augmented_from.is_none() && s.mime.starts_with("image/") && !s.media.is_empty())
        .filter(|s| s.status == "confirmed" || (include_suggested && s.status == "suggested"))
        .filter(|s| wahl.as_ref().map(|w| w.contains(s.id.as_str())).unwrap_or(true))
        .filter(|s| {
            if boxen || regeln::exportierbar(&project, s) { return true; }
            report.skipped_unlabeled += 1;
            false
        })
        .collect();
    if originale.is_empty() {
        return Err(if report.skipped_unlabeled > 0 {
            "Die gewählten Bilder haben noch keine Klasse – erst labeln, dann augmentieren.".to_string()
        } else {
            "Keine bestätigten Bilder zum Augmentieren.".to_string()
        });
    }

    // Erst planen, dann alte Kopien anfassen: ein Lauf, der nichts erzeugt,
    // soll auch nichts entfernen.
    let mut box_zahl: HashMap<usize, usize> = HashMap::new();
    for s in &originale { for b in &s.ann.boxes { *box_zahl.entry(b.cls).or_default() += 1; } }
    let klassen: Vec<Option<String>> = originale.iter().map(|s| ausgleichs_klasse(&project, s, &box_zahl)).collect();
    let plan = if boxen && balance {
        let je_bild: Vec<HashMap<usize, usize>> = originale.iter().map(|s| {
            let mut m = HashMap::new();
            for b in &s.ann.boxes { *m.entry(b.cls).or_default() += 1; }
            m
        }).collect();
        kopien_fuer_boxen(&je_bild, copies)
    } else {
        kopien_je_original(&klassen, copies, balance)
    };
    let gesamt: usize = plan.iter().map(|n| *n as usize).sum();
    if gesamt == 0 {
        // Kein Fehler: die Oberflaeche sagt es in ihrer Sprache.
        report.nothing_to_balance = true;
        return Ok(report);
    }

    // Alte Kopien der gewaehlten Originale: ersetzen oder dazuzaehlen.
    let ids: HashSet<&str> = originale.iter().map(|s| s.id.as_str()).collect();
    let alte: Vec<&StudioSample> = samples.iter()
        .filter(|s| s.meta.augmented_from.as_deref().map(|o| ids.contains(o)).unwrap_or(false)).collect();
    let mut vorhanden: HashMap<&str, u32> = HashMap::new();
    if replace {
        let weg: Vec<String> = alte.iter().map(|s| s.id.clone()).collect();
        report.removed = remove_samples(dir, &weg)?;
    } else {
        for s in &alte { *vorhanden.entry(s.meta.augmented_from.as_deref().unwrap_or("")).or_default() += 1; }
    }

    let media_dir = dir.join("media");
    let mut bekannt: HashSet<String> = load_samples(dir).into_iter().map(|s| s.media).collect();
    let mut je_klasse: HashMap<String, usize> = HashMap::new();
    let mut fertig = 0usize;
    let jetzt = Utc::now().to_rfc3339();
    fortschritt(0, gesamt);
    for ((orig, n), klasse) in originale.iter().zip(&plan).zip(&klassen) {
        if *n == 0 { continue; }
        let img = match augment::open_image(&media_dir.join(&orig.media)) {
            Ok(i) => i,
            Err(_) => { report.unreadable += 1; fertig += *n as usize; fortschritt(fertig, gesamt); continue; }
        };
        let shapes = shapes_of(orig);
        let start = vorhanden.get(orig.id.as_str()).copied().unwrap_or(0);
        let mut neu_hier = 0;
        for k in 0..*n {
            let (bytes, neue, weg, p, (w, h)) =
                augment::augment_one(&img, &shapes, &recipe, &orig.id, start + k, seed)?;
            fertig += 1;
            fortschritt(fertig, gesamt);
            let hash = sha256_hex(&bytes);
            let rel = format!("{}/{}.jpg", &hash[..2], &hash);
            if !bekannt.insert(rel.clone()) { report.identical += 1; continue; }
            let ziel = media_dir.join(&rel);
            if let Some(parent) = ziel.parent() { std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {}", e))?; }
            std::fs::write(&ziel, &bytes).map_err(|e| format!("Speichern: {}", e))?;
            report.dropped_boxes += weg;
            append_jsonl(&samples_path(dir), &StudioSample {
                id: format!("s_{}", &uuid::Uuid::new_v4().to_string().replace('-', "")[..10]),
                media: rel,
                mime: "image/jpeg".to_string(),
                content: None,
                status: orig.status.clone(),
                ann: Annotation { boxes: boxes_of(&neue), label: orig.ann.label.clone(), target: None, confidence: None },
                src: SampleSource {
                    kind: "augment".to_string(),
                    // Die Herkunft bleibt die des Originals — PROVENANCE.csv
                    // soll sagen, woher die Daten wirklich kommen.
                    origin: orig.src.origin.clone().or_else(|| Some(orig.id.clone())),
                    license: orig.src.license.clone(),
                    page: orig.src.page.clone(),
                    at: jetzt.clone(),
                },
                meta: SampleMeta {
                    w, h,
                    group: Some(orig.meta.group.clone().unwrap_or_else(|| orig.id.clone())),
                    augmented_from: Some(orig.id.clone()),
                    aug_ops: p.ops,
                    ..Default::default()
                },
                abs_path: String::new(),
                doubt: None,
            })?;
            report.created += 1;
            neu_hier += 1;
            if boxen {
                // Neue Boxen je Klasse: eine Kopie vervielfacht alle Klassen im Bild.
                for sh in &neue {
                    if let Some(k) = project.classes.get(sh.cls()) { *je_klasse.entry(k.clone()).or_default() += 1; }
                }
            } else if let Some(k) = klasse { *je_klasse.entry(k.clone()).or_default() += 1; }
        }
        if neu_hier > 0 { report.originals += 1; }
    }

    let mut project = project;
    project.updated_at = Utc::now().to_rfc3339();
    save_project(dir, &project)?;
    report.per_class = project.classes.iter()
        .filter_map(|c| je_klasse.get(c).map(|n| (c.clone(), *n))).collect();
    report.total_copies = load_samples(dir).iter().filter(|s| s.meta.augmented_from.is_some()).count();
    Ok(report)
}

fn emit(app: &tauri::AppHandle, project_id: &str, done: usize, total: usize) {
    let _ = app.emit(augment::PROGRESS_EVENT, AugmentProgress {
        scope: "studio".to_string(), id: project_id.to_string(), done, total,
    });
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn studio_augment(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    project_id: String, recipe: Recipe, copies: u32, balance: Option<bool>,
    sample_ids: Option<Vec<String>>, include_suggested: Option<bool>, replace: Option<bool>, seed: Option<u64>,
) -> Result<StudioAugmentReport, String> {
    let user_id = get_user_id(&state)?;
    let dir: PathBuf = project_dir(&app_handle, &user_id, &project_id)?;
    let app = app_handle.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let mut zuletzt = std::time::Instant::now() - std::time::Duration::from_secs(1);
        augmentieren(&dir, &recipe, copies, balance.unwrap_or(false), sample_ids.as_deref(),
            include_suggested.unwrap_or(false), replace.unwrap_or(true), seed.unwrap_or(0),
            |done, total| {
                // Hoechstens zehnmal je Sekunde melden, den Schluss immer.
                if done == total || zuletzt.elapsed().as_millis() >= 100 {
                    zuletzt = std::time::Instant::now();
                    emit(&app, &project_id, done, total);
                }
            })
    }).await.map_err(|e| e.to_string())?
}

/// Entfernt augmentierte Kopien: alle, oder nur die der genannten Originale.
#[tauri::command]
pub async fn studio_augment_clear(
    app_handle: tauri::AppHandle, state: State<'_, AppState>,
    project_id: String, sample_ids: Option<Vec<String>>,
) -> Result<usize, String> {
    let user_id = get_user_id(&state)?;
    let dir = project_dir(&app_handle, &user_id, &project_id)?;
    let wahl: Option<HashSet<String>> = sample_ids.map(|v| v.into_iter().collect());
    let weg: Vec<String> = load_samples(&dir).into_iter()
        .filter(|s| match (&s.meta.augmented_from, &wahl) {
            (Some(o), Some(w)) => w.contains(o) || w.contains(&s.id),
            (Some(_), None) => true,
            _ => false,
        })
        .map(|s| s.id).collect();
    let n = remove_samples(&dir, &weg)?;
    if n > 0 {
        let mut project = load_project(&dir)?;
        project.updated_at = Utc::now().to_rfc3339();
        save_project(&dir, &project)?;
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    struct Tmp(PathBuf);
    impl Drop for Tmp { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }

    fn projekt(task: &str, classes: &[&str]) -> Tmp {
        let dir = std::env::temp_dir().join(format!("ft_aug_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(dir.join("media/ab")).unwrap();
        let p = StudioProject {
            id: "p1".into(), name: "Test".into(), modality: "image".into(), task: task.into(),
            target_format: if task == "classify" { "folder_class".into() } else { "yolo_bbox".into() },
            classes: classes.iter().map(|s| s.to_string()).collect(),
            created_at: "x".into(), updated_at: "x".into(),
        };
        save_project(&dir, &p).unwrap();
        Tmp(dir)
    }

    fn bild(dir: &Path, id: &str, status: &str, label: Option<&str>, boxes: Vec<BoxAnn>) {
        let img = RgbImage::from_fn(64, 48, |x, y| Rgb([(x * 4) as u8, (y * 5) as u8, id.len() as u8 * 20]));
        let mut buf = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img).write_to(&mut buf, image::ImageFormat::Png).unwrap();
        let rel = format!("ab/{}.png", id);
        std::fs::write(dir.join("media").join(&rel), buf.into_inner()).unwrap();
        append_jsonl(&samples_path(dir), &StudioSample {
            id: id.into(), media: rel, mime: "image/png".into(), content: None, status: status.into(),
            ann: Annotation { boxes, label: label.map(str::to_string), target: None, confidence: None },
            src: SampleSource { kind: "import".into(), origin: Some(format!("/q/{}.png", id)), license: None, at: "x".into(), page: None },
            meta: SampleMeta { w: 64, h: 48, ..Default::default() },
            abs_path: String::new(), doubt: None,
        }).unwrap();
    }

    fn rezept() -> Recipe { Recipe { flip_h: true, rotate: 10.0, grayscale: true, noise: 0.05, ..Default::default() } }

    #[test]
    fn gleiche_kopien_fallen_weg() {
        let t = projekt("classify", &["a"]);
        bild(&t.0, "s_a", "confirmed", Some("a"), vec![]);
        let r = augmentieren(&t.0, &Recipe { grayscale: true, ..Default::default() }, 3, false, None, false, true, 1, |_, _| {}).unwrap();
        assert_eq!((r.created, r.identical), (1, 2));
    }

    #[test]
    fn kopien_bekommen_gruppe_und_boxen() {
        let t = projekt("bbox", &["Poller"]);
        bild(&t.0, "s_a", "confirmed", None, vec![BoxAnn { cls: 0, x: 0.5, y: 0.5, w: 0.3, h: 0.4 }]);
        bild(&t.0, "s_b", "new", None, vec![]);
        let r = augmentieren(&t.0, &rezept(), 3, false, None, false, true, 1, |_, _| {}).unwrap();
        assert_eq!(r.created, 3);
        assert_eq!(r.originals, 1);
        // Zuwachs in Boxen: eine Box je Kopie (mittig, faellt nie weg).
        assert_eq!(r.per_class, vec![("Poller".to_string(), 3)]);
        let alle = load_samples(&t.0);
        let kopien: Vec<&StudioSample> = alle.iter().filter(|s| s.meta.augmented_from.is_some()).collect();
        assert_eq!(kopien.len(), 3);
        for k in &kopien {
            assert_eq!(k.meta.augmented_from.as_deref(), Some("s_a"));
            assert_eq!(k.meta.group.as_deref(), Some("s_a"));
            assert_eq!(k.status, "confirmed");
            assert_eq!(k.src.kind, "augment");
            assert_eq!(k.ann.boxes.len(), 1, "Box muss mitwandern: {:?}", k.meta.aug_ops);
            assert!(!k.meta.aug_ops.is_empty());
            assert!(t.0.join("media").join(&k.media).exists());
        }
        // Zaehler und Warteschlange sehen nur das Original.
        let stats = compute_stats(&load_project(&t.0).unwrap(), &alle, 0);
        assert_eq!(stats.total, 2);
        assert_eq!(stats.confirmed, 1);
        assert_eq!(stats.augmented, 3);
    }

    #[test]
    fn erneut_augmentieren_ersetzt() {
        let t = projekt("classify", &["a", "b"]);
        bild(&t.0, "s_a", "confirmed", Some("a"), vec![]);
        augmentieren(&t.0, &rezept(), 2, false, None, false, true, 1, |_, _| {}).unwrap();
        let r = augmentieren(&t.0, &rezept(), 4, false, None, false, true, 2, |_, _| {}).unwrap();
        assert_eq!(r.removed, 2);
        assert_eq!(r.total_copies, 4);
        // Ohne Ersetzen kommen sie dazu, mit neuen Abwandlungen.
        let r = augmentieren(&t.0, &rezept(), 1, false, None, false, false, 2, |_, _| {}).unwrap();
        assert_eq!(r.total_copies, 5);
    }

    #[test]
    fn ausgleich_ohne_bedarf_laesst_kopien_stehen() {
        let t = projekt("classify", &["a", "b"]);
        bild(&t.0, "s_a", "confirmed", Some("a"), vec![]);
        bild(&t.0, "s_b", "confirmed", Some("b"), vec![]);
        augmentieren(&t.0, &rezept(), 2, false, None, false, true, 1, |_, _| {}).unwrap();
        let r = augmentieren(&t.0, &rezept(), 2, true, None, false, true, 2, |_, _| {}).unwrap();
        assert!(r.nothing_to_balance);
        assert_eq!((r.created, r.removed), (0, 0));
        let kopien = load_samples(&t.0).into_iter().filter(|s| s.meta.augmented_from.is_some()).count();
        assert_eq!(kopien, 4);
    }

    #[test]
    fn ausgleich_boxen_alle_klassen_in_jedem_bild() {
        // Wie das Obst-Projekt: jedes Bild hat alle Klassen, Zitrone ist am seltensten.
        let bild = |a: usize, o: usize, l: usize| HashMap::from([(0, a), (1, o), (2, l)]);
        let je_bild = vec![bild(3, 2, 2), bild(2, 2, 1), bild(2, 2, 2), bild(1, 1, 1), bild(2, 1, 1), bild(2, 2, 2)];
        let plan = kopien_fuer_boxen(&je_bild, 3);
        assert!(plan.iter().sum::<u32>() > 0, "es muss etwas entstehen: {:?}", plan);
        // Bilder mit hohem Zitronen-Anteil zuerst, nicht das mit drei Aepfeln.
        assert!(plan[3] >= plan[0]);
        let mut zahl = [12usize, 10, 9];
        for (m, k) in je_bild.iter().zip(&plan) { for (c, n) in m { zahl[*c] += n * *k as usize; } }
        assert!(zahl[1] >= 12 && zahl[2] >= 12, "{:?}", zahl);
        assert!(plan.iter().all(|k| *k <= 3));
    }

    #[test]
    fn ausgleich_boxen_gleich_gross_nichts() {
        let je_bild = vec![HashMap::from([(0, 2), (1, 2)]), HashMap::from([(0, 1), (1, 1)])];
        assert_eq!(kopien_fuer_boxen(&je_bild, 5), vec![0, 0]);
    }

    #[test]
    fn ausgleich_fuellt_kleine_klassen() {
        assert_eq!(kopien_je_original(&[Some("a".into()), Some("a".into()), Some("a".into()), Some("b".into())], 5, true),
            vec![0, 0, 0, 2]);
        // Gedeckelt durch copies, gleichmaessig verteilt.
        assert_eq!(kopien_je_original(&[Some("b".into()), Some("b".into()), Some("a".into()), Some("a".into()),
            Some("a".into()), Some("a".into()), Some("a".into())], 1, true), vec![1, 1, 0, 0, 0, 0, 0]);
        assert_eq!(kopien_je_original(&[Some("b".into()), Some("b".into()), Some("a".into()), Some("a".into()),
            Some("a".into()), Some("a".into()), Some("a".into())], 5, true), vec![2, 1, 0, 0, 0, 0, 0]);
        assert_eq!(kopien_je_original(&[None, Some("a".into())], 3, false), vec![3, 3]);
    }

    #[test]
    fn ohne_klasse_nichts_zu_tun() {
        let t = projekt("classify", &["a"]);
        bild(&t.0, "s_a", "confirmed", None, vec![]);
        let e = augmentieren(&t.0, &rezept(), 2, false, None, false, true, 1, |_, _| {}).unwrap_err();
        assert!(e.contains("Klasse"), "{}", e);
    }

    #[test]
    fn original_loeschen_nimmt_kopien_mit() {
        let t = projekt("classify", &["a"]);
        bild(&t.0, "s_a", "confirmed", Some("a"), vec![]);
        bild(&t.0, "s_bb", "confirmed", Some("a"), vec![]);
        augmentieren(&t.0, &rezept(), 2, false, None, false, true, 1, |_, _| {}).unwrap();
        assert_eq!(load_samples(&t.0).len(), 6);
        remove_samples(&t.0, &["s_a".to_string()]).unwrap();
        let rest = load_samples(&t.0);
        assert_eq!(rest.len(), 3);
        assert!(rest.iter().all(|s| s.id == "s_bb" || s.meta.augmented_from.as_deref() == Some("s_bb")));
    }

    #[test]
    fn export_legt_kopien_nur_nach_train() {
        let t = projekt("classify", &["a", "b"]);
        for i in 0..12 {
            bild(&t.0, &format!("s_{:02}", i), "confirmed", Some(if i % 2 == 0 { "a" } else { "b" }), vec![]);
        }
        let ohne: Vec<String> = {
            let s = load_samples(&t.0);
            let r: Vec<&StudioSample> = s.iter().collect();
            gruppen_splits(&r, 0.7, 0.15).into_iter().map(|x| x.unwrap()).collect()
        };
        augmentieren(&t.0, &rezept(), 2, false, None, false, true, 1, |_, _| {}).unwrap();
        let alle = load_samples(&t.0);
        let refs: Vec<&StudioSample> = alle.iter().collect();
        let teile = gruppen_splits(&refs, 0.7, 0.15);
        // Die Originale werden genau so aufgeteilt wie ohne Kopien.
        let originale: Vec<String> = alle.iter().zip(&teile)
            .filter(|(s, _)| s.meta.augmented_from.is_none()).map(|(_, t)| t.clone().unwrap()).collect();
        assert_eq!(originale, ohne);
        let (bleiben, weg) = kopien_nur_in_train(refs, 0.7, 0.15);
        assert!(weg > 0, "es sollten Kopien aus val/test fallen");
        let teile = gruppen_splits(&bleiben, 0.7, 0.15);
        for (s, t) in bleiben.iter().zip(&teile) {
            if s.meta.augmented_from.is_some() { assert_eq!(t.as_deref(), Some("train")); }
        }
    }
}
