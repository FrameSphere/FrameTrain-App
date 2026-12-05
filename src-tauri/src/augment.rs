// augment.rs – Daten-Augmentation fuer Bilder (Dataset Builder, Datasets, MCP)
//
// Aus einem Bild werden abgewandelte Kopien: gespiegelt, gedreht, verzerrt,
// gezoomt, heller/dunkler, schwarz-weiss, unscharf, verrauscht. Boxen und
// Polygone (YOLO, normalisiert 0..1) laufen durch dieselbe Geometrie wie die
// Pixel, damit sie nach dem Drehen noch auf dem Gegenstand liegen.
//
// Warum in Rust und nicht in Python: die `image`-Bibliothek ist ohnehin da, es
// braucht keine Python-Umgebung, und das Ergebnis ist ueber Laeufe gleich
// (fester Zufalls-Startwert je Sample und Kopie).
//
// Alle geometrischen Schritte ausser den exakten (Spiegeln, Vierteldrehung)
// werden zu einer einzigen affinen Abbildung zusammengefasst und mit einer
// einzigen Interpolation gerechnet — jede weitere Interpolation machte das Bild
// unschaerfer.

use std::io::Cursor;
use std::path::Path;

use base64::Engine as _;
use image::{DynamicImage, Rgb, RgbImage};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

// ══════════════════════════════════════════════════════════════════
// REZEPT
// ══════════════════════════════════════════════════════════════════

/// Welche Abwandlungen erlaubt sind und wie stark sie hoechstens ausfallen.
/// Fehlt ein Feld, ist die Abwandlung aus.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Recipe {
    /// Links/rechts spiegeln.
    #[serde(default)] pub flip_h: bool,
    /// Oben/unten spiegeln.
    #[serde(default)] pub flip_v: bool,
    /// Um 90, 180 oder 270 Grad drehen.
    #[serde(default)] pub rotate90: bool,
    /// Freie Drehung, hoechstens so viele Grad in jede Richtung (0..45).
    #[serde(default)] pub rotate: f64,
    /// Scherung ("verzerren"), hoechstens so viele Grad (0..30).
    #[serde(default)] pub shear: f64,
    /// Hineinzoomen bis 1 + zoom, mit zufaelligem Ausschnitt (0..0.5).
    #[serde(default)] pub zoom: f64,
    /// Helligkeit um bis zu ±brightness (0..0.8).
    #[serde(default)] pub brightness: f64,
    /// Kontrast um bis zu ±contrast (0..0.8).
    #[serde(default)] pub contrast: f64,
    /// Saettigung um bis zu ±saturation (0..1).
    #[serde(default)] pub saturation: f64,
    /// Schwarz-weiss (bleibt dreikanalig, damit RGB-Modelle es lesen).
    #[serde(default)] pub grayscale: bool,
    /// Unschaerfe: hoechste Staerke in Pixeln, bezogen auf ein 640er Bild (0..5).
    #[serde(default)] pub blur: f64,
    /// Rauschen: hoechste Standardabweichung als Anteil von 255 (0..0.25).
    #[serde(default)] pub noise: f64,
    /// JPEG-Kompressionsartefakte (Qualitaet 25..60).
    #[serde(default)] pub jpeg: bool,
}

impl Recipe {
    /// Werte in sinnvolle Grenzen holen: ein Aufruf mit rotate = 400 soll kein
    /// Bild auf den Kopf stellen, das als "leicht gedreht" gemeint war.
    pub fn clamped(&self) -> Recipe {
        let c = |v: f64, max: f64| if v.is_finite() { v.clamp(0.0, max) } else { 0.0 };
        Recipe {
            flip_h: self.flip_h, flip_v: self.flip_v, rotate90: self.rotate90,
            rotate: c(self.rotate, 45.0), shear: c(self.shear, 30.0), zoom: c(self.zoom, 0.5),
            brightness: c(self.brightness, 0.8), contrast: c(self.contrast, 0.8),
            saturation: c(self.saturation, 1.0), grayscale: self.grayscale,
            blur: c(self.blur, 5.0), noise: c(self.noise, 0.25), jpeg: self.jpeg,
        }
    }

    /// Namen der eingeschalteten Abwandlungen, in fester Reihenfolge.
    pub fn enabled(&self) -> Vec<&'static str> {
        let r = self;
        let mut v = Vec::new();
        if r.flip_h { v.push("flip_h"); }
        if r.flip_v { v.push("flip_v"); }
        if r.rotate90 { v.push("rotate90"); }
        if r.rotate > 0.0 { v.push("rotate"); }
        if r.shear > 0.0 { v.push("shear"); }
        if r.zoom > 0.0 { v.push("zoom"); }
        if r.brightness > 0.0 { v.push("brightness"); }
        if r.contrast > 0.0 { v.push("contrast"); }
        if r.saturation > 0.0 { v.push("saturation"); }
        if r.grayscale { v.push("grayscale"); }
        if r.blur > 0.0 { v.push("blur"); }
        if r.noise > 0.0 { v.push("noise"); }
        if r.jpeg { v.push("jpeg"); }
        v
    }

    pub fn is_empty(&self) -> bool { self.enabled().is_empty() }

    /// Aendert die Abwandlung die Lage von Dingen im Bild?
    pub fn is_geometric(op: &str) -> bool {
        matches!(op, "flip_h" | "flip_v" | "rotate90" | "rotate" | "shear" | "zoom")
    }
}

// ══════════════════════════════════════════════════════════════════
// PLAN: was mit einer Kopie konkret passiert
// ══════════════════════════════════════════════════════════════════

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Plan {
    pub flip_h: bool,
    pub flip_v: bool,
    /// Viertel im Uhrzeigersinn (0..3).
    pub rot90: u8,
    /// Grad, positiv = gegen den Uhrzeigersinn.
    pub angle: f64,
    /// Grad.
    pub shear: f64,
    /// >= 1.
    pub zoom: f64,
    /// Verschiebung des Ausschnitts in Bildbreiten/-hoehen.
    pub tx: f64,
    pub ty: f64,
    pub brightness: f64,
    pub contrast: f64,
    pub saturation: f64,
    pub grayscale: bool,
    /// Sigma bezogen auf 640 Pixel.
    pub blur: f64,
    pub noise: f64,
    pub jpeg_quality: Option<u8>,
    /// Kurzbeschreibung fuer Herkunft und Anzeige, z. B. "flip_h, rotate -8°".
    pub ops: Vec<String>,
}

/// Fester Startwert aus Sample-Kennung, Kopie und Lauf-Seed (FNV-1a, ueber
/// Plattformen gleich).
pub fn seed_for(key: &str, copy: u32, seed: u64) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in key.bytes().chain(copy.to_le_bytes()).chain(seed.to_le_bytes()) {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Wuerfelt aus, welche der erlaubten Abwandlungen diese Kopie bekommt.
/// Jede eingeschaltete kommt mit halber Wahrscheinlichkeit dran; mindestens
/// eine immer, sonst waere die Kopie ein Duplikat.
pub fn plan(recipe: &Recipe, rng: &mut StdRng) -> Plan {
    let r = recipe.clamped();
    let enabled = r.enabled();
    let mut chosen: Vec<&str> = enabled.iter().copied().filter(|_| rng.gen_bool(0.5)).collect();
    if chosen.is_empty() && !enabled.is_empty() {
        chosen.push(enabled[rng.gen_range(0..enabled.len())]);
    }
    let mut p = Plan { zoom: 1.0, brightness: 1.0, contrast: 1.0, saturation: 1.0, ..Default::default() };
    let sym = |rng: &mut StdRng, max: f64| -> f64 {
        // Nicht zu nah an 0: eine Drehung um 0,3 Grad ist keine Abwandlung.
        let v = rng.gen_range(0.25 * max..=max);
        if rng.gen_bool(0.5) { v } else { -v }
    };
    for op in chosen {
        match op {
            "flip_h" => { p.flip_h = true; p.ops.push("flip_h".into()); }
            "flip_v" => { p.flip_v = true; p.ops.push("flip_v".into()); }
            "rotate90" => {
                p.rot90 = rng.gen_range(1..=3);
                p.ops.push(format!("rotate90 {}°", p.rot90 as u32 * 90));
            }
            "rotate" => { p.angle = sym(rng, r.rotate); p.ops.push(format!("rotate {:.0}°", p.angle)); }
            "shear" => { p.shear = sym(rng, r.shear); p.ops.push(format!("shear {:.0}°", p.shear)); }
            "zoom" => {
                p.zoom = 1.0 + rng.gen_range(0.25 * r.zoom..=r.zoom);
                // Der Ausschnitt darf ueberall im vergroesserten Bild liegen,
                // aber nicht ueber den Rand hinaus.
                let spiel = (p.zoom - 1.0) / 2.0;
                p.tx = rng.gen_range(-spiel..=spiel);
                p.ty = rng.gen_range(-spiel..=spiel);
                p.ops.push(format!("zoom {:.2}x", p.zoom));
            }
            "brightness" => { p.brightness = 1.0 + sym(rng, r.brightness); p.ops.push(format!("brightness {:.2}", p.brightness)); }
            "contrast" => { p.contrast = 1.0 + sym(rng, r.contrast); p.ops.push(format!("contrast {:.2}", p.contrast)); }
            "saturation" => { p.saturation = (1.0 + sym(rng, r.saturation)).max(0.0); p.ops.push(format!("saturation {:.2}", p.saturation)); }
            "grayscale" => { p.grayscale = true; p.ops.push("grayscale".into()); }
            "blur" => { p.blur = rng.gen_range(0.3 * r.blur..=r.blur); p.ops.push(format!("blur {:.1}", p.blur)); }
            "noise" => { p.noise = rng.gen_range(0.3 * r.noise..=r.noise); p.ops.push(format!("noise {:.2}", p.noise)); }
            "jpeg" => { let q = rng.gen_range(25..=60); p.jpeg_quality = Some(q); p.ops.push(format!("jpeg q{}", q)); }
            _ => {}
        }
    }
    p
}

// ══════════════════════════════════════════════════════════════════
// LABELS: Boxen und Polygone, normalisiert
// ══════════════════════════════════════════════════════════════════

/// Eine Box (Mittelpunkt, Groesse) oder ein Polygon, beides normalisiert.
#[derive(Debug, Clone, PartialEq)]
pub enum Shape {
    Box { cls: usize, x: f64, y: f64, w: f64, h: f64 },
    Poly { cls: usize, pts: Vec<(f64, f64)> },
}

impl Shape {
    pub fn cls(&self) -> usize { match self { Shape::Box { cls, .. } | Shape::Poly { cls, .. } => *cls } }
}

/// Liest eine YOLO-Labeldatei. Zeilen mit 5 Zahlen sind Boxen, Zeilen mit
/// 1 + 2k Zahlen (k >= 3) Polygone (Segmentierung). Alles andere bleibt unverstanden.
pub fn parse_yolo(text: &str) -> Result<Vec<Shape>, String> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') { continue; }
        let nums: Vec<f64> = t.split_whitespace().map(|v| v.parse::<f64>()).collect::<Result<_, _>>()
            .map_err(|_| format!("Zeile {}: keine Zahlen", n + 1))?;
        if nums.is_empty() || nums[0] < 0.0 || nums[0].fract() != 0.0 {
            return Err(format!("Zeile {}: Klassen-ID fehlt", n + 1));
        }
        let cls = nums[0] as usize;
        if nums.len() == 5 {
            out.push(Shape::Box { cls, x: nums[1], y: nums[2], w: nums[3], h: nums[4] });
        } else if nums.len() >= 7 && (nums.len() - 1) % 2 == 0 {
            out.push(Shape::Poly { cls, pts: nums[1..].chunks(2).map(|c| (c[0], c[1])).collect() });
        } else {
            return Err(format!("Zeile {}: {} Werte — weder Box noch Polygon", n + 1, nums.len()));
        }
    }
    Ok(out)
}

pub fn format_yolo(shapes: &[Shape]) -> String {
    let mut s = String::new();
    for sh in shapes {
        match sh {
            Shape::Box { cls, x, y, w, h } => s.push_str(&format!("{} {:.6} {:.6} {:.6} {:.6}\n", cls, x, y, w, h)),
            Shape::Poly { cls, pts } => {
                s.push_str(&cls.to_string());
                for (x, y) in pts { s.push_str(&format!(" {:.6} {:.6}", x, y)); }
                s.push('\n');
            }
        }
    }
    s
}

/// 2x3-Matrix fuer normalisierte Punkte nach der exakten Vorstufe.
fn exact_point(p: (f64, f64), plan: &Plan) -> (f64, f64) {
    let (mut x, mut y) = p;
    // Reihenfolge wie bei den Pixeln: erst Vierteldrehung, dann spiegeln.
    for _ in 0..plan.rot90 { let (nx, ny) = (1.0 - y, x); x = nx; y = ny; }
    if plan.flip_h { x = 1.0 - x; }
    if plan.flip_v { y = 1.0 - y; }
    (x, y)
}

/// Affine Abbildung in Pixeln: p' = c + t + A (p - c).
#[derive(Debug, Clone, Copy)]
struct Affine { a: f64, b: f64, c: f64, d: f64, cx: f64, cy: f64, tx: f64, ty: f64 }

impl Affine {
    fn new(plan: &Plan, w: f64, h: f64) -> Option<Affine> {
        if plan.angle == 0.0 && plan.shear == 0.0 && plan.zoom == 1.0 { return None; }
        let th = plan.angle.to_radians();
        let sh = plan.shear.to_radians().tan();
        // A = zoom * R(-th) * S: Bildkoordinaten zeigen nach unten, eine
        // positive Drehung soll gegen den Uhrzeigersinn laufen wie in jedem Bildprogramm.
        let (cos, sin) = (th.cos(), th.sin());
        // R = [[cos, sin], [-sin, cos]], S = [[1, sh], [0, 1]]
        let (r00, r01, r10, r11) = (cos, sin, -sin, cos);
        let a = plan.zoom * r00;
        let b = plan.zoom * (r00 * sh + r01);
        let c = plan.zoom * r10;
        let d = plan.zoom * (r10 * sh + r11);
        Some(Affine { a, b, c, d, cx: w / 2.0, cy: h / 2.0, tx: plan.tx * w, ty: plan.ty * h })
    }
    fn forward(&self, x: f64, y: f64) -> (f64, f64) {
        let (dx, dy) = (x - self.cx, y - self.cy);
        (self.cx + self.tx + self.a * dx + self.b * dy, self.cy + self.ty + self.c * dx + self.d * dy)
    }
    fn inverse(&self) -> Option<(f64, f64, f64, f64)> {
        let det = self.a * self.d - self.b * self.c;
        if det.abs() < 1e-12 { return None; }
        Some((self.d / det, -self.b / det, -self.c / det, self.a / det))
    }
}

/// Sutherland-Hodgman: Polygon auf das Einheitsquadrat beschneiden.
fn clip_unit(pts: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = pts.to_vec();
    // (Achse, Grenze, innen wenn >=)
    for (axis, edge, keep_ge) in [(0, 0.0, true), (0, 1.0, false), (1, 0.0, true), (1, 1.0, false)] {
        if out.is_empty() { break; }
        let inside = |p: &(f64, f64)| { let v = if axis == 0 { p.0 } else { p.1 }; if keep_ge { v >= edge } else { v <= edge } };
        let cut = |a: &(f64, f64), b: &(f64, f64)| {
            let (va, vb) = if axis == 0 { (a.0, b.0) } else { (a.1, b.1) };
            let t = if (vb - va).abs() < 1e-12 { 0.0 } else { (edge - va) / (vb - va) };
            (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
        };
        let input = std::mem::take(&mut out);
        for i in 0..input.len() {
            let cur = &input[i];
            let prev = &input[(i + input.len() - 1) % input.len()];
            match (inside(prev), inside(cur)) {
                (true, true) => out.push(*cur),
                (true, false) => out.push(cut(prev, cur)),
                (false, true) => { out.push(cut(prev, cur)); out.push(*cur); }
                (false, false) => {}
            }
        }
    }
    out
}

fn poly_area(pts: &[(f64, f64)]) -> f64 {
    let mut s = 0.0;
    for i in 0..pts.len() {
        let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
        s += a.0 * b.1 - b.0 * a.1;
    }
    (s / 2.0).abs()
}

/// Was von einer Box nach dem Beschneiden mindestens bleiben muss (Anteil der
/// Flaeche). Weniger ist meist ein Zipfel, den kein Modell mehr erkennt —
/// als Label waere er falsch.
pub const MIN_VISIBLE: f64 = 0.35;

/// Bildet Formen ab. `w`, `h`: Pixelgroesse nach der exakten Vorstufe.
/// Rueckgabe: neue Formen und wie viele wegfielen.
pub fn transform_shapes(shapes: &[Shape], plan: &Plan, w: f64, h: f64) -> (Vec<Shape>, usize) {
    let aff = Affine::new(plan, w, h);
    let map = |p: (f64, f64)| -> (f64, f64) {
        let (x, y) = exact_point(p, plan);
        match aff {
            Some(a) => { let (px, py) = a.forward(x * w, y * h); (px / w, py / h) }
            None => (x, y),
        }
    };
    let min_px = 2.0;
    let mut out = Vec::new();
    let mut dropped = 0;
    for s in shapes {
        match s {
            Shape::Box { cls, x, y, w: bw, h: bh } => {
                let corners = [(x - bw / 2.0, y - bh / 2.0), (x + bw / 2.0, y - bh / 2.0),
                               (x + bw / 2.0, y + bh / 2.0), (x - bw / 2.0, y + bh / 2.0)];
                let m: Vec<(f64, f64)> = corners.iter().map(|c| map(*c)).collect();
                let (x0, x1) = m.iter().fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.0), b.max(p.0)));
                let (y0, y1) = m.iter().fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.1), b.max(p.1)));
                let full = (x1 - x0) * (y1 - y0);
                let (cx0, cx1, cy0, cy1) = (x0.max(0.0), x1.min(1.0), y0.max(0.0), y1.min(1.0));
                let vis = (cx1 - cx0).max(0.0) * (cy1 - cy0).max(0.0);
                if full <= 0.0 || vis < MIN_VISIBLE * full || (cx1 - cx0) * w < min_px || (cy1 - cy0) * h < min_px {
                    dropped += 1;
                    continue;
                }
                out.push(Shape::Box { cls: *cls, x: (cx0 + cx1) / 2.0, y: (cy0 + cy1) / 2.0, w: cx1 - cx0, h: cy1 - cy0 });
            }
            Shape::Poly { cls, pts } => {
                let m: Vec<(f64, f64)> = pts.iter().map(|p| map(*p)).collect();
                let full = poly_area(&m);
                let c = clip_unit(&m);
                if c.len() < 3 || full <= 0.0 || poly_area(&c) < MIN_VISIBLE * full {
                    dropped += 1;
                    continue;
                }
                out.push(Shape::Poly { cls: *cls, pts: c });
            }
        }
    }
    (out, dropped)
}

// ══════════════════════════════════════════════════════════════════
// PIXEL
// ══════════════════════════════════════════════════════════════════

/// Fuellfarbe fuer Raender, die nach Drehen/Verzerren frei werden. Das Grau
/// 114 ist die Ultralytics-Konvention — ein YOLO-Modell kennt es als "nichts".
pub const FILL: [u8; 3] = [114, 114, 114];

fn exact_pixels(img: RgbImage, plan: &Plan) -> RgbImage {
    let mut img = match plan.rot90 {
        1 => image::imageops::rotate90(&img),
        2 => image::imageops::rotate180(&img),
        3 => image::imageops::rotate270(&img),
        _ => img,
    };
    if plan.flip_h { image::imageops::flip_horizontal_in_place(&mut img); }
    if plan.flip_v { image::imageops::flip_vertical_in_place(&mut img); }
    img
}

fn affine_pixels(src: &RgbImage, aff: &Affine) -> RgbImage {
    let (w, h) = src.dimensions();
    let Some((ia, ib, ic, id)) = aff.inverse() else { return src.clone(); };
    let mut out = RgbImage::from_pixel(w, h, Rgb(FILL));
    let raw = src.as_raw();
    let stride = w as usize * 3;
    for oy in 0..h {
        for ox in 0..w {
            // Pixelmitte, damit eine reine Verschiebung um 0 nichts verschiebt.
            let (px, py) = (ox as f64 + 0.5 - aff.cx - aff.tx, oy as f64 + 0.5 - aff.cy - aff.ty);
            let sx = aff.cx + ia * px + ib * py - 0.5;
            let sy = aff.cy + ic * px + id * py - 0.5;
            if sx < -0.5 || sy < -0.5 || sx > w as f64 - 0.5 || sy > h as f64 - 0.5 { continue; }
            let x0 = sx.floor().max(0.0) as usize;
            let y0 = sy.floor().max(0.0) as usize;
            let x1 = (x0 + 1).min(w as usize - 1);
            let y1 = (y0 + 1).min(h as usize - 1);
            let fx = (sx - x0 as f64).clamp(0.0, 1.0);
            let fy = (sy - y0 as f64).clamp(0.0, 1.0);
            let mut px_out = [0u8; 3];
            for (ch, v) in px_out.iter_mut().enumerate() {
                let p = |x: usize, y: usize| raw[y * stride + x * 3 + ch] as f64;
                let top = p(x0, y0) * (1.0 - fx) + p(x1, y0) * fx;
                let bot = p(x0, y1) * (1.0 - fx) + p(x1, y1) * fx;
                *v = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
            }
            out.put_pixel(ox, oy, Rgb(px_out));
        }
    }
    out
}

fn luma(p: &[u8]) -> f64 { 0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64 }

fn color_pixels(img: &mut RgbImage, plan: &Plan, rng: &mut StdRng) {
    let farbe = plan.brightness != 1.0 || plan.contrast != 1.0 || plan.saturation != 1.0 || plan.grayscale;
    if farbe {
        let n = (img.width() * img.height()).max(1) as f64;
        let mean = if plan.contrast != 1.0 { img.pixels().map(|p| luma(&p.0)).sum::<f64>() / n } else { 0.0 };
        for p in img.pixels_mut() {
            let mut v = [p.0[0] as f64, p.0[1] as f64, p.0[2] as f64];
            for c in v.iter_mut() { *c *= plan.brightness; }
            if plan.contrast != 1.0 { for c in v.iter_mut() { *c = mean + (*c - mean) * plan.contrast; } }
            let g = 0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2];
            let sat = if plan.grayscale { 0.0 } else { plan.saturation };
            if sat != 1.0 { for c in v.iter_mut() { *c = g + (*c - g) * sat; } }
            for (i, c) in v.iter().enumerate() { p.0[i] = c.round().clamp(0.0, 255.0) as u8; }
        }
    }
    if plan.blur > 0.0 {
        let s = (plan.blur * img.width().min(img.height()) as f64 / 640.0).max(0.3) as f32;
        *img = image::imageops::fast_blur(img, s);
    }
    if plan.noise > 0.0 {
        let std = plan.noise * 255.0;
        for p in img.pixels_mut() {
            // Box-Muller: normalverteilt, einmal je Pixel (alle Kanaele gleich
            // waere Helligkeitsrauschen, je Kanal getrennt ist Sensorrauschen).
            for c in p.0.iter_mut() {
                let u1: f64 = rng.gen_range(f64::EPSILON..1.0);
                let u2: f64 = rng.gen::<f64>();
                let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
                *c = (*c as f64 + z * std).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Eine abgewandelte Kopie: Pixel und Formen.
pub struct Augmented {
    pub image:   RgbImage,
    pub shapes:  Vec<Shape>,
    pub dropped: usize,
}

/// Wendet einen Plan an. `rng` wird nur fuer das Rauschen gebraucht.
pub fn apply(img: &DynamicImage, shapes: &[Shape], plan: &Plan, rng: &mut StdRng) -> Augmented {
    let rgb = exact_pixels(img.to_rgb8(), plan);
    let (w, h) = (rgb.width() as f64, rgb.height() as f64);
    let (shapes, dropped) = transform_shapes(shapes, plan, w, h);
    let mut rgb = match Affine::new(plan, w, h) { Some(a) => affine_pixels(&rgb, &a), None => rgb };
    color_pixels(&mut rgb, plan, rng);
    Augmented { image: rgb, shapes, dropped }
}

/// JPEG-Bytes: Qualitaet aus dem Plan (Artefakte) oder 92.
pub fn encode_jpeg(img: &RgbImage, quality: Option<u8>) -> Result<Vec<u8>, String> {
    let mut buf = Cursor::new(Vec::new());
    let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, quality.unwrap_or(92));
    img.write_with_encoder(enc).map_err(|e| format!("JPEG: {}", e))?;
    Ok(buf.into_inner())
}

pub fn open_image(path: &Path) -> Result<DynamicImage, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {}", path.display(), e))?;
    image::load_from_memory(&bytes).map_err(|e| format!("{}: kein lesbares Bild ({})", path.display(), e))
}

/// Erzeugt eine Kopie fertig zum Schreiben.
pub fn augment_one(img: &DynamicImage, shapes: &[Shape], recipe: &Recipe, key: &str, copy: u32, seed: u64)
    -> Result<(Vec<u8>, Vec<Shape>, usize, Plan, (u32, u32)), String>
{
    let mut rng = StdRng::seed_from_u64(seed_for(key, copy, seed));
    let p = plan(recipe, &mut rng);
    let a = apply(img, shapes, &p, &mut rng);
    let dims = a.image.dimensions();
    let bytes = encode_jpeg(&a.image, p.jpeg_quality)?;
    Ok((bytes, a.shapes, a.dropped, p, dims))
}

// ══════════════════════════════════════════════════════════════════
// VORSCHAU
// ══════════════════════════════════════════════════════════════════

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreviewBox { pub cls: usize, pub x: f64, pub y: f64, pub w: f64, pub h: f64 }

#[derive(Debug, Clone, Serialize)]
pub struct PreviewItem {
    /// data:image/jpeg;base64,…
    pub data_url: String,
    pub boxes:    Vec<PreviewBox>,
    pub ops:      Vec<String>,
    pub width:    u32,
    pub height:   u32,
}

fn shapes_to_boxes(shapes: &[Shape]) -> Vec<PreviewBox> {
    shapes.iter().map(|s| match s {
        Shape::Box { cls, x, y, w, h } => PreviewBox { cls: *cls, x: *x, y: *y, w: *w, h: *h },
        Shape::Poly { cls, pts } => {
            let (x0, x1) = pts.iter().fold((1.0f64, 0.0f64), |(a, b), p| (a.min(p.0), b.max(p.0)));
            let (y0, y1) = pts.iter().fold((1.0f64, 0.0f64), |(a, b), p| (a.min(p.1), b.max(p.1)));
            PreviewBox { cls: *cls, x: (x0 + x1) / 2.0, y: (y0 + y1) / 2.0, w: x1 - x0, h: y1 - y0 }
        }
    }).collect()
}

/// Wie CLASS_COLORS in labGroundTruth.ts: dieselbe Klasse, dieselbe Farbe wie im Workbench.
const BOX_COLORS: [[u8; 3]; 12] = [[244, 114, 182], [56, 189, 248], [52, 211, 153], [251, 191, 36], [167, 139, 250], [251, 146, 60], [34, 211, 238], [248, 113, 113], [74, 222, 128], [192, 132, 252], [250, 204, 21], [45, 212, 191]];

/// Boxen als Rahmen ins Bild malen — fuer KI-Clients, die nur das Bild sehen.
pub fn draw_boxes(img: &mut RgbImage, shapes: &[Shape]) {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 { return; }
    let dicke = (w.min(h) / 160).max(2);
    for b in shapes_to_boxes(shapes) {
        let farbe = Rgb(BOX_COLORS[b.cls % BOX_COLORS.len()]);
        let px = |v: f64, max: u32| ((v * max as f64).round().max(0.0) as u32).min(max - 1);
        let (x0, x1) = (px(b.x - b.w / 2.0, w), px(b.x + b.w / 2.0, w));
        let (y0, y1) = (px(b.y - b.h / 2.0, h), px(b.y + b.h / 2.0, h));
        for d in 0..dicke {
            for x in x0..=x1 {
                for y in [y0.saturating_add(d).min(h - 1), y1.saturating_sub(d)] { img.put_pixel(x, y, farbe); }
            }
            for y in y0..=y1 {
                for x in [x0.saturating_add(d).min(w - 1), x1.saturating_sub(d)] { img.put_pixel(x, y, farbe); }
            }
        }
    }
}

/// Verkleinert fuer die Vorschau — 12-Megapixel-Fotos in voller Groesse
/// abzuwandeln dauert, und die Vorschau zeigt sie ohnehin klein.
pub fn preview(img: &DynamicImage, shapes: &[Shape], recipe: &Recipe, count: u32, seed: u64, max_side: u32, draw: bool)
    -> Result<Vec<PreviewItem>, String>
{
    let small = if img.width().max(img.height()) > max_side { img.thumbnail(max_side, max_side) } else { img.clone() };
    let mut out = Vec::new();
    let anzahl = count.clamp(1, 12);
    // Doppelte Beispiele ueberspringen: bei wenigen Schaltern ohne Staerke
    // gibt es nur wenige verschiedene Kopien, dann zeigt die Vorschau weniger.
    let mut schon: Vec<Vec<u8>> = Vec::new();
    for i in 0..anzahl * 4 {
        if out.len() as u32 >= anzahl { break; }
        let mut rng = StdRng::seed_from_u64(seed_for("preview", i, seed));
        let p = plan(recipe, &mut rng);
        let mut a = apply(&small, shapes, &p, &mut rng);
        if draw { draw_boxes(&mut a.image, &a.shapes); }
        let (w, h) = a.image.dimensions();
        let bytes = encode_jpeg(&a.image, p.jpeg_quality)?;
        if schon.contains(&bytes) { continue; }
        schon.push(bytes.clone());
        let shapes = a.shapes;
        out.push(PreviewItem {
            data_url: format!("data:image/jpeg;base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes)),
            boxes: shapes_to_boxes(&shapes), ops: p.ops, width: w, height: h,
        });
    }
    Ok(out)
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn augment_preview(
    app_handle: tauri::AppHandle,
    image_path: String, boxes: Vec<PreviewBox>, recipe: Recipe, count: Option<u32>, seed: Option<u64>,
    max_side: Option<u32>, draw: Option<bool>,
) -> Result<Vec<PreviewItem>, String> {
    use tauri::Manager;
    if recipe.is_empty() { return Err("Keine Abwandlung ausgewählt".to_string()); }
    // Nur Bilder aus FrameTrain-Datasets und -Projekten, wie bei preview_media.
    let data = app_handle.path().app_data_dir().map_err(|e| e.to_string())?;
    let p = std::path::PathBuf::from(&image_path).canonicalize().map_err(|_| "Datei nicht gefunden".to_string())?;
    if !data.canonicalize().map(|d| p.starts_with(d)).unwrap_or(false) {
        return Err("Vorschau nur für Bilder aus FrameTrain-Datasets und -Projekten".to_string());
    }
    tauri::async_runtime::spawn_blocking(move || {
        let img = open_image(&p)?;
        let shapes: Vec<Shape> = boxes.iter().map(|b| Shape::Box { cls: b.cls, x: b.x, y: b.y, w: b.w, h: b.h }).collect();
        preview(&img, &shapes, &recipe, count.unwrap_or(4), seed.unwrap_or(0),
            max_side.unwrap_or(480).clamp(128, 1280), draw.unwrap_or(false))
    }).await.map_err(|e| e.to_string())?
}

/// Bildendungen, die augmentiert werden.
pub fn is_image_ext(path: &Path) -> bool {
    matches!(path.extension().and_then(|e| e.to_str()).map(|e| e.to_lowercase()).as_deref(),
        Some("jpg" | "jpeg" | "png" | "bmp" | "webp"))
}

/// Fortschritt an die Oberflaeche.
#[derive(Debug, Clone, Serialize)]
pub struct AugmentProgress { pub scope: String, pub id: String, pub done: usize, pub total: usize }

pub const PROGRESS_EVENT: &str = "augment-progress";

// ══════════════════════════════════════════════════════════════════
// TESTS
// ══════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool { (a - b).abs() < 1e-6 }

    fn one(cls: usize, x: f64, y: f64, w: f64, h: f64) -> Vec<Shape> { vec![Shape::Box { cls, x, y, w, h }] }

    fn as_box(s: &Shape) -> (f64, f64, f64, f64) {
        match s { Shape::Box { x, y, w, h, .. } => (*x, *y, *w, *h), _ => panic!("keine Box") }
    }

    #[test]
    fn spiegeln_spiegelt_die_box() {
        let p = Plan { flip_h: true, zoom: 1.0, ..Default::default() };
        let (s, d) = transform_shapes(&one(0, 0.2, 0.3, 0.1, 0.2), &p, 100.0, 100.0);
        assert_eq!(d, 0);
        let (x, y, w, h) = as_box(&s[0]);
        assert!(close(x, 0.8) && close(y, 0.3) && close(w, 0.1) && close(h, 0.2));
    }

    #[test]
    fn vierteldrehung_tauscht_breite_und_hoehe() {
        // 90 Grad im Uhrzeigersinn: oben links wandert nach oben rechts.
        let p = Plan { rot90: 1, zoom: 1.0, ..Default::default() };
        let (s, _) = transform_shapes(&one(0, 0.2, 0.1, 0.2, 0.1), &p, 100.0, 200.0);
        let (x, y, w, h) = as_box(&s[0]);
        assert!(close(x, 0.9) && close(y, 0.2) && close(w, 0.1) && close(h, 0.2), "{:?}", s);
    }

    #[test]
    fn pixel_und_box_drehen_gleich() {
        // Ein heller Fleck oben links in einem 40x20-Bild; nach rot90 muss die
        // Box dort liegen, wo der Fleck jetzt ist.
        let mut img = RgbImage::from_pixel(40, 20, Rgb([0, 0, 0]));
        for y in 2..6 { for x in 4..10 { img.put_pixel(x, y, Rgb([255, 255, 255])); } }
        let shapes = one(0, 7.0 / 40.0, 4.0 / 20.0, 6.0 / 40.0, 4.0 / 20.0);
        let p = Plan { rot90: 1, zoom: 1.0, brightness: 1.0, contrast: 1.0, saturation: 1.0, ..Default::default() };
        let mut rng = StdRng::seed_from_u64(1);
        let a = apply(&DynamicImage::ImageRgb8(img), &shapes, &p, &mut rng);
        assert_eq!(a.image.dimensions(), (20, 40));
        let (x, y, w, h) = as_box(&a.shapes[0]);
        let (cx, cy) = ((x * 20.0) as u32, (y * 40.0) as u32);
        assert_eq!(a.image.get_pixel(cx, cy).0, [255, 255, 255], "Mitte der Box {:?}", (x, y, w, h));
    }

    #[test]
    fn drehung_haelt_den_fleck_in_der_box() {
        let mut img = RgbImage::from_pixel(200, 100, Rgb([0, 0, 0]));
        for y in 40..60 { for x in 120..150 { img.put_pixel(x, y, Rgb([255, 0, 0])); } }
        let shapes = one(0, 135.0 / 200.0, 0.5, 30.0 / 200.0, 0.2);
        let p = Plan { angle: 20.0, shear: 8.0, zoom: 1.2, tx: 0.05, ty: -0.03,
            brightness: 1.0, contrast: 1.0, saturation: 1.0, ..Default::default() };
        let mut rng = StdRng::seed_from_u64(1);
        let a = apply(&DynamicImage::ImageRgb8(img), &shapes, &p, &mut rng);
        let (x, y, w, h) = as_box(&a.shapes[0]);
        // Jedes rote Pixel muss in der neuen Box liegen.
        let mut rot = 0;
        for (px, py, v) in a.image.enumerate_pixels() {
            if v.0[0] > 200 && v.0[1] < 50 {
                rot += 1;
                let (nx, ny) = ((px as f64 + 0.5) / 200.0, (py as f64 + 0.5) / 100.0);
                assert!(nx >= x - w / 2.0 - 0.01 && nx <= x + w / 2.0 + 0.01, "x {} ausserhalb", nx);
                assert!(ny >= y - h / 2.0 - 0.02 && ny <= y + h / 2.0 + 0.02, "y {} ausserhalb", ny);
            }
        }
        assert!(rot > 300, "Fleck verschwunden ({} Pixel)", rot);
    }

    #[test]
    fn box_am_rand_faellt_beim_zoomen_weg() {
        let p = Plan { zoom: 1.5, tx: 0.0, ty: 0.0, ..Default::default() };
        let (s, d) = transform_shapes(&one(0, 0.03, 0.5, 0.06, 0.1), &p, 100.0, 100.0);
        assert!(s.is_empty());
        assert_eq!(d, 1);
    }

    #[test]
    fn polygon_wird_beschnitten() {
        let tri = vec![Shape::Poly { cls: 2, pts: vec![(0.5, 0.5), (1.3, 0.5), (0.5, 0.9)] }];
        let p = Plan { zoom: 1.0, ..Default::default() };
        let (s, _) = transform_shapes(&tri, &p, 100.0, 100.0);
        match &s[0] {
            Shape::Poly { cls, pts } => {
                assert_eq!(*cls, 2);
                assert!(pts.iter().all(|(x, y)| *x <= 1.0 + 1e-9 && *y <= 1.0 + 1e-9));
                assert!(pts.len() >= 4);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn yolo_lesen_und_schreiben() {
        let t = "0 0.5 0.5 0.2 0.2\n1 0.1 0.1 0.2 0.1 0.2 0.3\n";
        let s = parse_yolo(t).unwrap();
        assert_eq!(s.len(), 2);
        assert_eq!(parse_yolo(&format_yolo(&s)).unwrap(), s);
        assert!(parse_yolo("0 0.5 0.5\n").is_err());
    }

    #[test]
    fn plan_ist_wiederholbar_und_nie_leer() {
        let r = Recipe { flip_h: true, grayscale: true, rotate: 10.0, ..Default::default() };
        for copy in 0..50 {
            let mut a = StdRng::seed_from_u64(seed_for("s_1", copy, 7));
            let mut b = StdRng::seed_from_u64(seed_for("s_1", copy, 7));
            let pa = plan(&r, &mut a);
            assert_eq!(pa, plan(&r, &mut b));
            assert!(!pa.ops.is_empty());
            assert!(pa.angle.abs() <= 10.0);
        }
    }

    #[test]
    fn rezept_wird_begrenzt() {
        let r = Recipe { rotate: 400.0, noise: f64::NAN, zoom: -1.0, ..Default::default() }.clamped();
        assert_eq!(r.rotate, 45.0);
        assert_eq!(r.noise, 0.0);
        assert_eq!(r.zoom, 0.0);
        assert_eq!(r.enabled(), vec!["rotate"]);
    }

    #[test]
    fn schwarzweiss_hat_gleiche_kanaele() {
        let img = RgbImage::from_fn(8, 8, |x, y| Rgb([(x * 30) as u8, (y * 30) as u8, 200]));
        let p = Plan { grayscale: true, zoom: 1.0, brightness: 1.0, contrast: 1.0, saturation: 1.0, ..Default::default() };
        let mut rng = StdRng::seed_from_u64(3);
        let a = apply(&DynamicImage::ImageRgb8(img), &[], &p, &mut rng);
        assert!(a.image.pixels().all(|p| p.0[0] == p.0[1] && p.0[1] == p.0[2]));
    }

    #[test]
    fn vorschau_liefert_jpeg() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(1000, 600, Rgb([10, 200, 30])));
        let r = Recipe { flip_h: true, blur: 2.0, noise: 0.1, jpeg: true, ..Default::default() };
        let v = preview(&img, &one(0, 0.5, 0.5, 0.2, 0.2), &r, 3, 1, 200, true).unwrap();
        assert_eq!(v.len(), 3);
        assert!(v[0].data_url.starts_with("data:image/jpeg;base64,"));
        assert_eq!(v[0].width.max(v[0].height), 200);
        assert_eq!(v[0].boxes.len(), 1);
    }

    #[test]
    fn vorschau_ohne_doppelte() {
        // Ein asymmetrisches Bild, nur Spiegeln: genau ein verschiedenes Beispiel.
        let mut im = RgbImage::from_pixel(60, 40, Rgb([200, 200, 200]));
        for x in 0..20 { for y in 0..40 { im.put_pixel(x, y, Rgb([0, 0, 0])); } }
        let img = DynamicImage::ImageRgb8(im);
        let r = Recipe { flip_h: true, ..Default::default() };
        let v = preview(&img, &[], &r, 4, 1, 200, false).unwrap();
        assert_eq!(v.len(), 1);
    }
}
