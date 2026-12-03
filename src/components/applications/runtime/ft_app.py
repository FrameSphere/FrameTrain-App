"""FrameTrain Applications - Laufzeit fuer exportierte Workflows.

Nur Standardbibliothek. app.py beschreibt den Workflow (WORKFLOW) und einen
Durchgang (run); diese Datei kuemmert sich um alles drumherum:

  * Modelle ueber die lokale FrameTrain-API oder eigenstaendig (mitkopierte
    Modelle + Modell-Server aus runtime/)
  * Stapel (Ordner, CSV), Tabellen-Ausgabe, Sortieren in Ordner
  * Kommandozeile und eine kleine Web-Oberflaeche mit JSON-API (--serve)

Die Regeln (Vorlagen, Bedingungen, Zahlenformat) entsprechen denen in der
FrameTrain-App, damit ein Workflow hier dasselbe Ergebnis liefert wie dort.
"""

import argparse
import base64
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ACCEPT_EXT = {
    "image": ["png", "jpg", "jpeg", "webp", "bmp", "gif", "tif", "tiff"],
    "audio": ["wav", "mp3", "flac", "ogg", "m4a", "aac"],
    "video": ["mp4", "mov", "avi", "mkv", "webm", "m4v"],
    "text": ["txt", "md", "json", "csv"],
    "any": [],
}
ROW_FIELDS = ["name", "file", "text", "label", "confidence", "count"]


# ---------------------------------------------------------------- Werte

def fmt(v):
    """Wert als Text - Zahlen wie in der App (hoechstens 4 Nachkommastellen)."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")):
            return str(v)
        if v.is_integer():
            return str(int(v))
        r = round(v, 4)
        return str(int(r)) if float(r).is_integer() else repr(r)
    if isinstance(v, str):
        return v
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"))


def main_text(v):
    """Haupttext eines Werts: Text, sonst Label, sonst Dateiname."""
    if not v:
        return ""
    for k in ("text", "label", "name"):
        x = v.get(k)
        if x is not None and x != "":
            return fmt(x)
    return ""


_TPL = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)(?:\.([a-zA-Z_][a-zA-Z0-9_]*))?\s*\}\}")


def render(tpl, values, inp=None):
    """Vorlage fuellen: {{key.feld}}, {{key}} und {{input}} (direkter Vorgaenger)."""
    def repl(m):
        key, field = m.group(1), m.group(2)
        v = inp if key == "input" else values.get(key)
        if not v:
            return ""
        return fmt(v.get(field)) if field else main_text(v)
    return _TPL.sub(repl, tpl or "")


def _num(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if not isinstance(x, str):
        return None
    s = x.strip().replace(",", ".", 1)
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def compare(actual, op, expected):
    a = fmt(actual).strip()
    e = str(expected if expected is not None else "").strip()
    if op == "empty":
        return a == ""
    if op == "notempty":
        return a != ""
    if op == "eq":
        return a.lower() == e.lower()
    if op == "neq":
        return a.lower() != e.lower()
    if op == "contains":
        return e.lower() in a.lower()
    x, y = _num(actual), _num(e)
    if x is None or y is None:
        return False
    return {"gt": x > y, "gte": x >= y, "lt": x < y, "lte": x <= y}.get(op, False)


def model_value(r):
    """Antwort eines Modells in einen Wert uebersetzen (wie modelValue in der App)."""
    predicted = r.get("predicted")
    predicted = "" if predicted is None else str(predicted)
    top = [{"label": str(p.get("label", p.get("class", ""))), "score": float(p.get("score", p.get("confidence", 0)) or 0)}
           for p in (r.get("top_predictions") or [])]
    v = {"label": predicted, "text": predicted}
    if isinstance(r.get("confidence"), (int, float)):
        v["confidence"] = r["confidence"]
    elif top:
        v["confidence"] = top[0]["score"]
    if top:
        v["top"] = top
    if isinstance(r.get("boxes"), list):
        # Erkennung: Label = beste Klasse, Text = Kurzfassung; ohne Treffer beides leer
        v["boxes"] = r["boxes"]
        v["count"] = len(r["boxes"])
        v["label"] = top[0]["label"] if r["boxes"] and top else ""
        if not r["boxes"]:
            v["text"] = ""
            v["confidence"] = ""
    extra = r.get("extra") or r
    out_file = extra.get("audio_path") or extra.get("image_path")
    if out_file:
        v["file"] = out_file
    if isinstance(r.get("inference_ms"), (int, float)):
        v["ms"] = r["inference_ms"]
    elif isinstance(r.get("inference_time"), (int, float)):
        v["ms"] = r["inference_time"] * 1000.0
    return v


def flatten_row(order, values):
    row = {}
    for key in order:
        v = values.get(key)
        if not v:
            continue
        # Zeile aus einer CSV-Eingabe: die Original-Spalten unveraendert uebernehmen
        if isinstance(v.get("row"), dict):
            for c, x in v["row"].items():
                row[c] = fmt(x)
            continue
        for f in ROW_FIELDS:
            x = v.get(f)
            if x is None:
                continue
            row["%s.%s" % (key, f)] = x if isinstance(x, (int, float)) and not isinstance(x, bool) else fmt(x)
    return row


def switch_case(cfg, inp):
    """Ausgang von "Nach Klasse verzweigen": id des ersten passenden Falls, sonst "other"."""
    actual = fmt((inp or {}).get(cfg.get("field") or "label")).strip().lower()
    for c in cfg.get("cases") or []:
        val = str(c.get("value") or "").strip()
        if val and val.lower() == actual:
            return c["id"]
    return "other"


def box_rect(b):
    """Rechteck eines Treffers: Pixel (x1..y2, xmin..ymax) oder 0..1 (box = Mitte + Groesse)."""
    def num(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool)
    label = str(b.get("label") or b.get("class") or b.get("name") or "")
    conf = b.get("confidence") if num(b.get("confidence")) else (b.get("score") if num(b.get("score")) else None)
    if all(num(b.get(k)) for k in ("x1", "y1", "x2", "y2")):
        return {"x1": b["x1"], "y1": b["y1"], "x2": b["x2"], "y2": b["y2"], "normalized": False, "label": label, "confidence": conf}
    box = b.get("box")
    if isinstance(box, list) and len(box) == 4 and all(num(x) for x in box):
        cx, cy, w, h = box
        return {"x1": cx - w / 2, "y1": cy - h / 2, "x2": cx + w / 2, "y2": cy + h / 2, "normalized": True, "label": label, "confidence": conf}
    if all(num(b.get(k)) for k in ("xmin", "ymin", "xmax", "ymax")):
        return {"x1": b["xmin"], "y1": b["ymin"], "x2": b["xmax"], "y2": b["ymax"], "normalized": False, "label": label, "confidence": conf}
    return None


def crop_rects(value, cfg):
    """Welche Treffer ausgeschnitten werden (wie cropRects in der App)."""
    boxes = (value or {}).get("boxes") or []
    min_conf = float(cfg.get("minConfidence") or 0)
    wanted = [x.strip().lower() for x in str(cfg.get("labels") or "").split(",") if x.strip()]
    rects = [r for r in (box_rect(b or {}) for b in boxes) if r]
    rects = [r for r in rects if (r["confidence"] if r["confidence"] is not None else 1) >= min_conf]
    if wanted:
        rects = [r for r in rects if r["label"].lower() in wanted]
    if not rects:
        return []
    if cfg.get("which") == "best":
        best = rects[0]
        for r in rects[1:]:
            if (r["confidence"] or 0) > (best["confidence"] or 0):
                best = r
        return [best]
    if cfg.get("which") == "largest":
        area = lambda r: abs((r["x2"] - r["x1"]) * (r["y2"] - r["y1"]))
        best = rects[0]
        for r in rects[1:]:
            if area(r) > area(best):
                best = r
        return [best]
    return rects


def crop_bounds(r, w, h, pad):
    """Pixel-Rechteck, um pad (Anteil) vergroessert und aufs Bild begrenzt (wie crop_bounds in Rust)."""
    sx, sy = (w, h) if r["normalized"] else (1, 1)
    x1, y1 = min(r["x1"], r["x2"]) * sx, min(r["y1"], r["y2"]) * sy
    x2, y2 = max(r["x1"], r["x2"]) * sx, max(r["y1"], r["y2"]) * sy
    pad = min(max(float(pad or 0), 0.0), 1.0)
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = max(x1 - px, 0.0), max(y1 - py, 0.0)
    x2, y2 = min(x2 + px, float(w)), min(y2 + py, float(h))
    cw, ch = int(round(x2 - x1)), int(round(y2 - y1))
    if cw < 2 or ch < 2:
        return None
    left, top = int(round(x1)), int(round(y1))
    return left, top, min(cw, w - left), min(ch, h - top)


def crop_image(src, rects, folder, pad):
    """Treffer als JPEG ausschneiden. Braucht Pillow (pip install pillow)."""
    try:
        from PIL import Image
    except ImportError:
        raise ModelError("Treffer ausschneiden braucht Pillow: pip install pillow")
    out_dir = Path(folder).expanduser() if folder else Path(tempfile.gettempdir()) / "ft_app_crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path(src)
    paths = []
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        for i, r in enumerate(rects):
            b = crop_bounds(r, w, h, pad)
            if not b:
                paths.append(None)
                continue
            left, top, cw, ch = b
            label = ("_" + safe_folder(r["label"]).replace(" ", "_")) if r["label"].strip() else ""
            dest = out_dir / ("%s_%d%s.jpg" % (src.stem, i + 1, label))
            n = 2
            while dest.exists():
                dest = out_dir / ("%s_%d%s_%d.jpg" % (src.stem, i + 1, label, n))
                n += 1
            im.crop((left, top, left + cw, top + ch)).save(str(dest), "JPEG", quality=92)
            paths.append(str(dest))
    return paths


def csv_cell(x):
    s = fmt(x)
    return '"%s"' % s.replace('"', '""') if re.search(r'[",\n\r;]', s) else s


def to_csv(rows, columns, header=True):
    lines = [",".join(csv_cell(r.get(c)) for c in columns) for r in rows]
    if header:
        lines.insert(0, ",".join(csv_cell(c) for c in columns))
    return "\n".join(lines) + "\n"


def safe_folder(label):
    s = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", label or "")
    s = s.strip().lstrip(".").strip()[:80].strip()
    return s or "unlabeled"


# ---------------------------------------------------------------- Dateien

def list_folder(path, exts, recursive=False):
    root = Path(path).expanduser()
    if not root.is_dir():
        raise FileNotFoundError("Ordner nicht gefunden: %s" % path)
    exts = {e.lower() for e in exts}
    it = root.rglob("*") if recursive else root.iterdir()
    files = [p for p in it if p.is_file() and not p.name.startswith(".")
             and (not exts or p.suffix.lower().lstrip(".") in exts)]
    return sorted(str(p) for p in files)


def _split(line, sep):
    out, cur, q, i = [], "", False, 0
    while i < len(line):
        ch = line[i]
        if q:
            if ch == '"':
                if i + 1 < len(line) and line[i + 1] == '"':
                    cur += '"'
                    i += 1
                else:
                    q = False
            else:
                cur += ch
        elif ch == '"':
            q = True
        elif ch == sep:
            out.append(cur)
            cur = ""
        else:
            cur += ch
        i += 1
    out.append(cur)
    return [f.strip() for f in out]


def _records(content):
    out, buf = [], None
    for raw in content.split("\n"):
        line = raw[:-1] if raw.endswith("\r") else raw
        buf = line if buf is None else buf + "\n" + line
        if buf.count('"') % 2 == 0:
            if buf.strip():
                out.append(buf)
            buf = None
    if buf and buf.strip():
        out.append(buf)
    return out


def parse_table(path):
    """CSV/TSV mit Kopfzeile; das Trennzeichen kommt aus der Kopfzeile."""
    content = Path(path).expanduser().read_text(encoding="utf-8-sig", errors="replace")
    lines = _records(content)
    if not lines:
        return [], []
    sep = max([",", ";", "\t"], key=lambda s: len(_split(lines[0], s)))
    columns = _split(lines[0], sep)
    rows = []
    for l in lines[1:]:
        f = _split(l, sep)
        rows.append({c: (f[i] if i < len(f) else "") for i, c in enumerate(columns)})
    return columns, rows


def table_column(columns, wanted):
    w = (wanted or "").strip()
    if not w:
        return None
    for c in columns:
        if c == w:
            return c
    for c in columns:
        if c.lower() == w.lower():
            return c
    if w.isdigit() and 0 < int(w) <= len(columns):
        return columns[int(w) - 1]
    return None


def copy_into(src, folder, sub):
    dest_dir = Path(folder).expanduser() / safe_folder(sub)
    dest_dir.mkdir(parents=True, exist_ok=True)
    src = Path(src)
    dest = dest_dir / src.name
    n = 2
    while dest.exists():
        dest = dest_dir / ("%s_%d%s" % (src.stem, n, src.suffix))
        n += 1
    shutil.copy2(str(src), str(dest))
    return str(dest)


# ---------------------------------------------------------------- Modelle

class ModelError(Exception):
    pass


class ApiModel:
    """Fragt ein in FrameTrain gehostetes Modell ueber die lokale API."""

    def __init__(self, spec, api_url, token):
        self.spec = spec
        self.url = api_url.rstrip("/") + "/infer"
        self.token = token

    def infer(self, value, question=None, params=None):
        body = {"model": self.spec.get("version_id") or self.spec.get("name")}
        if value.get("file"):
            body["file_path"] = str(Path(value["file"]).expanduser().resolve())
        else:
            body["text"] = value.get("text") if isinstance(value.get("text"), str) else main_text(value)
        if question:
            body["question"] = question
        if params:
            body["params"] = params
        req = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer %s" % self.token})
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read().decode("utf-8")).get("error", {}).get("message")
            except Exception:
                msg = None
            raise ModelError(msg or "FrameTrain-API: HTTP %s" % e.code)
        except urllib.error.URLError as e:
            raise ModelError("FrameTrain-API nicht erreichbar (%s). Laeuft FrameTrain, und ist die API "
                             "unter Hosting eingeschaltet?" % e.reason)
        return model_value(data.get("result") or {})

    def close(self):
        pass


class LocalModel:
    """Startet den Modell-Server aus runtime/ mit dem mitkopierten Modell."""

    SCRIPTS = {
        "hf": ("test_engine/model_server.py", "--model-path"),
        "yolo": ("train_engine/plugins/yolo/yolo_inference_server.py", "--model-dir"),
        "canvas": ("train_engine/plugins/canvas/canvas_inference_server.py", "--model-dir"),
    }

    def __init__(self, spec, root, python=None):
        self.spec = spec
        self.root = Path(root)
        self.python = python or os.environ.get("FRAMETRAIN_PYTHON") or sys.executable
        self.proc = None
        self.lines = None
        self.ready = {}
        self.lock = threading.Lock()

    def _start(self):
        server = self.spec.get("server", "hf")
        script, flag = self.SCRIPTS[server]
        script_path = self.root / "runtime" / script
        model_dir = self.root / self.spec["dir"]
        if not model_dir.exists():
            raise ModelError("Modell-Ordner fehlt: %s" % model_dir)
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        self.proc = subprocess.Popen([self.python, str(script_path), flag, str(model_dir)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
                                     text=True, encoding="utf-8", bufsize=1, env=env)
        self.lines = queue.Queue()

        def pump(stream, q):
            for line in stream:
                q.put(line)
            q.put(None)
        threading.Thread(target=pump, args=(self.proc.stdout, self.lines), daemon=True).start()
        deadline = time.time() + 300
        while True:
            msg = self._read(max(1, deadline - time.time()))
            if msg.get("type") == "ready":
                self.ready = msg
                return
            if msg.get("type") == "error":
                raise ModelError(msg.get("message") or "Modell konnte nicht geladen werden")

    def _read(self, timeout):
        end = time.time() + timeout
        while True:
            left = end - time.time()
            if left <= 0:
                raise ModelError("Zeitlimit: Modell-Server antwortet nicht")
            try:
                line = self.lines.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                raise ModelError("Modell-Server wurde beendet (Python-Pakete installiert? siehe README)")
            try:
                return json.loads(line.strip())
            except ValueError:
                continue

    def _request(self, value, question, params):
        server = self.spec.get("server", "hf")
        kind = self.ready.get("input_kind", "text")
        modality = self.ready.get("modality", "text")
        f = value.get("file")
        text = value.get("text") if isinstance(value.get("text"), str) else main_text(value)
        if server == "canvas":
            if f:
                req = {"input": f, "input_type": "image"}
            else:
                parts = [p for p in re.split(r"[,;\s]+", text or "") if p]
                try:
                    req = {"input": [float(p) for p in parts], "input_type": "tensor"}
                except ValueError:
                    req = {"input": text, "input_type": "text"}
        elif kind == "video":
            if not f:
                raise ModelError("Dieses Modell erwartet eine Video-Datei.")
            req = {"file_path": f}
        elif kind in ("image", "audio") or server == "yolo":
            if not f:
                raise ModelError("Dieses Modell erwartet eine Datei (%s)." % kind)
            req = {"file_path": f}
            if question and modality == "vlm":
                req["question"] = question
        else:
            if f:
                raise ModelError("Dieses Modell erwartet Text, bekommen hat es eine Datei.")
            req = {"text": text or ""}
            if question and modality in ("qa", "reranker"):
                req["question"] = question
        for k, val in (params or {}).items():
            req.setdefault(k, val)
        return req

    def infer(self, value, question=None, params=None):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            req = self._request(value, question, params)
            self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            while True:
                msg = self._read(900)
                if msg.get("type") == "token":
                    continue
                if msg.get("type") == "error":
                    raise ModelError(msg.get("message") or "Inferenz-Fehler")
                return model_value(msg)

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


# ---------------------------------------------------------------- Ablauf

class Context:
    """Wird an run() uebergeben: Modelle, Ausgaben und Fehler eines Durchgangs."""

    def __init__(self, app, item_name):
        self.app = app
        self.item_name = item_name
        self.part = ""
        self.errors = {}
        self.results = []
        self.ran = []

    def model(self, key):
        return self.app.model(key)

    @contextmanager
    def step(self, key):
        try:
            yield
            self.ran.append(key)
        except Exception as e:  # ein Fehler stoppt nur diesen Zweig
            msg = (self.part + ": " if self.part else "") + (str(e) or type(e).__name__)
            self.errors[key] = self.errors[key] + "; " + msg if key in self.errors else msg

    @contextmanager
    def part_of(self, index):
        """Teil-Durchgang hinter "Treffer ausschneiden" (#1, #2 ...)."""
        prev = self.part
        self.part = prev + "#%d" % index
        try:
            yield
        finally:
            self.part = prev

    def crop(self, key, src, value, cfg):
        if not src:
            raise ModelError("Kein Bild zum Ausschneiden")
        rects = crop_rects(value, cfg)
        paths = crop_image(src, rects, cfg.get("folder") or "", cfg.get("padding") or 0) if rects else []
        parts = [(i, r, p) for i, (r, p) in enumerate(zip(rects, paths)) if p]
        out = []
        for i, r, p in parts:
            part = {"file": p, "name": os.path.basename(p), "label": r["label"], "text": r["label"], "index": i + 1, "count": len(parts)}
            if r["confidence"] is not None:
                part["confidence"] = r["confidence"]
            out.append(part)
        return out

    def result(self, key, label, text):
        self.results.append({"key": key, "label": label + (" " + self.part if self.part else ""), "text": text})
        return {"text": text}

    def table(self, key, values):
        row = {"item": self.item_name + (" " + self.part if self.part else "")}
        row.update(flatten_row(self.app.order, values))
        self.app.tables.setdefault(key, []).append(row)
        return {"text": self.app.outputs[key].get("path", "")}

    def sort(self, key, src, label):
        if not src:
            raise ModelError("Keine Datei zum Sortieren")
        label = fmt(label) or "unlabeled"
        dest = copy_into(src, self.app.outputs[key]["folder"], label)
        self.app.sorted += 1
        return {"file": dest, "text": label}


def pick(v, on, sources):
    """Wert des ersten aktiven Vorgaengers ("key" oder "key:yes"/"key:no")."""
    for s in sources:
        if s in on:
            return v.get(s.split(":")[0], {})
    return {}


class App:
    def __init__(self, app_file, workflow):
        self.root = Path(app_file).resolve().parent
        self.wf = workflow
        self.order = workflow["order"]
        self.outputs = {o["key"]: o for o in workflow.get("outputs", [])}
        self.tables = {}
        self.sorted = 0
        self.models = {}
        self.specs = self._json("models.json") or {}
        self.config = self._json("config.json") or {}
        self.append_tables = False

    def _json(self, name):
        p = self.root / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def _token(self):
        tok = os.environ.get("FRAMETRAIN_API_TOKEN")
        if tok:
            return tok.strip()
        p = self.root / ".frametrain_token"
        return p.read_text(encoding="utf-8").strip() if p.exists() else ""

    def model(self, key):
        if key not in self.models:
            spec = self.specs.get(key)
            if not spec:
                raise ModelError("Modell '%s' fehlt in models.json" % key)
            mode = os.environ.get("FRAMETRAIN_MODE") or self.config.get("mode", "api")
            if mode == "local":
                self.models[key] = LocalModel(spec, self.root, self.config.get("python"))
            else:
                url = os.environ.get("FRAMETRAIN_API_URL") or self.config.get("api_url", "http://127.0.0.1:47860/v1")
                self.models[key] = ApiModel(spec, url, self._token())
        return self.models[key]

    def close(self):
        for m in self.models.values():
            m.close()

    # -- Eingaben

    def _items(self, given, files=None):
        batch = next((i for i in self.wf["inputs"] if i["type"] in ("input.folder", "input.table")), None)
        if not batch:
            return [("", {})]
        override = (given.get(batch["key"]) or {}).get("text") or (given.get(batch["key"]) or {}).get("file")
        path = override or batch.get("path", "")
        if batch["type"] == "input.folder":
            if files is not None:
                return [(os.path.basename(f), {batch["key"]: {"file": f, "name": os.path.basename(f)}}) for f in files]
            files = list_folder(path, ACCEPT_EXT.get(batch.get("accept", "any"), []), batch.get("recursive", False))
            if batch.get("limit"):
                files = files[: int(batch["limit"])]
            return [(os.path.basename(f), {batch["key"]: {"file": f, "name": os.path.basename(f)}}) for f in files]
        columns, rows = parse_table(path)
        col = table_column(columns, batch.get("column", ""))
        if not col:
            raise ModelError("Spalte '%s' nicht in %s (vorhanden: %s)" % (batch.get("column"), path, ", ".join(columns)))
        return [("#%d" % (i + 1), {batch["key"]: {"text": r[col], "row": r, "name": "#%d" % (i + 1)}})
                for i, r in enumerate(rows)]

    def _fixed(self, given):
        out = {}
        for i in self.wf["inputs"]:
            if i["type"] == "input.text":
                g = given.get(i["key"]) or {}
                out[i["key"]] = {"text": g.get("text", i.get("default", ""))}
            elif i["type"] == "input.file":
                g = given.get(i["key"]) or {}
                f = (g.get("file") or g.get("text") or i.get("default") or "").strip()
                out[i["key"]] = {"file": f, "name": os.path.basename(f)} if f else {}
        return out

    def run(self, run_fn, given=None, limit=None, on_item=None, files=None):
        """Alle Durchgaenge ausfuehren; Rueckgabe wie in der App (items, written, sorted)."""
        given = given or {}
        self.tables = {k: [] for k, o in self.outputs.items() if o["type"] == "output.table"}
        self.sorted = 0
        fixed = self._fixed(given)
        items = self._items(given, files)
        if limit:
            items = items[: int(limit)]
        summary = {"total": len(items), "items": [], "written": [], "sorted": 0, "errors": 0}
        for idx, (name, batch_val) in enumerate(items):
            t0 = time.time()
            inputs = dict(fixed)
            inputs.update(batch_val)
            if not name:
                first = next(iter(fixed.values()), {})
                name = main_text(first)[:60]
            ctx = Context(self, name)
            values = run_fn(inputs, ctx)
            item = {"index": idx, "name": name, "values": values, "errors": ctx.errors,
                    "results": ctx.results, "ran": ctx.ran, "ms": int((time.time() - t0) * 1000)}
            if ctx.errors:
                summary["errors"] += 1
            summary["items"].append(item)
            if on_item:
                on_item(item, idx + 1, len(items))
        self._write_tables(summary)
        summary["sorted"] = self.sorted
        return summary

    def _write_tables(self, summary):
        for key, rows in self.tables.items():
            o = self.outputs[key]
            path = Path(o["path"]).expanduser()
            if not path.is_absolute():
                path = self.root / path
            path.parent.mkdir(parents=True, exist_ok=True)
            append = bool(o.get("append")) or self.append_tables
            fmt_ = o.get("format", "csv")
            if fmt_ == "json":
                path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            elif fmt_ == "jsonl":
                with open(path, "a" if append else "w", encoding="utf-8") as fh:
                    for r in rows:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            else:
                columns = ["item"]
                for r in rows:
                    for c in r:
                        if c not in columns:
                            columns.append(c)
                fresh = not append or not path.exists() or path.stat().st_size == 0
                with open(path, "a" if append else "w", encoding="utf-8", newline="") as fh:
                    fh.write(to_csv(rows, columns, header=fresh))
            summary["written"].append({"key": key, "path": str(path), "rows": len(rows)})

    # -- Kommandozeile

    def main(self, run_fn, argv=None):
        wf = self.wf
        p = argparse.ArgumentParser(prog="app.py", description=wf.get("name", "FrameTrain Application"))
        for i in wf["inputs"]:
            help_ = {"input.text": "Text", "input.file": "Datei", "input.folder": "Ordner (ersetzt %s)" % i.get("path", ""),
                     "input.table": "CSV-Datei (ersetzt %s)" % i.get("path", "")}[i["type"]]
            p.add_argument("--" + i["key"], dest="in_" + i["key"], help="%s: %s" % (i["label"], help_))
        p.add_argument("value", nargs="?", help="Eingabe fuer '%s'" % wf["inputs"][0]["label"] if wf["inputs"] else None)
        p.add_argument("--limit", type=int, help="nur die ersten N Durchgaenge")
        p.add_argument("--json", action="store_true", help="Ergebnis als JSON ausgeben")
        p.add_argument("--serve", action="store_true", help="Web-Oberflaeche und JSON-API starten")
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int, default=8765)
        batch = next((i for i in wf["inputs"] if i["type"] == "input.folder"), None)
        if batch:
            p.add_argument("--watch", action="store_true", help="Ordner beobachten: jede neue Datei laeuft durch (Strg+C beendet)")
            p.add_argument("--interval", type=float, default=float(batch.get("interval") or 15), help="beim Beobachten alle N Sekunden nachsehen")
        a = p.parse_args(argv)

        if a.serve:
            return self.serve(run_fn, a.host, a.port)

        given = {}
        for n, i in enumerate(wf["inputs"]):
            val = getattr(a, "in_" + i["key"])
            if val is None and n == 0 and a.value is not None:
                val = a.value
            if val is None and i["type"] == "input.text" and not i.get("default") and sys.stdin.isatty():
                val = input("%s: " % i["label"])
            if val is None and i["type"] == "input.file" and not i.get("default") and sys.stdin.isatty():
                val = input("%s (Pfad): " % i["label"]).strip().strip("'\"")
            if val is not None:
                given[i["key"]] = {"file": val} if i["type"] == "input.file" else {"text": val}

        def show(item, done, total):
            if a.json:
                return
            head = "[%d/%d] %s" % (done, total, item["name"]) if total > 1 else item["name"]
            if head.strip():
                print(head)
            for r in item["results"]:
                print("  %s: %s" % (r["label"], r["text"]))
            for k, e in item["errors"].items():
                print("  Fehler in %s: %s" % (k, e), file=sys.stderr)

        if batch and a.watch:
            return self.watch(run_fn, given, batch, a.interval, show)

        try:
            summary = self.run(run_fn, given, a.limit, show)
        finally:
            self.close()
        if a.json:
            print(json.dumps(_public(summary), ensure_ascii=False, indent=2))
        else:
            for w in summary["written"]:
                print("Gespeichert: %s (%d Zeilen)" % (w["path"], w["rows"]))
            if summary["sorted"]:
                print("Einsortiert: %d Dateien" % summary["sorted"])
            if summary["errors"]:
                print("%d von %d Durchgaengen mit Fehlern" % (summary["errors"], summary["total"]), file=sys.stderr)
        return 1 if summary["errors"] and summary["errors"] == summary["total"] else 0

    # -- Ordner beobachten

    def watch(self, run_fn, given, batch, interval, show=None):
        """Laeuft fuer jede neue Datei im Ordner. Was beim Start schon da ist, bleibt liegen;
        eine neue Datei laeuft beim zweiten Blick (halb kopierte Dateien nicht anfassen)."""
        override = (given.get(batch["key"]) or {}).get("text") or (given.get(batch["key"]) or {}).get("file")
        folder = override or batch.get("path", "")
        exts = ACCEPT_EXT.get(batch.get("accept", "any"), [])
        self.append_tables = True  # jede neue Datei haengt an die Tabellen an
        seen = set(list_folder(folder, exts, batch.get("recursive", False)))
        waiting = set()
        print("Beobachte %s (alle %gs, Strg+C beendet) ..." % (folder, interval), flush=True)
        try:
            while True:
                time.sleep(max(1.0, interval))
                files = list_folder(folder, exts, batch.get("recursive", False))
                fresh = [f for f in files if f not in seen]
                ready = [f for f in fresh if f in waiting]
                waiting = set(f for f in fresh if f not in waiting)
                if not ready:
                    continue
                seen.update(ready)
                summary = self.run(run_fn, given, None, show, files=ready)
                for w in summary["written"]:
                    print("Gespeichert: %s (+%d Zeilen)" % (w["path"], w["rows"]), flush=True)
        except KeyboardInterrupt:
            print("Beendet.")
        finally:
            self.close()
        return 0

    # -- Web-Oberflaeche

    def serve(self, run_fn, host, port):
        app = self
        lock = threading.Lock()
        uploads = Path(tempfile.mkdtemp(prefix="ft_app_"))
        self.append_tables = True  # jede Anfrage ist ein Lauf: Tabellen wachsen

        class Handler(BaseHTTPRequestHandler):
            def _send(self, code, body, ctype="application/json; charset=utf-8"):
                data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    self._send(200, _page(app.wf).encode("utf-8"), "text/html; charset=utf-8")
                elif self.path == "/health":
                    self._send(200, {"ok": True})
                elif self.path == "/workflow":
                    self._send(200, {"name": app.wf.get("name"), "inputs": app.wf["inputs"]})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                if self.path != "/run":
                    return self._send(404, {"error": "not found"})
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
                    given = {}
                    for key, val in (body.get("inputs") or {}).items():
                        if isinstance(val, str):
                            val = {"text": val}
                        if val.get("file_base64"):
                            name = os.path.basename(val.get("filename") or "upload.bin")
                            dest = uploads / ("%d_%s" % (int(time.time() * 1000), name))
                            dest.write_bytes(base64.b64decode(val["file_base64"]))
                            val = {"file": str(dest)}
                        given[key] = val
                    with lock:
                        summary = app.run(run_fn, given, body.get("limit"))
                    self._send(200, _public(summary))
                except Exception as e:
                    self._send(500, {"error": str(e)})

        srv = ThreadingHTTPServer((host, port), Handler)
        print("%s laeuft auf http://%s:%d  (JSON: POST /run)" % (self.wf.get("name", "App"), host, port))
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
            self.close()
            shutil.rmtree(str(uploads), ignore_errors=True)
        return 0


def _public(summary):
    """Ergebnis ohne grosse Rohdaten (Boxen bleiben, sie sind das Ergebnis)."""
    out = dict(summary)
    out["items"] = [dict(i, values={k: {f: x for f, x in v.items() if f != "row"} for k, v in i["values"].items()})
                    for i in summary["items"]]
    return out


def _page(wf):
    fields = []
    for i in wf["inputs"]:
        k, label = i["key"], i["label"]
        if i["type"] == "input.text":
            fields.append('<label>%s<textarea name="%s" rows="3">%s</textarea></label>' % (label, k, i.get("default", "")))
        elif i["type"] == "input.file":
            acc = ",".join("." + e for e in ACCEPT_EXT.get(i.get("accept", "any"), []))
            fields.append('<label>%s<input type="file" name="%s" accept="%s"></label>' % (label, k, acc))
        else:
            fields.append('<label>%s<input type="text" name="%s" value="%s"></label>' % (label, k, i.get("path", "")))
    return _PAGE.replace("__TITLE__", wf.get("name", "App")).replace("__FIELDS__", "\n".join(fields))


_PAGE = """<!doctype html><html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title><style>
:root{color-scheme:light dark;--b:#8884;--a:#6d5dfc}
body{font:15px/1.5 system-ui,sans-serif;max-width:720px;margin:40px auto;padding:0 16px}
h1{font-size:22px;font-weight:600}label{display:block;margin:14px 0;font-size:13px;opacity:.85}
textarea,input[type=text]{display:block;width:100%;box-sizing:border-box;margin-top:4px;padding:8px;border:1px solid var(--b);border-radius:8px;font:inherit;background:transparent}
input[type=file]{display:block;margin-top:6px}button{padding:8px 18px;border:0;border-radius:8px;background:var(--a);color:#fff;font:inherit;cursor:pointer}
button:disabled{opacity:.5}.item{border:1px solid var(--b);border-radius:10px;padding:10px 14px;margin:10px 0}
.res b{font-weight:600}.err{color:#d33}pre{white-space:pre-wrap;font-size:12px;opacity:.75}
</style></head><body><h1>__TITLE__</h1><form id="f">__FIELDS__<button id="go">Ausfuehren</button></form><div id="out"></div>
<script>
const f=document.getElementById('f'),out=document.getElementById('out'),go=document.getElementById('go');
const b64=file=>new Promise((ok,no)=>{const r=new FileReader();r.onload=()=>ok(String(r.result).split(',')[1]);r.onerror=no;r.readAsDataURL(file)});
const esc=s=>String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
f.onsubmit=async e=>{e.preventDefault();go.disabled=true;out.textContent='...';const inputs={};
for(const el of f.elements){if(!el.name)continue;if(el.type==='file'){if(el.files[0])inputs[el.name]={filename:el.files[0].name,file_base64:await b64(el.files[0])}}else inputs[el.name]={text:el.value}}
try{const r=await fetch('/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({inputs})});const d=await r.json();
if(d.error){out.innerHTML='<p class="err">'+esc(d.error)+'</p>'}else{out.innerHTML=d.items.map(i=>'<div class="item">'+(i.name?'<div><b>'+esc(i.name)+'</b></div>':'')
+i.results.map(x=>'<div class="res">'+esc(x.label)+': <b>'+esc(x.text)+'</b></div>').join('')
+Object.entries(i.errors).map(([k,v])=>'<div class="err">'+esc(k)+': '+esc(v)+'</div>').join('')+'</div>').join('')
+(d.written||[]).map(w=>'<pre>'+esc(w.path)+' ('+w.rows+')</pre>').join('')}}catch(err){out.innerHTML='<p class="err">'+esc(err)+'</p>'}go.disabled=false}
</script></body></html>"""
