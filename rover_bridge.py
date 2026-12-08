"""Bridge between the leaf classifier and the spray rover.

    .venv\\Scripts\\python rover_bridge.py                 # find the board itself
    .venv\\Scripts\\python rover_bridge.py --port COM5
    .venv\\Scripts\\python rover_bridge.py --simulate      # no hardware needed

Opens http://127.0.0.1:8001. The page shows the live camera; every frame goes
to the model; when a diseased leaf is confirmed the bridge saves the frame to
database/, marks a field position for it, and sends one spray command to the
ESP32 over USB serial.

There is no GPS on the rover yet, so the saved position is a random point near
--field-center (a placeholder tea-estate location by default) - close enough
to plot sensible-looking pins on the field map, not a real fix. Swap it for a
real GPS reading later without changing anything else here.

The database can be browsed, corrected and deleted from the page itself - no
firmware or protocol change needed for any of that, it is all in this file and
web/rover.html.

How long to spray is per disease - SPRAY_SECONDS below. The rover sketch cuts
power to both wheel motors, opens the pump and swings the nozzle side to side
without pause for that long, then carries on.

Each finished cycle reports sweeps=N, how many times the nozzle reached an end
and turned back - about 7 in ten seconds. A 0 or a 1 means it crept one way and
stuck, so the bridge says so loudly in the log. To check the servo on its own,
with the pump shut:  sweep 10000

Nothing new to install except pyserial:
    .venv\\Scripts\\pip install pyserial
"""
import argparse
import base64
import io
import json
import math
import mimetypes
import os
import queue
import random
import sqlite3
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image

from common import ROOT

WEB = ROOT / "web"
PAGE = WEB / "rover.html"
DB_DIR = ROOT / "database"
DB_PATH = DB_DIR / "detections.db"
IMG_DIR = DB_DIR / "images"

MAX_UPLOAD = 25 * 1024 * 1024

# ---------------------------------------------------------------- spray plan
# Seconds of pump + nozzle sweep per disease - three diseases, three lengths,
# matching stop1 / stop2 / stop3 in the firmware.
#
# Only 10 s and 15 s were ever specified, back when there were two diseases.
# 20 s for the third is a guess: change it here, or at run time with
#   --spray "tea mosquito bug=15"
#
# Both class lists this project has produced are covered, so either model can
# drive the rover:
#   3-class model: healthy / spoiled / tea mosquito bug
#   4-class model: healthy / algal leaf / brown blight / tea mosquito bug
SPRAY_SECONDS = {
    "algal leaf": 10,         # stop1
    "brown blight": 15,       # stop2
    "tea mosquito bug": 20,   # stop3
    "spoiled": 10,            # the 3-class model's merged disease
}
DEFAULT_SPRAY_SECONDS = 10      # a disease not named above
HEALTHY = "healthy"             # the one class that never triggers a spray

# ------------------------------------------------------------ trigger policy
# A single frame is not enough to wet a leaf over. The confidence floor is the
# one measured for the live camera (see web/index.html); the frame count stops
# a flicker as the camera passes over a leaf from spraying the ground.
MIN_CONFIDENCE = 0.75
CONFIRM_FRAMES = 3              # consecutive frames agreeing on the same disease
COOLDOWN_S = 20.0               # after a spray, ignore detections for this long

# -------------------------------------------------------------------- geo tag
# The rover carries no GPS. Until it does, every saved detection gets a random
# point inside a circle around FIELD_CENTER, just so the field map has
# something real to plot instead of nothing. Override with --field-center and
# --field-radius; swapping this for a real GPS reading only means changing
# random_point_near()'s one call site in Brain.on_frame.
FIELD_CENTER = (10.0889, 77.0595)   # a sample tea-estate location (Munnar, India)
FIELD_RADIUS_M = 60.0
_M_PER_DEG_LAT = 111_320.0


def random_point_near(center, radius_m):
    """A uniformly random (lat, lon) inside a circle of radius_m metres."""
    lat0, lon0 = center
    r = radius_m * math.sqrt(random.random())
    theta = random.random() * 2 * math.pi
    north_m, east_m = r * math.sin(theta), r * math.cos(theta)
    dlat = north_m / _M_PER_DEG_LAT
    m_per_deg_lon = _M_PER_DEG_LAT * math.cos(math.radians(lat0))
    dlon = east_m / m_per_deg_lon if m_per_deg_lon else 0.0
    return round(lat0 + dlat, 6), round(lon0 + dlon, 6)


# ============================================================ the serial link
class Rover:
    """Talks to the ESP32. Keeps working if the board is unplugged."""

    def __init__(self, port=None, baud=115200, simulate=False, log=None):
        self.port_name = port
        self.baud = baud
        self.simulate = simulate
        self.log = log or (lambda *a, **k: None)
        self.serial = None
        self.connected = False
        self.spraying = False
        self.spray_until = 0.0
        self.last_sweeps = None     # nozzle crossings in the last cycle
        self.last_state = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._outbox = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    # -- finding the board
    @staticmethod
    def candidate_ports():
        try:
            from serial.tools import list_ports
        except ImportError:
            return []
        hints = ("cp210", "ch340", "ch910", "silicon labs", "usb-serial",
                 "usb serial", "esp32", "wch")
        ports = list(list_ports.comports())
        ranked = [p for p in ports if any(h in (p.description or "").lower() for h in hints)]
        return [p.device for p in ranked] + [p.device for p in ports if p not in ranked]

    def _open(self):
        import serial
        names = [self.port_name] if self.port_name else self.candidate_ports()
        for name in names:
            try:
                s = serial.Serial(name, self.baud, timeout=0.2)
            except Exception as e:
                self.log(f"serial: {name} would not open ({type(e).__name__})")
                continue
            time.sleep(2.0)       # the ESP32 reboots when the port opens
            s.reset_input_buffer()
            s.write(b"ping\n")
            deadline = time.time() + 3.0
            while time.time() < deadline:
                line = s.readline().decode("utf-8", "replace").strip()
                if not line:
                    continue
                self.log(f"<- {line}")
                if "PONG" in line or "READY" in line:
                    self.port_name = name
                    self.log(f"serial: rover on {name}")
                    return s
            # Nothing answered. It may still be the board with a different
            # sketch on it, so say which port was tried rather than fail mute.
            self.log(f"serial: {name} did not answer ping")
            s.close()
        return None

    # -- the thread
    def _run(self):
        if self.simulate:
            self.connected = True
            self.log("serial: simulate mode, no board needed")
            self._simulate_loop()
            return
        while not self._stop.is_set():
            if self.serial is None:
                self.serial = self._open()
                if self.serial is None:
                    self.connected = False
                    self._stop.wait(5.0)      # try again shortly
                    continue
                self.connected = True
            try:
                while not self._outbox.empty():
                    cmd = self._outbox.get_nowait()
                    self.serial.write((cmd + "\n").encode())
                    self.log(f"-> {cmd}")
                line = self.serial.readline().decode("utf-8", "replace").strip()
                if line:
                    self._on_line(line)
            except Exception as e:
                self.log(f"serial: lost the link ({type(e).__name__}: {e})")
                try:
                    self.serial.close()
                except Exception:
                    pass
                self.serial = None
                self.connected = False

    def _simulate_loop(self):
        while not self._stop.is_set():
            try:
                cmd = self._outbox.get(timeout=0.2)
            except queue.Empty:
                if self.spraying and time.time() >= self.spray_until:
                    self._on_line(f"EVT {getattr(self, '_sim_kind', 'SPRAY')}_DONE done "
                                  f"sweeps={getattr(self, '_sim_sweeps', 0)}")
                continue
            self.log(f"-> {cmd}")
            low = cmd.lower()
            if low.startswith(("spray", "sweep")) or low in ("stop1", "stop2", "stop3"):
                if self.spraying:
                    # The firmware refuses to restart a cycle that is running,
                    # so the simulator has to refuse it too.
                    self._on_line("ERR already spraying")
                    continue
                kind = "SWEEP" if low.startswith("sweep") else "SPRAY"
                ms = {"stop1": 10000, "stop2": 15000, "stop3": 20000}.get(low)
                if ms is None:
                    try:
                        ms = int(cmd.split()[1])
                    except (IndexError, ValueError):
                        ms = 10000
                self._sim_kind = kind
                # Mirror the firmware's own arithmetic so the simulated sweep
                # count matches what the board would report.
                self._sim_sweeps = max(0, int(ms / (90 * 15)))
                self._on_line(f"EVT {kind}_START {ms}")
            elif low == "abort":
                if self.spraying:
                    self._on_line(f"EVT {getattr(self, '_sim_kind', 'SPRAY')}_DONE abort "
                                  f"sweeps={getattr(self, '_sim_sweeps', 0)}")
                self._on_line("OK abort")
            else:
                self._on_line(f"OK {low}")

    def _on_line(self, line):
        self.log(f"<- {line}")
        parts = line.split()
        # SPRAY_* is a real spray, SWEEP_* is the dry nozzle test; both move the
        # servo and both stop the wheels, so they drive the same state here.
        if (line.startswith("EVT SPRAY_START") or line.startswith("EVT SWEEP_START")) \
                and len(parts) >= 3:
            try:
                ms = int(parts[2])
            except ValueError:
                ms = 0
            self.spraying = True
            self.spray_until = time.time() + ms / 1000.0
            self.last_sweeps = None
        elif line.startswith("EVT SPRAY_DONE") or line.startswith("EVT SWEEP_DONE"):
            self.spraying = False
            self.spray_until = 0.0
            # "sweeps=N" is how many times the nozzle crossed. A healthy 10 s
            # spray is about 7; 0 or 1 means the servo sat at one end.
            for p in parts:
                if p.startswith("sweeps="):
                    try:
                        self.last_sweeps = int(p.split("=", 1)[1])
                    except ValueError:
                        self.last_sweeps = None
            if self.last_sweeps is not None:
                if self.last_sweeps <= 1:
                    self.log(f"!! nozzle crossed only {self.last_sweeps} time(s) - "
                             f"the servo is not sweeping. Try: sweep 10000")
                else:
                    self.log(f"   nozzle crossed {self.last_sweeps} times")
        elif line.startswith("STATE "):
            self.last_state = dict(
                p.split("=", 1) for p in parts[1:] if "=" in p)

    # -- the public bits
    def send(self, cmd):
        """Queue one command. Returns False when there is nothing to send to."""
        if not self.connected:
            self.log(f"-- not sent, no rover connected: {cmd}")
            return False
        self._outbox.put(cmd)
        return True

    def spray(self, seconds):
        return self.send(f"spray {int(round(seconds * 1000))}")

    def status(self):
        return {
            "connected": self.connected,
            "simulate": self.simulate,
            "port": self.port_name,
            "spraying": self.spraying,
            "spray_remaining": max(0.0, round(self.spray_until - time.time(), 1)),
            "last_sweeps": self.last_sweeps,
            "state": self.last_state,
        }


# ================================================================= the store
def db_init():
    """database/ - the saved detections, one row and one JPEG each."""
    DB_DIR.mkdir(exist_ok=True)
    IMG_DIR.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                at            TEXT    NOT NULL,
                disease       TEXT    NOT NULL,
                confidence    REAL    NOT NULL,
                spray_seconds REAL    NOT NULL,
                sprayed       INTEGER NOT NULL,
                image         TEXT    NOT NULL,
                probabilities TEXT    NOT NULL,
                lat           REAL,
                lon           REAL
            )""")
        con.execute("CREATE INDEX IF NOT EXISTS detections_at ON detections(at)")
        # A database saved before lat/lon existed is missing the columns -
        # add them rather than making the old file unreadable.
        cols = {row[1] for row in con.execute("PRAGMA table_info(detections)")}
        if "lat" not in cols:
            con.execute("ALTER TABLE detections ADD COLUMN lat REAL")
        if "lon" not in cols:
            con.execute("ALTER TABLE detections ADD COLUMN lon REAL")


def db_add(disease, confidence, spray_seconds, sprayed, image_rel, probabilities,
           lat=None, lon=None):
    with sqlite3.connect(DB_PATH) as con:
        cur = con.execute(
            "INSERT INTO detections "
            "(at, disease, confidence, spray_seconds, sprayed, image, probabilities, lat, lon) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), disease, float(confidence),
             float(spray_seconds), int(bool(sprayed)), image_rel, json.dumps(probabilities),
             lat, lon))
        return cur.lastrowid


def db_update(row_id, disease=None, lat=None, lon=None, spray_seconds=None):
    """Edit one saved detection. Only the fields passed are touched."""
    fields, vals = [], []
    if disease is not None:
        fields.append("disease=?"); vals.append(disease)
    if lat is not None:
        fields.append("lat=?"); vals.append(lat)
    if lon is not None:
        fields.append("lon=?"); vals.append(lon)
    if spray_seconds is not None:
        fields.append("spray_seconds=?"); vals.append(spray_seconds)
    if not fields:
        return False
    vals.append(row_id)
    with sqlite3.connect(DB_PATH) as con:
        cur = con.execute(f"UPDATE detections SET {', '.join(fields)} WHERE id=?", vals)
        return cur.rowcount > 0


def db_delete(row_id):
    """Remove one saved detection and its JPEG."""
    with sqlite3.connect(DB_PATH) as con:
        row = con.execute("SELECT image FROM detections WHERE id=?", (row_id,)).fetchone()
        cur = con.execute("DELETE FROM detections WHERE id=?", (row_id,))
    if row and row[0]:
        try:
            (ROOT / row[0]).unlink(missing_ok=True)
        except Exception:
            pass
    return cur.rowcount > 0


def db_clear():
    """Remove every saved detection and every saved photo. Returns rows removed."""
    with sqlite3.connect(DB_PATH) as con:
        n = con.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
        con.execute("DELETE FROM detections")
        # Start numbering from #1 again, as on a fresh database.
        con.execute("DELETE FROM sqlite_sequence WHERE name='detections'")
    # Photos sit in one subfolder per disease: images/<disease>/<time>.jpg
    for p in IMG_DIR.rglob("*.jpg"):
        try:
            p.unlink()
        except Exception:
            pass
    for d in sorted(IMG_DIR.glob("*/"), reverse=True):
        try:
            d.rmdir()  # only succeeds if now empty
        except Exception:
            pass
    return n


def db_recent(limit=50):
    with sqlite3.connect(DB_PATH) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT * FROM detections ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["probabilities"] = json.loads(d["probabilities"])
        out.append(d)
    return out


def db_summary():
    with sqlite3.connect(DB_PATH) as con:
        rows = con.execute(
            "SELECT disease, COUNT(*) n, SUM(spray_seconds) secs FROM detections "
            "GROUP BY disease ORDER BY n DESC").fetchall()
        total = con.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
    return {"total": total,
            "by_disease": [{"disease": a, "count": b, "spray_seconds": c or 0}
                           for a, b, c in rows]}


def db_image_path(row_id):
    with sqlite3.connect(DB_PATH) as con:
        r = con.execute("SELECT image FROM detections WHERE id=?", (row_id,)).fetchone()
    if not r:
        return None
    p = (ROOT / r[0]).resolve()
    return p if ROOT in p.parents and p.is_file() else None


# ============================================================== the classifier
class Brain:
    """The model, plus the rule that turns a run of frames into one spray."""

    def __init__(self, model_path, device=None, rover=None, spray_seconds=None,
                 min_confidence=MIN_CONFIDENCE, confirm_frames=CONFIRM_FRAMES,
                 cooldown=COOLDOWN_S, armed=True, log=None,
                 field_center=FIELD_CENTER, field_radius=FIELD_RADIUS_M):
        from predict import load
        self.model, self.size, self.classes, self.device = load(model_path, device)
        self.lock = threading.Lock()
        self.rover = rover
        self.spray_seconds = spray_seconds or dict(SPRAY_SECONDS)
        self.min_confidence = min_confidence
        self.confirm_frames = confirm_frames
        self.cooldown = cooldown
        self.armed = armed
        self.field_center = field_center
        self.field_radius = field_radius
        self.log = log or (lambda *a, **k: None)
        self.streak_class = None
        self.streak = 0
        self.last_spray_at = 0.0
        self.diseases = [c for c in self.classes if c != HEALTHY]

    def seconds_for(self, disease):
        return float(self.spray_seconds.get(disease, DEFAULT_SPRAY_SECONDS))

    def classify(self, data: bytes):
        import torch
        import torch.nn.functional as F
        from common import photo_to_input, to_tensor

        img = Image.open(io.BytesIO(data))
        x = to_tensor(photo_to_input(img, self.size))[None].to(self.device)
        with self.lock, torch.no_grad():
            views = [x, x.flip(3), x.flip(2), x.flip(2).flip(3)]
            prob = torch.stack([F.softmax(self.model(v).float(), 1)[0]
                                for v in views]).mean(0).cpu()
        k = int(prob.argmax())
        verdict = self.classes[k]
        confidence = float(prob[k])
        probabilities = {c: round(float(prob[i]), 4) for i, c in enumerate(self.classes)}
        return img, verdict, confidence, probabilities

    def on_frame(self, data: bytes):
        img, verdict, confidence, probabilities = self.classify(data)

        result = {
            "verdict": verdict,
            "confidence": round(confidence, 4),
            "probabilities": probabilities,
            "sure": confidence >= self.min_confidence,
            "streak": 0,
            "needed": self.confirm_frames,
            "triggered": False,
            "reason": "",
        }

        sure_disease = verdict != HEALTHY and confidence >= self.min_confidence
        if sure_disease and verdict == self.streak_class:
            self.streak += 1
        elif sure_disease:
            self.streak_class, self.streak = verdict, 1
        else:
            self.streak_class, self.streak = None, 0
        result["streak"] = self.streak

        if not sure_disease:
            result["reason"] = ("healthy leaf" if verdict == HEALTHY
                                else f"below {self.min_confidence:.0%} confidence")
            return result
        if self.streak < self.confirm_frames:
            result["reason"] = f"confirming ({self.streak}/{self.confirm_frames})"
            return result

        now = time.time()
        if self.rover and self.rover.spraying:
            result["reason"] = "already spraying"
            return result
        wait = self.cooldown - (now - self.last_spray_at)
        if wait > 0:
            result["reason"] = f"cooling down ({wait:.0f}s)"
            return result
        if not self.armed:
            result["reason"] = "disarmed - not spraying"
            return result

        # Confirmed. Save it, mark a field position, then tell the rover.
        seconds = self.seconds_for(verdict)
        rel = self.save_image(img, verdict)
        lat, lon = random_point_near(self.field_center, self.field_radius)
        sprayed = bool(self.rover and self.rover.spray(seconds))
        row_id = db_add(verdict, confidence, seconds, sprayed, rel, probabilities, lat, lon)

        self.last_spray_at = now
        self.streak_class, self.streak = None, 0

        result.update(triggered=True, spray_seconds=seconds, sprayed=sprayed,
                      detection_id=row_id, lat=lat, lon=lon,
                      reason=(f"spraying {seconds:g}s" if sprayed
                              else "saved, but no rover connected"))
        self.log(f"** {verdict.upper()} {confidence:.1%} -> "
                 f"{'spray ' + format(seconds, 'g') + 's' if sprayed else 'saved only'} "
                 f"(database id {row_id})")
        return result

    def save_image(self, img: Image.Image, disease: str):
        folder = IMG_DIR / disease.replace(" ", "_")
        folder.mkdir(parents=True, exist_ok=True)
        name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3] + ".jpg"
        path = folder / name
        img.convert("RGB").save(path, "JPEG", quality=90)
        return path.relative_to(ROOT).as_posix()


# ================================================================ the web bit
EVENTS = []
EVENTS_LOCK = threading.Lock()


def log_event(text):
    stamp = datetime.now().strftime("%H:%M:%S")
    with EVENTS_LOCK:
        EVENTS.append({"n": len(EVENTS) + 1, "at": stamp, "text": text})
        del EVENTS[:-400]
    print(f"  [{stamp}] {text}", flush=True)


BRAIN = {"ready": threading.Event(), "error": None, "obj": None}


def load_brain(**kw):
    try:
        BRAIN["obj"] = Brain(**kw)
        b = BRAIN["obj"]
        log_event(f"model ready on {b.device}: {', '.join(b.classes)}")
        for d in b.diseases:
            log_event(f"   {d} -> spray {b.seconds_for(d):g}s")
    except Exception as e:
        BRAIN["error"] = f"{type(e).__name__}: {e}"
        log_event(f"model failed to load: {BRAIN['error']}")
    finally:
        BRAIN["ready"].set()


def brain():
    BRAIN["ready"].wait()
    if BRAIN["error"]:
        raise RuntimeError(BRAIN["error"])
    return BRAIN["obj"]


class Handler(BaseHTTPRequestHandler):
    server_version = "TeaRoverBridge/1.0"
    rover = None

    def log_message(self, fmt, *args):
        pass          # the frame POSTs would bury everything else

    def send(self, code, body, ctype, extra=()):
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_json(self, code, obj):
        self.send(code, json.dumps(obj), "application/json; charset=utf-8",
                  [("Cache-Control", "no-store")])

    def do_GET(self):
        u = urlparse(self.path)
        path, q = u.path, parse_qs(u.query)

        if path in ("/", "/index.html", "/rover.html"):
            if not PAGE.is_file():
                return self.send_json(500, {"error": f"missing {PAGE}"})
            return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")

        if path == "/api/status":
            out = {"rover": self.rover.status() if self.rover else {"connected": False}}
            if not BRAIN["ready"].is_set():
                out["model"] = {"state": "loading"}
            elif BRAIN["error"]:
                out["model"] = {"state": "error", "error": BRAIN["error"]}
            else:
                b = BRAIN["obj"]
                out["model"] = {
                    "state": "ready", "device": b.device, "input_size": b.size,
                    "classes": b.classes, "diseases": b.diseases,
                    "spray_seconds": {d: b.seconds_for(d) for d in b.diseases},
                    "min_confidence": b.min_confidence,
                    "confirm_frames": b.confirm_frames,
                    "cooldown": b.cooldown, "armed": b.armed,
                }
            return self.send_json(200, out)

        if path == "/api/events":
            since = int(q.get("since", ["0"])[0])
            with EVENTS_LOCK:
                return self.send_json(200, {"events": [e for e in EVENTS if e["n"] > since]})

        if path == "/api/database":
            limit = min(int(q.get("limit", ["30"])[0]), 200)
            return self.send_json(200, {"rows": db_recent(limit), "summary": db_summary()})

        if path == "/db-image":
            try:
                p = db_image_path(int(q.get("id", ["0"])[0]))
            except ValueError:
                p = None
            if not p:
                return self.send_json(404, {"error": "no such image"})
            ctype = mimetypes.guess_type(p.name)[0] or "image/jpeg"
            return self.send(200, p.read_bytes(), ctype,
                             [("Cache-Control", "public, max-age=3600")])

        return self.send_json(404, {"error": "no such page"})

    do_HEAD = do_GET

    def do_POST(self):
        route = urlparse(self.path).path
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_UPLOAD:
            return self.send_json(413, {"error": "that is too big"})
        body = self.rfile.read(length) if length else b""

        if route == "/api/classify":
            if not body:
                return self.send_json(400, {"error": "no image in the request"})
            try:
                Image.open(io.BytesIO(body)).verify()
            except Exception:
                return self.send_json(400, {"error": "not an image Pillow can read"})
            try:
                return self.send_json(200, brain().on_frame(body))
            except Exception as e:
                return self.send_json(500, {"error": f"{type(e).__name__}: {e}"})

        if route == "/api/command":
            try:
                cmd = (json.loads(body or b"{}").get("cmd") or "").strip()
            except json.JSONDecodeError:
                return self.send_json(400, {"error": "body must be JSON"})
            allowed = {"start", "reverse", "stop", "abort", "status", "ping",
                       "stop1", "stop2", "stop3"}
            low = cmd.lower()
            ok_shape = (low in allowed or low.startswith("speed")
                        or low.startswith("spray") or low.startswith("sweep"))
            if not ok_shape:
                return self.send_json(400, {"error": f"command not allowed: {cmd}"})
            if not self.rover:
                return self.send_json(503, {"error": "no rover"})
            return self.send_json(200, {"sent": self.rover.send(cmd), "cmd": cmd})

        if route == "/api/arm":
            try:
                want = bool(json.loads(body or b"{}").get("armed", True))
            except json.JSONDecodeError:
                return self.send_json(400, {"error": "body must be JSON"})
            b = brain()
            b.armed = want
            log_event(f"spraying {'armed' if want else 'disarmed'}")
            return self.send_json(200, {"armed": b.armed})

        return self.send_json(404, {"error": "no such endpoint"})

    def do_PUT(self):
        """Edit a saved detection - its disease label and/or its marked position."""
        route = urlparse(self.path).path
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""

        if route == "/api/database":
            try:
                payload = json.loads(body or b"{}")
            except json.JSONDecodeError:
                return self.send_json(400, {"error": "body must be JSON"})
            try:
                row_id = int(payload.get("id", 0))
            except (TypeError, ValueError):
                return self.send_json(400, {"error": "id must be a number"})
            if not row_id:
                return self.send_json(400, {"error": "missing id"})

            disease = payload.get("disease")
            if disease is not None:
                disease = str(disease).strip().lower()
                if not disease:
                    return self.send_json(400, {"error": "disease cannot be empty"})

            lat, lon = payload.get("lat"), payload.get("lon")
            try:
                lat = float(lat) if lat is not None else None
                lon = float(lon) if lon is not None else None
            except (TypeError, ValueError):
                return self.send_json(400, {"error": "lat/lon must be numbers"})

            # Changing the disease changes how long it would spray, so the
            # record's spray_seconds moves with it - otherwise the database
            # would quietly disagree with the spray plan it is shown next to.
            spray_seconds = None
            if disease is not None:
                try:
                    spray_seconds = brain().seconds_for(disease)
                except Exception:
                    spray_seconds = None

            ok = db_update(row_id, disease=disease, lat=lat, lon=lon,
                          spray_seconds=spray_seconds)
            if ok:
                log_event(f"database: edited detection #{row_id}")
                return self.send_json(200, {"updated": True, "id": row_id})
            return self.send_json(404, {"updated": False, "id": row_id,
                                        "error": "no such detection"})

        return self.send_json(404, {"error": "no such endpoint"})

    def do_DELETE(self):
        """Remove a saved detection and its photo."""
        u = urlparse(self.path)
        route, q = u.path, parse_qs(u.query)

        if route == "/api/database":
            if q.get("all", ["0"])[0] == "1":
                n = db_clear()
                log_event(f"database: cleared all ({n} detection{'s' if n != 1 else ''})")
                return self.send_json(200, {"cleared": n})
            try:
                row_id = int(q.get("id", ["0"])[0])
            except ValueError:
                return self.send_json(400, {"error": "id must be a number"})
            if not row_id:
                return self.send_json(400, {"error": "missing id"})
            ok = db_delete(row_id)
            if ok:
                log_event(f"database: deleted detection #{row_id}")
                return self.send_json(200, {"deleted": True, "id": row_id})
            return self.send_json(404, {"deleted": False, "id": row_id,
                                        "error": "no such detection"})

        return self.send_json(404, {"error": "no such endpoint"})


# ===================================================================== main
def parse_spray(text):
    """--spray "algal leaf=12,brown blight=20" """
    out = dict(SPRAY_SECONDS)
    for piece in text.split(","):
        piece = piece.strip()
        if not piece:
            continue
        if "=" not in piece:
            raise SystemExit(f"--spray: expected name=seconds, got {piece!r}")
        name, _, secs = piece.partition("=")
        try:
            out[name.strip().lower()] = float(secs)
        except ValueError:
            raise SystemExit(f"--spray: {secs!r} is not a number")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(ROOT / "models" / "tea_leaf_classifier.pt"))
    ap.add_argument("--device", choices=["cuda", "cpu"])
    ap.add_argument("--port", help="serial port, e.g. COM5. Searched for if omitted.")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--simulate", action="store_true",
                    help="pretend there is a rover, for testing the page alone")
    ap.add_argument("--spray", help='per-disease seconds, e.g. "algal leaf=12,brown blight=20"')
    ap.add_argument("--min-confidence", type=float, default=MIN_CONFIDENCE)
    ap.add_argument("--confirm-frames", type=int, default=CONFIRM_FRAMES)
    ap.add_argument("--cooldown", type=float, default=COOLDOWN_S)
    ap.add_argument("--disarmed", action="store_true",
                    help="detect and save, but do not spray until armed on the page")
    ap.add_argument("--field-center", default="%s,%s" % FIELD_CENTER,
                    help="lat,lon the saved pins scatter around - there is no GPS on "
                         "the rover yet, so this stands in for one until there is "
                         "(default: a sample tea-estate location)")
    ap.add_argument("--field-radius", type=float, default=FIELD_RADIUS_M,
                    help="metres of scatter radius around --field-center (default 60)")
    ap.add_argument("--http-port", type=int, default=8001)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    try:
        f_lat, f_lon = (float(x) for x in args.field_center.split(","))
    except ValueError:
        raise SystemExit(f"--field-center: expected 'lat,lon', got {args.field_center!r}")

    if not PAGE.is_file():
        raise SystemExit(f"Missing {PAGE}")

    db_init()
    log_event(f"database at {DB_PATH}")

    rover = Rover(port=args.port, baud=args.baud, simulate=args.simulate, log=log_event)
    Handler.rover = rover

    threading.Thread(target=load_brain, kwargs=dict(
        model_path=args.model, device=args.device, rover=rover,
        spray_seconds=parse_spray(args.spray) if args.spray else None,
        min_confidence=args.min_confidence, confirm_frames=args.confirm_frames,
        cooldown=args.cooldown, armed=not args.disarmed, log=log_event,
        field_center=(f_lat, f_lon), field_radius=args.field_radius), daemon=True).start()

    httpd = ThreadingHTTPServer(("127.0.0.1", args.http_port), Handler)
    url = f"http://127.0.0.1:{args.http_port}"
    print(f"\nTea rover bridge on {url}")
    print("  the page opens now; the model loads in the background")
    print("  Ctrl+C to stop\n")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping. Pump off, wheels stopped.")
        rover.send("abort")
        time.sleep(0.4)


if __name__ == "__main__":
    main()
