"""
翼巡 AeroX 数据层 · SQLite
所有档案、电池、起飞评估与复盘记录落库，供「使用分析」做针对性统计。

可用环境变量覆盖库文件位置：
    DRONECARE_DB=/absolute/path/dronecare.db
云端（Streamlit Community Cloud）默认写到 data/dronecare.db，容器重建会重置，
重要数据请用页面里的「导出备份」。
"""
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
DEFAULT_PATH = Path(os.environ.get("DRONECARE_DB", DATA_DIR / "dronecare.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles(
    name TEXT PRIMARY KEY,
    model TEXT, capacity INTEGER, endurance INTEGER, cruise REAL,
    buy_year INTEGER, cycles INTEGER, hours INTEGER, last_service INTEGER,
    note TEXT DEFAULT '',
    checks TEXT DEFAULT '[]',
    custom TEXT DEFAULT '[]',
    meta TEXT DEFAULT '{}',
    created_at TEXT, updated_at TEXT
);
CREATE TABLE IF NOT EXISTS batteries(
    profile TEXT, no TEXT, cycles INTEGER, diff REAL, look TEXT,
    updated_at TEXT,
    PRIMARY KEY(profile, no)
);
CREATE TABLE IF NOT EXISTS preflights(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    profile TEXT, ts TEXT, level TEXT, mission TEXT,
    wind REAL, vis REAL, height REAL, battery INTEGER, dur INTEGER, advice TEXT
);
CREATE TABLE IF NOT EXISTS flights(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    profile TEXT, ts TEXT, segments INTEGER, anomaly_rate REAL,
    hover_share REAL, max_alt REAL, top_pattern TEXT
);
CREATE TABLE IF NOT EXISTS photo_checks(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    profile TEXT, ts TEXT, part TEXT, part_name TEXT, level TEXT, score INTEGER,
    engine TEXT, quality TEXT, summary TEXT, findings TEXT DEFAULT '[]',
    photos TEXT DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_pf_profile ON preflights(profile, ts);
CREATE INDEX IF NOT EXISTS idx_fl_profile ON flights(profile, ts);
CREATE INDEX IF NOT EXISTS idx_pc_profile ON photo_checks(profile, ts);
"""

PHOTO_DIR = DATA_DIR / "photos"

PROFILE_COLS = ["model", "capacity", "endurance", "cruise", "buy_year",
                "cycles", "hours", "last_service", "note"]


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class DB:
    def __init__(self, path=None):
        self.path = Path(path) if path else DEFAULT_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as c:
            c.executescript(SCHEMA)
            cols = {r[1] for r in c.execute("PRAGMA table_info(profiles)")}
            if "checks" not in cols:
                c.execute("ALTER TABLE profiles ADD COLUMN checks TEXT DEFAULT '[]'")
            if "custom" not in cols:
                c.execute("ALTER TABLE profiles ADD COLUMN custom TEXT DEFAULT '[]'")
            if "meta" not in cols:
                c.execute("ALTER TABLE profiles ADD COLUMN meta TEXT DEFAULT '{}'")
            c.commit()

    def _conn(self):
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    # ---------- 档案 ----------
    def load_profiles(self):
        with closing(self._conn()) as c:
            rows = c.execute("SELECT * FROM profiles ORDER BY created_at").fetchall()
            bats = c.execute("SELECT * FROM batteries ORDER BY profile, no").fetchall()
            pfs = c.execute("SELECT * FROM preflights ORDER BY id DESC").fetchall()
        out = {}
        for r in rows:
            d = {k: r[k] for k in ["name"] + PROFILE_COLS}
            d["checks"] = json.loads(r["checks"] or "[]")
            d["custom"] = json.loads(r["custom"] or "[]")
            d["meta"] = json.loads(r["meta"] or "{}")
            d["batteries"] = [dict(no=b["no"], cycles=b["cycles"], diff=b["diff"], look=b["look"])
                              for b in bats if b["profile"] == r["name"]]
            lp = next((p for p in pfs if p["profile"] == r["name"]), None)
            d["last_preflight"] = (
                dict(level=lp["level"], time=lp["ts"][5:10].replace("-", "-"),
                     mission=lp["mission"], wind=lp["wind"], vis=lp["vis"],
                     advice=lp["advice"]) if lp else None)
            out[r["name"]] = d
        return out

    def save_profile(self, p):
        with closing(self._conn()) as c:
            exist = c.execute("SELECT created_at FROM profiles WHERE name=?", (p["name"],)).fetchone()
            c.execute(
                "INSERT OR REPLACE INTO profiles(name,model,capacity,endurance,cruise,buy_year,"
                "cycles,hours,last_service,note,checks,custom,meta,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (p["name"], p["model"], p["capacity"], p["endurance"], p["cruise"],
                 p["buy_year"], p["cycles"], p["hours"], p["last_service"],
                 p.get("note", ""), json.dumps(p.get("checks") or [], ensure_ascii=False),
                 json.dumps(p.get("custom") or [], ensure_ascii=False),
                 json.dumps(p.get("meta") or {}, ensure_ascii=False),
                 exist["created_at"] if exist else _now(), _now()))
            # 电池台账以页面当前数据为准：先清掉该档案旧电池，再整体写入。
            # 否则用户删除/改名一块电池后，旧记录会在下次加载时“复活”。
            c.execute("DELETE FROM batteries WHERE profile=?", (p["name"],))
            c.executemany(
                "INSERT OR REPLACE INTO batteries(profile,no,cycles,diff,look,updated_at) "
                "VALUES(?,?,?,?,?,?)",
                [(p["name"], b["no"], b["cycles"], b["diff"], b["look"], _now())
                 for b in p.get("batteries", [])])
            c.commit()

    def rename_profile(self, old, new):
        """改名只迁移档案与记录，不能把历史评估/复盘一起删掉。"""
        with closing(self._conn()) as c:
            for t in ("batteries", "preflights", "flights", "photo_checks"):
                c.execute(f"UPDATE {t} SET profile=? WHERE profile=?", (new, old))
            c.execute("DELETE FROM profiles WHERE name=?", (old,))
            c.commit()

    def delete_profile(self, name):
        with closing(self._conn()) as c:
            for t in ("profiles", "batteries", "preflights", "flights", "photo_checks"):
                c.execute(f"DELETE FROM {t} WHERE {'name' if t == 'profiles' else 'profile'}=?",
                          (name,))
            c.commit()

    # ---------- 拍照诊断 ----------
    def add_photo_check(self, name, part, part_name, level, score, engine, quality,
                        summary, findings, photos):
        with closing(self._conn()) as c:
            cur = c.execute(
                "INSERT INTO photo_checks(profile,ts,part,part_name,level,score,engine,quality,"
                "summary,findings,photos) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (name, _now(), part, part_name, level, score, engine, quality, summary,
                 json.dumps(findings, ensure_ascii=False), json.dumps(photos, ensure_ascii=False)))
            c.commit()
            return cur.lastrowid

    def photo_checks(self, name, limit=50):
        with closing(self._conn()) as c:
            rows = c.execute("SELECT * FROM photo_checks WHERE profile=? ORDER BY id DESC LIMIT ?",
                             (name, limit)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["findings"] = json.loads(r["findings"] or "[]")
            d["photos"] = json.loads(r["photos"] or "[]")
            out.append(d)
        return out

    def delete_photo_check(self, rec_id):
        """删记录时把照片文件一起删掉，避免 data/photos 只增不减。"""
        with closing(self._conn()) as c:
            row = c.execute("SELECT photos FROM photo_checks WHERE id=?", (rec_id,)).fetchone()
            c.execute("DELETE FROM photo_checks WHERE id=?", (rec_id,))
            c.commit()
        files = json.loads(row["photos"] or "[]") if row else []
        for name in files:
            try:
                (PHOTO_DIR / name).unlink()
            except OSError:
                pass
        return len(files)

    # ---------- 记录 ----------
    def add_preflight(self, name, level, mission, wind, vis, height, battery, dur, advice):
        with closing(self._conn()) as c:
            c.execute("INSERT INTO preflights(profile,ts,level,mission,wind,vis,height,battery,dur,advice) "
                      "VALUES(?,?,?,?,?,?,?,?,?,?)",
                      (name, _now(), level, mission, wind, vis, height, battery, dur, advice))
            c.commit()

    def add_flight(self, name, segments, anomaly_rate, hover_share, max_alt, top_pattern):
        with closing(self._conn()) as c:
            c.execute("INSERT INTO flights(profile,ts,segments,anomaly_rate,hover_share,max_alt,top_pattern) "
                      "VALUES(?,?,?,?,?,?,?)",
                      (name, _now(), segments, anomaly_rate, hover_share, max_alt, top_pattern))
            c.commit()

    def records(self, name, table, limit=500):
        with closing(self._conn()) as c:
            rows = c.execute(
                f"SELECT * FROM {table} WHERE profile=? ORDER BY id DESC LIMIT ?",
                (name, limit)).fetchall()
        return [dict(r) for r in rows]

    def clear_records(self, name, table):
        assert table in ("preflights", "flights")
        with closing(self._conn()) as c:
            c.execute(f"DELETE FROM {table} WHERE profile=?", (name,))
            c.commit()

    def counts(self, name=None):
        with closing(self._conn()) as c:
            out = {}
            for t in ("profiles", "batteries", "preflights", "flights", "photo_checks"):
                col = "name" if t == "profiles" else "profile"
                if name:
                    out[t] = c.execute(f"SELECT COUNT(*) FROM {t} WHERE {col}=?", (name,)).fetchone()[0]
                else:
                    out[t] = c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        return out
