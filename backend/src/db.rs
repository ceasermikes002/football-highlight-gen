use std::path::Path;
use std::sync::Mutex;

use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension};
use uuid::Uuid;

use crate::models::{AddEnrollClickInput, EnrollClick, HighlightWindow, MatchRecord, PlayerProfile};

/// Thread-safe SQLite store backing the desktop library, player selections, and highlights.
pub struct Database {
    conn: Mutex<Connection>,
}

impl Database {
    /// Open (or create) the SQLite database at ``path`` and ensure all tables exist.
    pub fn open(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create db dir: {e}"))?;
        }
        let conn = Connection::open(path).map_err(|e| format!("open sqlite db: {e}"))?;
        let db = Self {
            conn: Mutex::new(conn),
        };
        db.init_schema()?;
        Ok(db)
    }

    #[cfg(test)]
    pub fn open_in_memory() -> Result<Self, String> {
        let conn = Connection::open_in_memory().map_err(|e| format!("open mem db: {e}"))?;
        let db = Self {
            conn: Mutex::new(conn),
        };
        db.init_schema()?;
        Ok(db)
    }

    fn init_schema(&self) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        conn.execute_batch(
            "
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS matches (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                video_path TEXT NOT NULL,
                duration_sec REAL NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                fps REAL NOT NULL,
                index_status TEXT NOT NULL DEFAULT 'not_indexed',
                cache_path TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS players (
                id TEXT PRIMARY KEY,
                match_id TEXT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
                label TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS enroll_clicks (
                id TEXT PRIMARY KEY,
                player_id TEXT NOT NULL REFERENCES players(id) ON DELETE CASCADE,
                segment_id TEXT NOT NULL,
                segment_start_sec REAL NOT NULL,
                segment_end_sec REAL NOT NULL,
                timestamp_sec REAL NOT NULL,
                x1 INTEGER NOT NULL,
                y1 INTEGER NOT NULL,
                x2 INTEGER NOT NULL,
                y2 INTEGER NOT NULL,
                is_positive INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS highlight_windows (
                id TEXT PRIMARY KEY,
                player_id TEXT NOT NULL REFERENCES players(id) ON DELETE CASCADE,
                window_index INTEGER NOT NULL,
                segment_id TEXT NOT NULL DEFAULT 'kit_1',
                start_sec REAL NOT NULL,
                end_sec REAL NOT NULL,
                peak_sec REAL NOT NULL,
                involvement_frames INTEGER NOT NULL,
                target_score REAL NOT NULL,
                action TEXT NOT NULL DEFAULT 'unclassified',
                secondary_actions_json TEXT NOT NULL DEFAULT '[]',
                is_highlight INTEGER NOT NULL DEFAULT 0,
                needs_review INTEGER NOT NULL DEFAULT 0,
                confidence REAL NOT NULL DEFAULT 0.0,
                summary TEXT NOT NULL DEFAULT '',
                clip_path TEXT,
                user_kept INTEGER NOT NULL DEFAULT 1
            );

            CREATE TABLE IF NOT EXISTS app_kv (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            ",
        )
        .map_err(|e| format!("init schema: {e}"))?;
        Ok(())
    }

    pub fn get_kv(&self, key: &str) -> Result<Option<String>, String> {
        let conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        conn.query_row("SELECT value FROM app_kv WHERE key = ?1", params![key], |r| r.get(0))
            .optional()
            .map_err(|e| format!("get_kv: {e}"))
    }

    pub fn set_kv(&self, key: &str, value: &str) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        conn.execute(
            "INSERT INTO app_kv (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )
        .map_err(|e| format!("set_kv: {e}"))?;
        Ok(())
    }

    pub fn insert_match(
        &self,
        title: &str,
        video_path: &str,
        duration_sec: f64,
        width: i32,
        height: i32,
        fps: f64,
    ) -> Result<MatchRecord, String> {
        let record = MatchRecord {
            id: Uuid::new_v4().to_string(),
            title: title.to_string(),
            video_path: video_path.to_string(),
            duration_sec,
            width,
            height,
            fps,
            index_status: "not_indexed".to_string(),
            cache_path: None,
            created_at: Utc::now().to_rfc3339(),
        };
        let conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        conn.execute(
            "INSERT INTO matches (id, title, video_path, duration_sec, width, height, fps, index_status, cache_path, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                record.id,
                record.title,
                record.video_path,
                record.duration_sec,
                record.width,
                record.height,
                record.fps,
                record.index_status,
                record.cache_path,
                record.created_at
            ],
        )
        .map_err(|e| format!("insert_match: {e}"))?;
        Ok(record)
    }

    pub fn list_matches(&self) -> Result<Vec<MatchRecord>, String> {
        let conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        let mut stmt = conn
            .prepare(
                "SELECT id, title, video_path, duration_sec, width, height, fps, index_status, cache_path, created_at
                 FROM matches ORDER BY created_at DESC",
            )
            .map_err(|e| format!("list_matches prepare: {e}"))?;
        let rows = stmt
            .query_map([], |r| {
                Ok(MatchRecord {
                    id: r.get(0)?,
                    title: r.get(1)?,
                    video_path: r.get(2)?,
                    duration_sec: r.get(3)?,
                    width: r.get(4)?,
                    height: r.get(5)?,
                    fps: r.get(6)?,
                    index_status: r.get(7)?,
                    cache_path: r.get(8)?,
                    created_at: r.get(9)?,
                })
            })
            .map_err(|e| format!("list_matches query: {e}"))?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("list_matches collect: {e}"))
    }

    pub fn get_match(&self, match_id: &str) -> Result<MatchRecord, String> {
        let conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        conn.query_row(
            "SELECT id, title, video_path, duration_sec, width, height, fps, index_status, cache_path, created_at
             FROM matches WHERE id = ?1",
            params![match_id],
            |r| {
                Ok(MatchRecord {
                    id: r.get(0)?,
                    title: r.get(1)?,
                    video_path: r.get(2)?,
                    duration_sec: r.get(3)?,
                    width: r.get(4)?,
                    height: r.get(5)?,
                    fps: r.get(6)?,
                    index_status: r.get(7)?,
                    cache_path: r.get(8)?,
                    created_at: r.get(9)?,
                })
            },
        )
        .map_err(|e| format!("get_match({match_id}): {e}"))
    }

    pub fn update_match_index(
        &self,
        match_id: &str,
        status: &str,
        cache_path: Option<&str>,
    ) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        conn.execute(
            "UPDATE matches SET index_status = ?1, cache_path = COALESCE(?2, cache_path) WHERE id = ?3",
            params![status, cache_path, match_id],
        )
        .map_err(|e| format!("update_match_index: {e}"))?;
        Ok(())
    }

    pub fn delete_match(&self, match_id: &str) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        conn.execute("DELETE FROM matches WHERE id = ?1", params![match_id])
            .map_err(|e| format!("delete_match: {e}"))?;
        Ok(())
    }

    pub fn list_players(&self, match_id: &str) -> Result<Vec<PlayerProfile>, String> {
        let conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        let mut stmt = conn
            .prepare("SELECT id, match_id, label, created_at FROM players WHERE match_id = ?1 ORDER BY created_at ASC")
            .map_err(|e| format!("list_players prepare: {e}"))?;
        let rows = stmt
            .query_map(params![match_id], |r| {
                Ok(PlayerProfile {
                    id: r.get(0)?,
                    match_id: r.get(1)?,
                    label: r.get(2)?,
                    created_at: r.get(3)?,
                })
            })
            .map_err(|e| format!("list_players query: {e}"))?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("list_players collect: {e}"))
    }

    pub fn get_player(&self, player_id: &str) -> Result<PlayerProfile, String> {
        let conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        conn.query_row(
            "SELECT id, match_id, label, created_at FROM players WHERE id = ?1",
            params![player_id],
            |r| {
                Ok(PlayerProfile {
                    id: r.get(0)?,
                    match_id: r.get(1)?,
                    label: r.get(2)?,
                    created_at: r.get(3)?,
                })
            },
        )
        .map_err(|e| format!("get_player({player_id}): {e}"))
    }

    pub fn create_player(&self, match_id: &str, label: &str) -> Result<PlayerProfile, String> {
        let player = PlayerProfile {
            id: Uuid::new_v4().to_string(),
            match_id: match_id.to_string(),
            label: label.to_string(),
            created_at: Utc::now().to_rfc3339(),
        };
        let conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        conn.execute(
            "INSERT INTO players (id, match_id, label, created_at) VALUES (?1, ?2, ?3, ?4)",
            params![player.id, player.match_id, player.label, player.created_at],
        )
        .map_err(|e| format!("create_player: {e}"))?;
        Ok(player)
    }

    pub fn list_enroll_clicks(&self, player_id: &str) -> Result<Vec<EnrollClick>, String> {
        let conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        let mut stmt = conn
            .prepare(
                "SELECT id, player_id, segment_id, segment_start_sec, segment_end_sec, timestamp_sec, x1, y1, x2, y2, is_positive
                 FROM enroll_clicks WHERE player_id = ?1 ORDER BY segment_start_sec ASC, timestamp_sec ASC",
            )
            .map_err(|e| format!("list_enroll_clicks prepare: {e}"))?;
        let rows = stmt
            .query_map(params![player_id], |r| {
                let is_pos_int: i32 = r.get(10)?;
                Ok(EnrollClick {
                    id: r.get(0)?,
                    player_id: r.get(1)?,
                    segment_id: r.get(2)?,
                    segment_start_sec: r.get(3)?,
                    segment_end_sec: r.get(4)?,
                    timestamp_sec: r.get(5)?,
                    x1: r.get(6)?,
                    y1: r.get(7)?,
                    x2: r.get(8)?,
                    y2: r.get(9)?,
                    is_positive: is_pos_int != 0,
                })
            })
            .map_err(|e| format!("list_enroll_clicks query: {e}"))?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("list_enroll_clicks collect: {e}"))
    }

    pub fn add_enroll_click(&self, input: AddEnrollClickInput) -> Result<EnrollClick, String> {
        let click = EnrollClick {
            id: Uuid::new_v4().to_string(),
            player_id: input.player_id,
            segment_id: input.segment_id,
            segment_start_sec: input.segment_start_sec,
            segment_end_sec: input.segment_end_sec,
            timestamp_sec: input.timestamp_sec,
            x1: input.x1,
            y1: input.y1,
            x2: input.x2,
            y2: input.y2,
            is_positive: input.is_positive,
        };
        let conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        conn.execute(
            "INSERT INTO enroll_clicks (id, player_id, segment_id, segment_start_sec, segment_end_sec, timestamp_sec, x1, y1, x2, y2, is_positive)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                click.id,
                click.player_id,
                click.segment_id,
                click.segment_start_sec,
                click.segment_end_sec,
                click.timestamp_sec,
                click.x1,
                click.y1,
                click.x2,
                click.y2,
                if click.is_positive { 1 } else { 0 }
            ],
        )
        .map_err(|e| format!("add_enroll_click: {e}"))?;
        Ok(click)
    }

    pub fn update_segment_range(
        &self,
        player_id: &str,
        segment_id: &str,
        start_sec: f64,
        end_sec: f64,
    ) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        conn.execute(
            "UPDATE enroll_clicks SET segment_start_sec = ?1, segment_end_sec = ?2
             WHERE player_id = ?3 AND segment_id = ?4",
            params![start_sec, end_sec, player_id, segment_id],
        )
        .map_err(|e| format!("update_segment_range: {e}"))?;
        Ok(())
    }

    pub fn delete_enroll_click(&self, click_id: &str) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        conn.execute("DELETE FROM enroll_clicks WHERE id = ?1", params![click_id])
            .map_err(|e| format!("delete_enroll_click: {e}"))?;
        Ok(())
    }

    pub fn replace_highlight_windows(
        &self,
        player_id: &str,
        windows: &[HighlightWindow],
    ) -> Result<(), String> {
        let mut conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        let tx = conn.transaction().map_err(|e| format!("tx begin: {e}"))?;
        tx.execute("DELETE FROM highlight_windows WHERE player_id = ?1", params![player_id])
            .map_err(|e| format!("clear windows: {e}"))?;
        for w in windows {
            let sec_json = serde_json::to_string(&w.secondary_actions).unwrap_or_else(|_| "[]".to_string());
            tx.execute(
                "INSERT INTO highlight_windows
                 (id, player_id, window_index, segment_id, start_sec, end_sec, peak_sec, involvement_frames,
                  target_score, action, secondary_actions_json, is_highlight, needs_review, confidence, summary, clip_path, user_kept)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)",
                params![
                    w.id,
                    w.player_id,
                    w.window_index,
                    w.segment_id,
                    w.start_sec,
                    w.end_sec,
                    w.peak_sec,
                    w.involvement_frames,
                    w.target_score,
                    w.action,
                    sec_json,
                    if w.is_highlight { 1 } else { 0 },
                    if w.needs_review { 1 } else { 0 },
                    w.confidence,
                    w.summary,
                    w.clip_path,
                    if w.user_kept { 1 } else { 0 }
                ],
            )
            .map_err(|e| format!("insert window: {e}"))?;
        }
        tx.commit().map_err(|e| format!("tx commit: {e}"))?;
        Ok(())
    }

    pub fn list_highlight_windows(&self, player_id: &str) -> Result<Vec<HighlightWindow>, String> {
        let conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        let mut stmt = conn
            .prepare(
                "SELECT id, player_id, window_index, segment_id, start_sec, end_sec, peak_sec,
                        involvement_frames, target_score, action, secondary_actions_json,
                        is_highlight, needs_review, confidence, summary, clip_path, user_kept
                 FROM highlight_windows WHERE player_id = ?1 ORDER BY start_sec ASC",
            )
            .map_err(|e| format!("list_highlight_windows prepare: {e}"))?;
        let rows = stmt
            .query_map(params![player_id], Self::row_to_window)
            .map_err(|e| format!("list_highlight_windows query: {e}"))?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("list_highlight_windows collect: {e}"))
    }

    pub fn update_window_classification(
        &self,
        player_id: &str,
        window_index: i32,
        action: &str,
        secondary_actions: &[String],
        is_highlight: bool,
        needs_review: bool,
        confidence: f64,
        summary: &str,
    ) -> Result<Option<HighlightWindow>, String> {
        let conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        let sec_json = serde_json::to_string(secondary_actions).unwrap_or_else(|_| "[]".to_string());
        conn.execute(
            "UPDATE highlight_windows
             SET action = ?1, secondary_actions_json = ?2, is_highlight = ?3,
                 needs_review = ?4, confidence = ?5, summary = ?6
             WHERE player_id = ?7 AND window_index = ?8",
            params![
                action,
                sec_json,
                if is_highlight { 1 } else { 0 },
                if needs_review { 1 } else { 0 },
                confidence,
                summary,
                player_id,
                window_index
            ],
        )
        .map_err(|e| format!("update_window_classification: {e}"))?;

        conn.query_row(
            "SELECT id, player_id, window_index, segment_id, start_sec, end_sec, peak_sec,
                    involvement_frames, target_score, action, secondary_actions_json,
                    is_highlight, needs_review, confidence, summary, clip_path, user_kept
             FROM highlight_windows WHERE player_id = ?1 AND window_index = ?2",
            params![player_id, window_index],
            Self::row_to_window,
        )
        .optional()
        .map_err(|e| format!("fetch classified window: {e}"))
    }

    pub fn update_window_trim(
        &self,
        window_id: &str,
        start_sec: f64,
        end_sec: f64,
        user_kept: bool,
    ) -> Result<HighlightWindow, String> {
        let conn = self.conn.lock().map_err(|e| format!("db lock: {e}"))?;
        conn.execute(
            "UPDATE highlight_windows SET start_sec = ?1, end_sec = ?2, user_kept = ?3 WHERE id = ?4",
            params![start_sec, end_sec, if user_kept { 1 } else { 0 }, window_id],
        )
        .map_err(|e| format!("update_window_trim: {e}"))?;

        conn.query_row(
            "SELECT id, player_id, window_index, segment_id, start_sec, end_sec, peak_sec,
                    involvement_frames, target_score, action, secondary_actions_json,
                    is_highlight, needs_review, confidence, summary, clip_path, user_kept
             FROM highlight_windows WHERE id = ?1",
            params![window_id],
            Self::row_to_window,
        )
        .map_err(|e| format!("fetch trimmed window: {e}"))
    }

    fn row_to_window(r: &rusqlite::Row<'_>) -> rusqlite::Result<HighlightWindow> {
        let sec_raw: String = r.get(10)?;
        let secondary_actions: Vec<String> = serde_json::from_str(&sec_raw).unwrap_or_default();
        Ok(HighlightWindow {
            id: r.get(0)?,
            player_id: r.get(1)?,
            window_index: r.get(2)?,
            segment_id: r.get(3)?,
            start_sec: r.get(4)?,
            end_sec: r.get(5)?,
            peak_sec: r.get(6)?,
            involvement_frames: r.get(7)?,
            target_score: r.get(8)?,
            action: r.get(9)?,
            secondary_actions,
            is_highlight: r.get::<_, i32>(11)? != 0,
            needs_review: r.get::<_, i32>(12)? != 0,
            confidence: r.get(13)?,
            summary: r.get(14)?,
            clip_path: r.get(15)?,
            user_kept: r.get::<_, i32>(16)? != 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn match_player_click_window_cascade_lifecycle() {
        let db = Database::open_in_memory().expect("open mem db");
        let m = db
            .insert_match("Saturday 5-a-side", "/tmp/sat.MOV", 2148.9, 1920, 1080, 30.0)
            .expect("insert match");
        assert_eq!(db.list_matches().unwrap().len(), 1);

        let p = db.create_player(&m.id, "Me").expect("create player");
        let c = db
            .add_enroll_click(AddEnrollClickInput {
                player_id: p.id.clone(),
                segment_id: "kit_1".into(),
                segment_start_sec: 0.0,
                segment_end_sec: 1100.0,
                timestamp_sec: 308.0,
                x1: 1086,
                y1: 467,
                x2: 1135,
                y2: 572,
                is_positive: true,
            })
            .expect("add click");
        assert_eq!(db.list_enroll_clicks(&p.id).unwrap().len(), 1);
        assert!(c.is_positive);

        let win = HighlightWindow {
            id: Uuid::new_v4().to_string(),
            player_id: p.id.clone(),
            window_index: 1,
            segment_id: "kit_1".into(),
            start_sec: 39.4,
            end_sec: 54.4,
            peak_sec: 46.2,
            involvement_frames: 57,
            target_score: 0.895,
            action: "unclassified".into(),
            secondary_actions: vec![],
            is_highlight: false,
            needs_review: false,
            confidence: 0.0,
            summary: String::new(),
            clip_path: Some("/tmp/window_01.mp4".into()),
            user_kept: true,
        };
        db.replace_highlight_windows(&p.id, &[win.clone()]).expect("insert windows");
        let updated = db
            .update_window_classification(
                &p.id,
                1,
                "pass",
                &[],
                true,
                false,
                0.95,
                "Target controls and passes to teammate.",
            )
            .expect("classify")
            .expect("window exists");
        assert_eq!(updated.action, "pass");
        assert!(updated.is_highlight);

        db.delete_match(&m.id).expect("delete match");
        assert!(db.list_matches().unwrap().is_empty());
        assert!(db.list_players(&m.id).unwrap().is_empty());
        assert!(db.list_enroll_clicks(&p.id).unwrap().is_empty());
        assert!(db.list_highlight_windows(&p.id).unwrap().is_empty());
    }
}
