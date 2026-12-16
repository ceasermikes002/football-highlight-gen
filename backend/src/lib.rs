mod commands;
mod db;
mod models;
mod worker;

use std::sync::Arc;

use tauri::Manager;

use crate::commands::AppState;
use crate::db::Database;
use crate::worker::{ActiveChild, WorkerPaths};

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let data_dir = app
                .path()
                .app_data_dir()
                .map_err(|e| format!("resolve app_data_dir: {e}"))?;
            let db_path = data_dir.join("app.db");
            let db = Database::open(&db_path)?;
            let paths = WorkerPaths::discover(data_dir);

            app.manage(AppState {
                db: Arc::new(db),
                paths,
                active_child: Arc::new(ActiveChild::default()),
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_app_settings,
            commands::get_recent_logs,
            commands::clear_logs,
            commands::open_logs_folder,
            commands::save_gemini_api_key,
            commands::list_matches,
            commands::import_match,
            commands::delete_match,
            commands::list_players,
            commands::create_player,
            commands::list_enroll_clicks,
            commands::add_enroll_click,
            commands::update_segment_range,
            commands::delete_enroll_click,
            commands::detect_players_at_frame,
            commands::cancel_active_job,
            commands::start_index_match,
            commands::start_match_player,
            commands::start_classify_windows,
            commands::list_highlight_windows,
            commands::update_window_trim,
            commands::start_export_reel,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Touchline desktop application");
}
