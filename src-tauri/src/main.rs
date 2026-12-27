// Prevents additional console window on Windows in release
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod ml_backend;
mod command_ext;
mod database;
mod db_commands;
mod auth;
mod device_login;
#[cfg(test)]
mod test_server;
mod api_config;
mod user_manager;
mod model_manager;
mod dataset_manager;
mod dataset_fetch;
mod training_manager;
mod dev_trainer;
mod version_manager;
mod init_versions;
mod analysis_manager;
mod test_manager;
mod plugin_commands;
mod setup_check;
mod power_manager;
mod model_host;
mod synapse_service;
mod custom_nodes;
mod hosting_manager;
mod hosting_desktop;
mod hosting_api;
mod applications;
mod hotkey_tap;
mod laboratory_manager;
mod studio_manager;
mod augment;
mod yolo_export;
mod python_env;
mod secret_store;
mod ai_proxy;
mod mcp;
mod team_sync;
mod app_menu;
mod app_link;

use std::fs;
use std::sync::{Arc, Mutex};
use database::{Database, get_database_path};
use tauri::{Manager, Emitter};

pub struct AppState {
    db: Mutex<Database>,
}

#[tauri::command]
fn verify_api_key(api_key: String) -> Result<bool, String> {
    if api_key.starts_with("ft_") && api_key.len() > 20 {
        Ok(true)
    } else {
        Err("Ungültiger API-Key".to_string())
    }
}

/// Alte Klartext-Ablage der Anmeldung (bis 1.6.x). Wird beim ersten Laden in
/// den Schluesselbund uebernommen und danach geloescht.
fn legacy_config_path(app_handle: &tauri::AppHandle) -> Result<std::path::PathBuf, String> {
    app_handle.path().app_config_dir()
        .map(|d| d.join("config.json"))
        .map_err(|e| format!("Konnte Config-Verzeichnis nicht finden: {}", e))
}

/// Anmeldung im Schluesselbund ablegen — nicht mehr im Klartext in config.json,
/// wo jedes Programm des Nutzers sie lesen konnte. Geraeteschluessel: ohne Passwort.
pub(crate) fn store_login(app_handle: &tauri::AppHandle, api_key: &str, password: &str) -> Result<(), String> {
    secret_store::login_store(api_key, password)?;
    // Eine noch liegende Klartext-Datei sofort entfernen
    if let Ok(p) = legacy_config_path(app_handle) {
        if p.exists() { let _ = fs::remove_file(p); }
    }
    Ok(())
}

#[tauri::command]
fn save_theme(theme: String) -> Result<(), String> {
    secret_store::login_store_theme(&theme)
}

/// Fehlertext, wenn noch nie eine Anmeldung gespeichert wurde. Das Frontend
/// unterscheidet daran "nichts da" von "gerade nicht lesbar".
const NO_CONFIG: &str = "Keine Konfiguration gefunden";

#[tauri::command]
fn load_config(app_handle: tauri::AppHandle) -> Result<String, String> {
    match secret_store::login_load() {
        Ok(Some(cfg)) => return Ok(cfg),
        Ok(None) => {}
        // Linux ohne Schluesselbund-Dienst: dort war nie etwas gespeichert,
        // also Anmeldemaske statt "Anmeldung nicht lesbar" bei jedem Start.
        Err(e) if cfg!(target_os = "linux") => eprintln!("[Login] {}", e),
        Err(e) => return Err(e),
    }
    // Umzug: alte config.json einmalig in den Schluesselbund heben
    let legacy = legacy_config_path(&app_handle)?;
    if !legacy.exists() {
        return Err(NO_CONFIG.to_string());
    }
    let raw = fs::read_to_string(&legacy)
        .map_err(|e| format!("Konnte Config nicht lesen: {}", e))?;
    // Nur loeschen, wenn der Schluesselbund sie sicher hat — sonst bliebe
    // der Nutzer nach dem Update abgemeldet.
    if secret_store::login_save(&raw).is_ok() {
        let _ = fs::remove_file(&legacy);
    }
    Ok(raw)
}

#[tauri::command]
fn get_app_data_dir(app_handle: tauri::AppHandle) -> Result<String, String> {
    app_handle.path().app_data_dir()
        .map_err(|e| format!("Konnte App-Daten-Verzeichnis nicht finden: {}", e))
        .map(|p| p.to_string_lossy().to_string())
}

#[tauri::command]
fn clear_config(app_handle: tauri::AppHandle) -> Result<(), String> {
    secret_store::set_session_api_key(None);
    let keychain = secret_store::login_clear();
    let legacy = legacy_config_path(&app_handle)?;
    if legacy.exists() {
        fs::remove_file(legacy)
            .map_err(|e| format!("Konnte Config nicht löschen: {}", e))?;
    }
    keychain
}

/// Liest die config.json eines lokalen Modell-Ordners (für Plugin-Auto-Erkennung im Frontend).
#[tauri::command]
fn read_model_config(model_path: String) -> Result<String, String> {
    let p = std::path::Path::new(&model_path);
    // diffusers-Pipelines haben statt config.json eine model_index.json; die
    // Plugin-Erkennung liest daraus _class_name (StableDiffusionPipeline ...).
    let cfg = if p.is_dir() {
        let c = p.join("config.json");
        if !c.exists() && p.join("model_index.json").exists() { p.join("model_index.json") } else { c }
    } else { p.to_path_buf() };
    if !cfg.exists() {
        return Err("config.json nicht gefunden".to_string());
    }
    fs::read_to_string(&cfg).map_err(|e| format!("Lesen: {}", e))
}

#[tauri::command]
fn force_quit_app(app_handle: tauri::AppHandle) {
    println!("[App] Force quit requested by user");
    app_handle.exit(0);
}

#[tauri::command]
fn open_path_in_finder(app_handle: tauri::AppHandle, path: String) -> Result<(), String> {
    use tauri_plugin_shell::ShellExt;
    // macOS → Finder, Windows → Explorer, Linux → xdg-open
    app_handle
        .shell()
        .open(&path, None)
        .map_err(|e| format!("open_path_in_finder: {}", e))
}

fn main() {
    // MCP-Stdio-Bruecke (Claude Desktop): VOR allem anderen abzweigen – kein Tauri,
    // keine Fenster, keine Datenbank, nichts auf stdout ausser JSON-RPC.
    let args: Vec<String> = std::env::args().collect();
    if !app_link::started_by_link(&args) {
        if mcp::stdio::requested(&args) {
            std::process::exit(mcp::stdio::run());
        }
        // Erststart ohne Oberflaeche pruefen (GitHub Actions, Support)
        if let Some(opts) = setup_check::requested(&args) {
            std::process::exit(setup_check::run(opts));
        }
    }

    #[cfg(debug_assertions)]
    {
        if let Err(e) = dotenvy::dotenv() {
            println!("ℹ️  No .env file found ({}). Using default API configuration.", e);
        } else {
            println!("✅ .env file loaded for local development");
        }
    }

    let db_path = get_database_path();
    if let Some(parent) = db_path.parent() {
        fs::create_dir_all(parent).expect("Konnte Datenbank-Verzeichnis nicht erstellen");
    }

    let db = Database::new(db_path.clone()).expect("Konnte Datenbank nicht öffnen");

    println!("[INIT] Creating version tables...");
    match db.create_version_tables() {
        Ok(_) => {
            println!("[INIT] ✅ Version tables created successfully");
            let models_dir = db_path.parent().unwrap().join("models");
            if let Err(e) = init_versions::initialize_root_versions_for_all_models(&db_path, &models_dir) {
                eprintln!("[INIT] ⚠️  Warning: Could not initialize root versions: {}", e);
            }
        },
        Err(e) => {
            eprintln!("[INIT] ❌ Failed to create version tables: {}", e);
        }
    }

    let context = tauri::generate_context!();

    let mut builder = tauri::Builder::default();
    // Vor allen anderen Plugins (siehe app_link.rs)
    if app_link::single_instance_wanted(&context.config().identifier) {
        builder = builder.plugin(app_link::single_instance());
    }

    builder
        .plugin(tauri_plugin_deep_link::init())
        .manage(AppState { db: Mutex::new(db) })
        .manage(Arc::new(Mutex::new(training_manager::TrainingState::default())))
        .manage(Arc::new(Mutex::new(test_manager::TestState::default())))
        .manage(Arc::new(Mutex::new(laboratory_manager::LabState::default())))
        .manage(std::sync::Mutex::new(power_manager::PowerState::default()))
        .manage(hosting_desktop::DesktopState::default())
        .manage(hosting_api::ApiState::default())
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .setup(|app| {
            dataset_fetch::cleanup_stale_on_start(app.handle());
            // Hosting: Einstellungen laden, Tray/Kuerzel/API anwenden, Modelle
            // mit "beim Start laden" hochfahren.
            let settings = hosting_manager::load_settings(app.handle());
            app.manage(std::sync::Arc::new(hosting_manager::HostingState::new(settings)));
            hosting_desktop::setup(app.handle());
            // MCP: lokaler Endpunkt + ggf. Fernzugriff
            mcp::setup(app.handle());
            // Hilfe → Tastenkuerzel (⌘/), damit macOS ⌘⇧7 nicht abfaengt
            app_menu::setup(app.handle());
            app_link::setup(app.handle());
            Ok(())
        })
        .plugin(tauri_plugin_os::init())
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_fs::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_process::init())
        .invoke_handler(tauri::generate_handler![
            verify_api_key,
            save_theme,
            load_config,
            read_model_config,
            get_app_data_dir,
            clear_config,
            force_quit_app,
            open_path_in_finder,
            app_link::take_login_link,
            device_login::browser_login_start,
            device_login::browser_login_reopen,
            device_login::browser_login_cancel,
            device_login::browser_login_wait,
            auth::set_diagnostics_consent,
            auth::accept_terms,
            auth::sync_support_tickets,
            auth::team_set_seat_password,
            auth::team_overview,
            team_sync::team_storage_get,
            team_sync::team_storage_set,
            team_sync::team_storage_put,
            team_sync::team_storage_resolve,
            team_sync::team_storage_remove,
            team_sync::team_request,
            dataset_fetch::hf_dataset_files,
            dataset_fetch::fetch_dataset,
            dataset_fetch::inspect_dataset,
            dataset_fetch::stage_dataset,
            dataset_fetch::discard_staged,
            dataset_fetch::preview_media,
            dataset_fetch::cancel_dataset_fetch,
            dataset_fetch::dataset_tree,
            dataset_fetch::dataset_repair,
            dataset_fetch::dataset_move,
            dataset_fetch::dataset_remove,
            dataset_manager::rescan_dataset,
            user_manager::login_user,
            user_manager::logout_user,
            user_manager::is_user_logged_in,
            model_manager::get_models_directory,
            model_manager::list_models,
            model_manager::import_local_model,
            model_manager::create_task_model,
            model_manager::delete_model,
            model_manager::rename_model,
            model_manager::set_model_plugin,
            model_manager::record_plugin_request,
            model_manager::list_plugin_requests,
            model_manager::get_model_info,
            model_manager::validate_model_directory,
            model_manager::get_directory_size,
            model_manager::search_huggingface_models,
            model_manager::get_huggingface_model_files,
            model_manager::download_huggingface_model,
            model_manager::cleanup_incomplete_download,
            dataset_manager::analyze_dataset_path,
            dataset_manager::list_datasets_for_model,
            dataset_manager::list_test_datasets_for_model,
            dataset_manager::list_all_datasets,
            dataset_manager::list_datasets,
            dataset_manager::import_local_dataset,
            dataset_manager::delete_dataset,
            dataset_manager::split_dataset,
            dataset_manager::search_huggingface_datasets,
            dataset_manager::download_huggingface_dataset,
            dataset_manager::get_dataset_filter_options,
            dataset_manager::get_dataset_files,
            dataset_manager::read_dataset_file,
            dataset_manager::read_dataset_samples_file,
            dataset_manager::preview_parquet_file,
            dataset_manager::move_dataset_files,
            dataset_manager::delete_dataset_files,
            dataset_manager::add_files_to_dataset,
            dataset_manager::split_dataset_in_half,
            dataset_manager::validate_image_label_folders,
            dataset_manager::import_structured_dataset,
            dataset_manager::get_dataset_path,
            dataset_manager::get_dataset_yaml,
            dataset_manager::save_dataset_yaml,
            training_manager::get_training_presets,
            training_manager::rate_training_config,
            training_manager::start_training,
            training_manager::stop_training,
            training_manager::list_active_trainings,
            dev_trainer::start_dev_training,
            dev_trainer::stop_dev_training,
            dev_trainer::start_dev_test,
            dev_trainer::stop_dev_test,
            dev_trainer::describe_dev_context,
            training_manager::register_synapse_training_version,
            training_manager::create_canvas_network_model,
            training_manager::update_canvas_network_model,
            training_manager::is_canvas_network_model,
            training_manager::get_canvas_network_code,
            training_manager::list_canvas_models_with_pt,
            training_manager::run_canvas_inference,
            synapse_service::synapse_check,
            synapse_service::synapse_stop,
            synapse_service::synapse_export,
            synapse_service::synapse_infer,
            synapse_service::synapse_step,
            synapse_service::synapse_describe_code,
            training_manager::get_current_training,
            training_manager::get_training_history,
            training_manager::delete_training_job,
            training_manager::check_training_requirements,
            training_manager::get_system_ram_gb,
            training_manager::get_model_ram_info,
            version_manager::list_models_with_versions,
            version_manager::list_model_versions,
            version_manager::delete_model_version,
            version_manager::rename_model_version,
            version_manager::list_models_with_version_tree,
            version_manager::get_version_path_for_ui,
            version_manager::list_version_files,
            version_manager::export_model_version,
            version_manager::upload_model_version_huggingface,
            analysis_manager::get_training_metrics,
            analysis_manager::get_version_details,
            analysis_manager::get_training_logs,
            analysis_manager::save_training_metrics,
            analysis_manager::save_training_logs,
            analysis_manager::write_analysis_export,
            analysis_manager::update_training_progress,
            analysis_manager::save_ai_analysis_report,
            analysis_manager::get_ai_analysis_report,
            analysis_manager::delete_ai_analysis_report,
            analysis_manager::get_training_full_data,
            training_manager::save_metrics_template,
            training_manager::get_metrics_templates,
            training_manager::delete_metrics_template,
            test_manager::start_test,
            test_manager::test_single_input,
            test_manager::stop_test,
            test_manager::get_current_test,
            test_manager::get_active_test_job,
            test_manager::get_test_history,
            test_manager::get_test_results_for_version,
            test_manager::export_hard_examples,
            plugin_commands::get_available_plugins,
            plugin_commands::check_dependency_status,
            plugin_commands::check_first_launch,
            plugin_commands::finish_first_launch,
            plugin_commands::is_setup_incomplete,
            plugin_commands::install_plugins,
            plugin_commands::check_task_packages,
            plugin_commands::repair_python_package,
            plugin_commands::get_broken_python_package,
            plugin_commands::get_python_info,
            plugin_commands::handle_plugin_approval,
            plugin_commands::run_preflight_check,
            plugin_commands::run_yolo_inference,
            power_manager::enable_prevent_sleep,
            power_manager::disable_prevent_sleep,
            power_manager::get_prevent_sleep_status,
            laboratory_manager::lab_load_sample,
            laboratory_manager::lab_run_inference,
            laboratory_manager::lab_save_session,
            laboratory_manager::lab_get_sessions,
            laboratory_manager::lab_delete_session,
            laboratory_manager::lab_export_corrections,
            laboratory_manager::lab_get_stats,
            laboratory_manager::lab_start_model_server,
            laboratory_manager::lab_infer_sample,
            laboratory_manager::lab_stop_model_server,
            laboratory_manager::lab_get_server_status,
            laboratory_manager::run_lab_script_sample,
            db_commands::save_canvas_model_design,
            db_commands::load_canvas_model_design,
            db_commands::delete_canvas_model_design,
            custom_nodes::list_custom_nodes,
            custom_nodes::save_custom_node,
            custom_nodes::delete_custom_node,
            custom_nodes::export_custom_node,
            custom_nodes::read_custom_node_file,
            secret_store::secret_set,
            secret_store::secret_get,
            secret_store::secret_exists,
            secret_store::secret_delete,
            hosting_manager::hosting_list,
            hosting_manager::hosting_get_settings,
            hosting_manager::hosting_save_settings,
            hosting_manager::hosting_rotate_token,
            hosting_manager::hosting_start,
            hosting_manager::hosting_stop,
            hosting_manager::hosting_remove,
            hosting_manager::hosting_update_model,
            hosting_manager::hosting_infer,
            hosting_manager::hosting_save_upload,
            hosting_manager::hosting_chat_load,
            hosting_manager::hosting_chat_save,
            hosting_manager::hosting_chat_append,
            applications::apps_list,
            applications::apps_get,
            applications::apps_save,
            applications::apps_delete,
            applications::apps_list_folder,
            applications::apps_read_text,
            applications::apps_write_text,
            applications::apps_copy_file,
            applications::apps_crop_image,
            applications::apps_ensure_hosted,
            applications::apps_export_estimate,
            applications::apps_export,
            applications::apps_api_info,
            hosting_desktop::hosting_capture_screenshot,
            hosting_desktop::hosting_open_screen_permission,
            hosting_desktop::hosting_reset_screen_permission,
            hosting_desktop::hosting_restart_app,
            hosting_desktop::hosting_show_quickchat,
            hosting_desktop::hosting_hide_quickchat,
            hosting_desktop::hosting_quickchat_resize,
            hosting_desktop::hosting_quickchat_blur,
            hosting_desktop::hosting_open_main,
            hosting_desktop::hosting_hide_main,
            hosting_desktop::hosting_set_ui_language,
            hosting_desktop::hosting_pause_shortcut,
            hosting_desktop::hosting_set_tray_badge,
            hosting_desktop::hosting_desktop_status,
            ai_proxy::ai_http_post,
            studio_manager::studio_list_projects,
            studio_manager::studio_create_project,
            studio_manager::studio_update_project,
            studio_manager::studio_delete_project,
            studio_manager::studio_inspect_folder,
            studio_manager::studio_model_classes,
            studio_manager::studio_import_folder,
            studio_manager::studio_import_video,
            studio_manager::studio_inspect_text,
            studio_manager::studio_import_text,
            studio_manager::studio_add_texts,
            studio_manager::studio_delete_samples,
            studio_manager::studio_edit_text,
            studio_manager::studio_add_image,
            studio_manager::studio_import_audio,
            studio_manager::studio_add_audio,
            studio_manager::web::studio_fetch_web,
            studio_manager::web::studio_fetch_cancel,
            studio_manager::video::studio_import_videos,
            studio_manager::video::studio_split_segment,
            studio_manager::video::studio_playable_video,
            studio_manager::studio_inspect_media,
            studio_manager::ablage::studio_sort_drop,
            studio_manager::studio_rewrite_origin,
            studio_manager::quality::studio_near_duplicates,
            augment::augment_preview,
            studio_manager::augmentieren::studio_augment,
            studio_manager::augmentieren::studio_augment_clear,
            dataset_manager::augmentieren::dataset_augment_probe,
            dataset_manager::augmentieren::dataset_augment,
            studio_manager::quality::studio_save_hashes,
            studio_manager::transfer::studio_replace_audio,
            studio_manager::transfer::studio_add_from_lab,
            studio_manager::studio_list_samples,
            studio_manager::studio_set_annotation,
            studio_manager::studio_stats,
            studio_manager::studio_suggest,
            studio_manager::studio_review,
            studio_manager::studio_export,
            mcp::mcp_register_manifest,
            mcp::mcp_tool_result,
            mcp::mcp_get_status,
            mcp::mcp_save_settings,
            mcp::mcp_rotate_token,
            mcp::mcp_connect_claude_desktop,
            mcp::mcp_claude_desktop_running,
            mcp::mcp_remote_status,
            mcp::mcp_remote_disconnect,
        ])
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                if window.label() == hosting_desktop::QUICKCHAT {
                    // Den Schnell-Chat nur ausblenden, er wird wiederverwendet.
                    let _ = window.hide();
                } else {
                    let _ = window.emit("app-close-requested", ());
                }
            }
        })
        .build(context)
        .expect("Fehler beim Starten der Tauri-Anwendung")
        .run(|app, event| {
            // macOS: Klick aufs Dock-Symbol holt das versteckte Hauptfenster zurueck.
            #[cfg(target_os = "macos")]
            if let tauri::RunEvent::Reopen { .. } = event {
                hosting_desktop::show_main(app, None);
            }
            let _ = (app, event);
        });
}
