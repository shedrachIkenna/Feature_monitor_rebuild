# Database Schema 

SQLite is the database used in this project 
Implementations are defined in `backend/storage.py`. 
The path to the database file is stored in `FAETURE_MONITOR_DB` environment variable. The default path is 
`data/feature_monitor.db` which is at this repo's root regardless of whatever the working directory is 

## Tables 

**requests** holds one row per monitored model call. It includes the following columns: `created_at` in UTC format, `prompt`, `reply`, `model_name`, and optional `scenario` tag, `gen_ms` and `extract_ms` timings. `created_at` is used as the table's index 

**feature_hits** one row per top-k SAE feature of a request. It contains the following columns: `feature_id`, `activation`, `rank` (1 = strongest). Keyed by `(request_id, rank)`. `request_id` must exist and the table is indexed on `feature_id`

**alerts**: one row per drift alert: `created_at`, `kind`, optional `feature_id`, a numeric `score`, and `details` as JSON text. `save_alert` function writes to the table while `list_alerts` reads the table 

**drift_checks**: one row per detector per drift check, alert or not. includes `created_at`, `kind`, `score`, the `threshold` it was judged against, `window_size`, and the window's `first_request_id` and `last_request_id`. `save_drift_check` writes to this table while `list_drift_checks` reads the table. Its Indexed on `created_at` 

## Why hits have their own table 

The drift job asks "in how many requests did feature X appear in this particular time window?". With one row per hit and an index on `feature_id`, we can answer that question using a lookup

## Conventions 

- Timestamps are stored as fixed-width UTC strings (`2026-10-15T12:00:00.000000Z`), so comparing them as text gives the same order as comparing them as "Times" 
- Time buckets for charts are aligned to the UTC clock; SQLite rounds each `created_at` down with `strftime('%s', ...)`.
- Time windows are half-open, `[since, until)`, so back-to-back windows never count a request twice. `request_count` is the denominator used for calculating the feature frequencies 
- Retention: `delete_older_than` deletes requests (their hits cascade), drift checks and alerts created before a cutoff 