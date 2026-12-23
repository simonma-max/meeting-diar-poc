-- ============================================================
-- 全链路数据追踪 - SQLite 建表语句 (v2: job_key 主键)
-- ============================================================

-- ============================================================
-- 1. 任务表：以 job_key 为主键
--    job_key = content_hash (首次) 或 content_hash_vN (--force)
-- ============================================================
CREATE TABLE IF NOT EXISTS jobs (
    job_key             TEXT PRIMARY KEY,       -- "570fc376_meeting_moss" 或 "570fc376_meeting_moss_v1"
    audio_content_hash  TEXT NOT NULL,          -- "570fc376"
    audio_version       INTEGER NOT NULL DEFAULT 0,
    pipeline_type       TEXT NOT NULL DEFAULT 'meeting_moss',  -- pipeline 类型（meeting_moss / meeting_baseline）
    audio_path          TEXT NOT NULL,
    config_hash         TEXT NOT NULL DEFAULT '',
    config_json         TEXT,                   -- 配置快照（JSON）
    meta_input_json     TEXT,                   -- meta.yaml 内容
    status              TEXT NOT NULL DEFAULT 'pending',
                                                -- pending / running / success / failed
    created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    started_at          TIMESTAMP,
    finished_at         TIMESTAMP,
    error               TEXT
);

CREATE INDEX IF NOT EXISTS idx_jobs_content_hash ON jobs(audio_content_hash);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
-- 含 pipeline_type 的组合索引（目录分离）
CREATE INDEX IF NOT EXISTS idx_jobs_hash_type_version
    ON jobs(audio_content_hash, pipeline_type, audio_version);
-- 查询优化索引
CREATE INDEX IF NOT EXISTS idx_jobs_lookup
    ON jobs(audio_content_hash, pipeline_type, audio_version DESC);

-- ============================================================
-- 2. 阶段运行表：保留每次执行历史
--    同一 job+stage 可有多条记录（失败重试）
-- ============================================================
CREATE TABLE IF NOT EXISTS stage_runs (
    run_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_key         TEXT NOT NULL,
    stage_name      TEXT NOT NULL,
    stage_key       TEXT,                       -- 阶段内容指纹（DAG cache 变体指纹）
    status          TEXT NOT NULL,              -- running / success / failed
    input_hash      TEXT,
    output_hash     TEXT,
    started_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    finished_at     TIMESTAMP,
    duration_ms     INTEGER,
    metrics_json    TEXT,                       -- 阶段执行汇总
    error           TEXT
);

CREATE INDEX IF NOT EXISTS idx_stage_runs_lookup
    ON stage_runs(job_key, stage_name, input_hash, status);

-- ============================================================
-- 3. 产物表：以 (job_key, stage_name) 为唯一键，UPSERT
--    同 job+stage 只保留最新产物
-- ============================================================
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    job_key         TEXT NOT NULL,
    stage_name      TEXT NOT NULL,
    artifact_type   TEXT NOT NULL DEFAULT 'json',
    data_json       TEXT,                       -- JSON 产物（小数据）
    file_path       TEXT,                       -- 文件产物路径（大数据）
    compression     TEXT DEFAULT 'none',        -- none / gzip
    size_bytes      INTEGER,
    checksum        TEXT,                       -- SHA256 校验
    model_scope     TEXT DEFAULT '',            -- 声纹模型范围：""=shared(阶段1-4), "campplus"|"redimnet2"|"eres2net"(阶段5+)
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(job_key, stage_name)
);

CREATE INDEX IF NOT EXISTS idx_artifacts_job ON artifacts(job_key);

-- ============================================================
-- 4. 指标表：细粒度指标
-- ============================================================
CREATE TABLE IF NOT EXISTS metrics (
    metric_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    job_key         TEXT NOT NULL,
    stage_name      TEXT NOT NULL,
    metric_name     TEXT NOT NULL,
    metric_value    REAL NOT NULL,
    timestamp       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_metrics_lookup
    ON metrics(job_key, stage_name, metric_name);

-- ============================================================
-- 5. 日志表：结构化日志
-- ============================================================
CREATE TABLE IF NOT EXISTS logs (
    log_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_key         TEXT NOT NULL,
    stage_name      TEXT,
    level           TEXT NOT NULL,
    message         TEXT NOT NULL,
    extra_json      TEXT,
    timestamp       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_logs_lookup ON logs(job_key, timestamp DESC);

-- ============================================================
-- 6. Job 标签表
-- ============================================================
CREATE TABLE IF NOT EXISTS job_tags (
    job_key         TEXT NOT NULL,
    tag             TEXT NOT NULL,
    PRIMARY KEY (job_key, tag)
);

-- ============================================================
-- 7. 声纹库表（Stage 5.5 声纹唯一标识）
-- ============================================================

-- 7.1 声纹档案（人）
CREATE TABLE IF NOT EXISTS speaker_profiles (
    profile_id      TEXT PRIMARY KEY,
    full_name       TEXT NOT NULL,
    display_name    TEXT NOT NULL,
    department      TEXT,
    role            TEXT,
    metadata_json   TEXT,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_profiles_full_name ON speaker_profiles(full_name);

-- 7.2 声纹样本（多状态）
CREATE TABLE IF NOT EXISTS speaker_embeddings (
    embedding_id    TEXT PRIMARY KEY,
    profile_id      TEXT NOT NULL,
    embedding       BLOB NOT NULL,
    embedding_dim   INTEGER NOT NULL,
    model_name      TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'normal',
    quality         TEXT NOT NULL DEFAULT 'good',
    quality_score   REAL,
    sample_count    INTEGER DEFAULT 1,
    source_job_id   TEXT,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_embeddings_profile ON speaker_embeddings(profile_id, status);

-- 7.3 会议中 speaker 归属
CREATE TABLE IF NOT EXISTS speaker_occurrences (
    occurrence_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    job_key         TEXT NOT NULL,
    local_speaker_id TEXT NOT NULL,
    profile_id      TEXT,
    embedding_id    TEXT,
    display_name    TEXT,
    match_score     REAL,
    match_method    TEXT,
    suggested_profile_id TEXT,
    segment_count   INTEGER,
    total_duration_sec REAL,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_occurrences_job ON speaker_occurrences(job_key);

-- 7.4 待人工确认的声纹替换
CREATE TABLE IF NOT EXISTS pending_replacements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    existing_embedding_id TEXT NOT NULL,
    new_embedding BLOB NOT NULL,
    new_embedding_dim INTEGER NOT NULL,
    new_quality TEXT NOT NULL,
    similarity REAL,
    status TEXT DEFAULT 'pending',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    reviewed_at TIMESTAMP,
    reviewer TEXT
);
CREATE INDEX IF NOT EXISTS idx_pending_status ON pending_replacements(status);

-- 7.5 会议-参会人关系
CREATE TABLE IF NOT EXISTS meeting_attendees (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_key TEXT NOT NULL,
    profile_id TEXT NOT NULL,
    meeting_type TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_attendees_profile ON meeting_attendees(profile_id);
CREATE INDEX IF NOT EXISTS idx_attendees_type ON meeting_attendees(meeting_type);

-- ============================================================
-- 8. Transcriptions 表（两段式 Pipeline：音频→文字产物持久化）
-- ============================================================
CREATE TABLE IF NOT EXISTS transcriptions (
    job_key             TEXT PRIMARY KEY,       -- 与 jobs.job_key 一致
    audio_content_hash  TEXT NOT NULL,          -- 音频内容哈希（8 字符）
    pipeline_type       TEXT NOT NULL DEFAULT 'meeting_moss',
    audio_version       INTEGER NOT NULL DEFAULT 0,
    sentences_json      TEXT NOT NULL,          -- json.dumps([asdict(s) for s in sentences])
    speaker_map_json    TEXT,                   -- json.dumps(speaker_map)
    meta_json           TEXT NOT NULL,          -- json.dumps(meta)
    sentence_count      INTEGER NOT NULL DEFAULT 0,
    speaker_count       INTEGER NOT NULL DEFAULT 0,
    total_chars         INTEGER NOT NULL DEFAULT 0,
    created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_transcriptions_audio
    ON transcriptions(audio_content_hash, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_transcriptions_pipeline
    ON transcriptions(pipeline_type);
