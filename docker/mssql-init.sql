-- ============================================================================
-- Microsoft SQL Server Reporting Data Warehouse Initialization (T-SQL)
-- Database: FraudDetectionDW | Schema: shop
-- Tương thích: SQL Server 2019 / 2022 (Express, Developer, Standard & Docker)
-- ============================================================================

IF DB_ID(N'FraudDetectionDW') IS NULL
BEGIN
    CREATE DATABASE [FraudDetectionDW];
END
GO

USE [FraudDetectionDW];
GO

IF NOT EXISTS (SELECT 1 FROM sys.schemas WHERE name = N'shop')
BEGIN
    EXEC(N'CREATE SCHEMA [shop]');
END
GO

-- 1. Bảng lưu vết watermark đồng bộ tăng trưởng lũy đẳng từ PostgreSQL OLTP
IF OBJECT_ID(N'shop.sync_watermarks', N'U') IS NULL
BEGIN
    CREATE TABLE shop.sync_watermarks (
        table_name        NVARCHAR(64)       NOT NULL PRIMARY KEY,
        last_source_id    BIGINT             NOT NULL DEFAULT 0,
        rows_synced_total BIGINT             NOT NULL DEFAULT 0,
        last_sync_at      DATETIMEOFFSET     NOT NULL DEFAULT SYSDATETIMEOFFSET()
    );
END
GO

-- 2. Bảng fact giao dịch tổng hợp (42 cột, đồng bộ 1-1 từ PostgreSQL shop.transactions)
IF OBJECT_ID(N'shop.transactions', N'U') IS NULL
BEGIN
    CREATE TABLE shop.transactions (
        id                        BIGINT             NOT NULL PRIMARY KEY,
        step                      BIGINT             NULL,
        [type]                    NVARCHAR(32)       NOT NULL,
        amount                    FLOAT              NOT NULL CHECK (amount >= 0),
        nameOrig                  NVARCHAR(100)      NOT NULL,
        oldbalanceOrg             FLOAT              NULL DEFAULT 0,
        newbalanceOrig            FLOAT              NULL DEFAULT 0,
        nameDest                  NVARCHAR(100)      NOT NULL,
        oldbalanceDest            FLOAT              NULL DEFAULT 0,
        newbalanceDest            FLOAT              NULL DEFAULT 0,
        isFraud                   INT                NULL DEFAULT 0,
        isFlaggedFraud            INT                NULL DEFAULT 0,
        dataset_source            NVARCHAR(32)       NULL,
        replay_id                 NVARCHAR(64)       NULL,
        replay_sequence           BIGINT             NULL,
        published_at_ms           BIGINT             NULL,
        delivery_id               NVARCHAR(64)       NULL,
        model_version             NVARCHAR(64)       NULL,
        ingested_at               DATETIME2          NULL DEFAULT SYSUTCDATETIME(),
        stored_at                 DATETIMEOFFSET     NULL DEFAULT SYSDATETIMEOFFSET(),
        balance_diff_orig         FLOAT              NULL,
        balance_diff_dest         FLOAT              NULL,
        is_transfer_or_cashout    INT                NULL DEFAULT 0,
        amount_to_balance_ratio   FLOAT              NULL DEFAULT 0,
        blacklist_flag            INT                NULL DEFAULT 0,
        rule_fraud_flag           INT                NULL DEFAULT 0,
        model_score               FLOAT              NULL,
        autoencoder_score         FLOAT              NULL,
        model_fraud_flag          INT                NULL,
        autoencoder_flag          INT                NULL,
        is_fraud_detected         INT                NULL DEFAULT 0,
        account_age_seconds       FLOAT              NULL,
        device_previous_purchases BIGINT             NULL,
        traffic_source            NVARCHAR(128)      NULL,
        browser                   NVARCHAR(128)      NULL,
        checkout_transaction_id   NVARCHAR(128)      NULL,
        transaction_time          NVARCHAR(64)       NULL,
        shipping_distance_km      FLOAT              NULL,
        avs_match                 FLOAT              NULL,
        cvv_result                FLOAT              NULL,
        three_ds_flag             FLOAT              NULL,
        synced_at                 DATETIMEOFFSET     NOT NULL DEFAULT SYSDATETIMEOFFSET()
    );
END
GO

-- 3. Bảng chuyên biệt giao dịch bị phát hiện gian lận
IF OBJECT_ID(N'shop.fraud_transactions', N'U') IS NULL
BEGIN
    CREATE TABLE shop.fraud_transactions (
        id                        BIGINT             NOT NULL PRIMARY KEY,
        step                      BIGINT             NULL,
        [type]                    NVARCHAR(32)       NOT NULL,
        amount                    FLOAT              NOT NULL CHECK (amount >= 0),
        nameOrig                  NVARCHAR(100)      NOT NULL,
        oldbalanceOrg             FLOAT              NULL DEFAULT 0,
        newbalanceOrig            FLOAT              NULL DEFAULT 0,
        nameDest                  NVARCHAR(100)      NOT NULL,
        oldbalanceDest            FLOAT              NULL DEFAULT 0,
        newbalanceDest            FLOAT              NULL DEFAULT 0,
        isFraud                   INT                NULL DEFAULT 0,
        isFlaggedFraud            INT                NULL DEFAULT 0,
        dataset_source            NVARCHAR(32)       NULL,
        replay_id                 NVARCHAR(64)       NULL,
        replay_sequence           BIGINT             NULL,
        published_at_ms           BIGINT             NULL,
        delivery_id               NVARCHAR(64)       NULL,
        model_version             NVARCHAR(64)       NULL,
        ingested_at               DATETIME2          NULL DEFAULT SYSUTCDATETIME(),
        stored_at                 DATETIMEOFFSET     NULL DEFAULT SYSDATETIMEOFFSET(),
        balance_diff_orig         FLOAT              NULL,
        balance_diff_dest         FLOAT              NULL,
        is_transfer_or_cashout    INT                NULL DEFAULT 0,
        amount_to_balance_ratio   FLOAT              NULL DEFAULT 0,
        blacklist_flag            INT                NULL DEFAULT 0,
        rule_fraud_flag           INT                NULL DEFAULT 0,
        model_score               FLOAT              NULL,
        autoencoder_score         FLOAT              NULL,
        model_fraud_flag          INT                NULL,
        autoencoder_flag          INT                NULL,
        is_fraud_detected         INT                NULL DEFAULT 0,
        account_age_seconds       FLOAT              NULL,
        device_previous_purchases BIGINT             NULL,
        traffic_source            NVARCHAR(128)      NULL,
        browser                   NVARCHAR(128)      NULL,
        checkout_transaction_id   NVARCHAR(128)      NULL,
        transaction_time          NVARCHAR(64)       NULL,
        shipping_distance_km      FLOAT              NULL,
        avs_match                 FLOAT              NULL,
        cvv_result                FLOAT              NULL,
        three_ds_flag             FLOAT              NULL,
        synced_at                 DATETIMEOFFSET     NOT NULL DEFAULT SYSDATETIMEOFFSET()
    );
END
GO

-- 4. Bảng lịch sử duyệt cảnh báo bất biến (append-only audit trail)
IF OBJECT_ID(N'shop.alert_review_events', N'U') IS NULL
BEGIN
    CREATE TABLE shop.alert_review_events (
        id             BIGINT             NOT NULL PRIMARY KEY,
        transaction_id BIGINT             NOT NULL REFERENCES shop.transactions(id),
        decision       NVARCHAR(32)       NOT NULL CHECK (decision IN (N'pending', N'fraud', N'false_positive')),
        note           NVARCHAR(500)      NOT NULL CHECK (LEN(note) BETWEEN 1 AND 500),
        reviewed_by    NVARCHAR(128)      NULL,
        recorded_at    DATETIMEOFFSET     NOT NULL DEFAULT SYSDATETIMEOFFSET(),
        synced_at      DATETIMEOFFSET     NOT NULL DEFAULT SYSDATETIMEOFFSET()
    );
END
GO

-- 5. Bảng nhật ký kiểm toán API
IF OBJECT_ID(N'shop.audit_log', N'U') IS NULL
BEGIN
    CREATE TABLE shop.audit_log (
        id           BIGINT             NOT NULL PRIMARY KEY,
        [timestamp]  DATETIME2          NULL DEFAULT SYSUTCDATETIME(),
        client_ip    NVARCHAR(45)       NULL,
        method       NVARCHAR(10)       NULL,
        endpoint     NVARCHAR(255)      NULL,
        status_code  INT                NULL,
        user_agent   NVARCHAR(500)      NULL,
        api_key_hash NVARCHAR(16)       NULL,
        synced_at    DATETIMEOFFSET     NOT NULL DEFAULT SYSDATETIMEOFFSET()
    );
END
GO

-- 6. Chỉ mục lọc duy nhất (Filtered Unique Index) và chỉ mục phân tích BI
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = N'ux_transactions_replay_event' AND object_id = OBJECT_ID(N'shop.transactions'))
BEGIN
    CREATE UNIQUE INDEX ux_transactions_replay_event
        ON shop.transactions (replay_id, replay_sequence)
        WHERE replay_id IS NOT NULL AND replay_sequence IS NOT NULL;
END
GO

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = N'ux_transactions_delivery_id' AND object_id = OBJECT_ID(N'shop.transactions'))
BEGIN
    CREATE UNIQUE INDEX ux_transactions_delivery_id
        ON shop.transactions (delivery_id)
        WHERE delivery_id IS NOT NULL;
END
GO

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = N'idx_dw_transactions_source_fraud' AND object_id = OBJECT_ID(N'shop.transactions'))
BEGIN
    CREATE INDEX idx_dw_transactions_source_fraud
        ON shop.transactions (dataset_source, is_fraud_detected, ingested_at DESC)
        INCLUDE (amount, model_score, [type], nameOrig);
END
GO

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = N'idx_dw_review_latest' AND object_id = OBJECT_ID(N'shop.alert_review_events'))
BEGIN
    CREATE INDEX idx_dw_review_latest
        ON shop.alert_review_events (transaction_id, id DESC);
END
GO

-- ============================================================================
-- 7. Analytical Views cho SSMS / SQL Server Reporting Services (SSRS) / Power BI
-- ============================================================================

CREATE OR ALTER VIEW shop.vw_fraud_summary_by_source
AS
WITH metrics AS (
    SELECT
        ISNULL(dataset_source, N'unknown') AS dataset_source,
        [type] AS transaction_type,
        COUNT_BIG(*) AS total_transactions,
        SUM(CAST(ISNULL(is_fraud_detected, 0) AS BIGINT)) AS detected_alerts,
        SUM(CAST(ISNULL(isFraud, 0) AS BIGINT)) AS actual_frauds,
        SUM(CASE WHEN ISNULL(is_fraud_detected, 0) = 1 AND ISNULL(isFraud, 0) = 1 THEN 1 ELSE 0 END) AS true_positives,
        SUM(CASE WHEN ISNULL(is_fraud_detected, 0) = 1 AND ISNULL(isFraud, 0) = 0 THEN 1 ELSE 0 END) AS false_positives,
        SUM(CASE WHEN ISNULL(is_fraud_detected, 0) = 0 AND ISNULL(isFraud, 0) = 1 THEN 1 ELSE 0 END) AS false_negatives,
        SUM(CASE WHEN ISNULL(is_fraud_detected, 0) = 0 AND ISNULL(isFraud, 0) = 0 THEN 1 ELSE 0 END) AS true_negatives,
        ROUND(SUM(amount), 2) AS total_amount,
        ROUND(SUM(CASE WHEN ISNULL(is_fraud_detected, 0) = 1 THEN amount ELSE 0 END), 2) AS alerted_amount,
        ROUND(AVG(model_score), 6) AS avg_model_score
    FROM shop.transactions
    GROUP BY ISNULL(dataset_source, N'unknown'), [type]
)
SELECT
    dataset_source,
    transaction_type,
    total_transactions,
    detected_alerts,
    actual_frauds,
    true_positives,
    false_positives,
    false_negatives,
    true_negatives,
    CAST(CASE WHEN detected_alerts > 0
              THEN ROUND(100.0 * true_positives / detected_alerts, 2)
              ELSE 0.0 END AS DECIMAL(6, 2)) AS precision_pct,
    CAST(CASE WHEN actual_frauds > 0
              THEN ROUND(100.0 * true_positives / actual_frauds, 2)
              ELSE 0.0 END AS DECIMAL(6, 2)) AS recall_pct,
    CAST(CASE WHEN (2 * true_positives + false_positives + false_negatives) > 0
              THEN ROUND(200.0 * true_positives / (2.0 * true_positives + false_positives + false_negatives), 2)
              ELSE 0.0 END AS DECIMAL(6, 2)) AS f1_pct,
    total_amount,
    alerted_amount,
    avg_model_score
FROM metrics;
GO

CREATE OR ALTER VIEW shop.vw_alert_review_queue
AS
SELECT
    t.id AS transaction_id,
    ISNULL(t.dataset_source, N'unknown') AS dataset_source,
    t.[type] AS transaction_type,
    t.amount,
    t.nameOrig,
    t.nameDest,
    t.model_score,
    t.autoencoder_score,
    t.blacklist_flag,
    t.rule_fraud_flag,
    t.model_fraud_flag,
    t.isFraud AS ground_truth_label,
    t.model_version,
    t.ingested_at,
    ISNULL(r.decision, N'pending') AS review_decision,
    r.note AS review_note,
    r.reviewed_by,
    CAST(r.recorded_at AS DATETIME2) AS reviewed_at
FROM shop.transactions AS t
OUTER APPLY (
    SELECT TOP (1)
        e.id,
        e.decision,
        e.note,
        e.reviewed_by,
        e.recorded_at
    FROM shop.alert_review_events AS e
    WHERE e.transaction_id = t.id
    ORDER BY e.id DESC
) AS r
WHERE t.is_fraud_detected = 1;
GO

CREATE OR ALTER VIEW shop.vw_hourly_fraud_trend
AS
SELECT
    ISNULL(dataset_source, N'unknown') AS dataset_source,
    DATEADD(HOUR, DATEDIFF(HOUR, 0, ISNULL(ingested_at, SYSUTCDATETIME())), 0) AS hour_bucket_utc,
    COUNT_BIG(*) AS transaction_count,
    SUM(CAST(ISNULL(is_fraud_detected, 0) AS BIGINT)) AS alert_count,
    ROUND(SUM(amount), 2) AS total_volume,
    ROUND(SUM(CASE WHEN ISNULL(is_fraud_detected, 0) = 1 THEN amount ELSE 0 END), 2) AS alerted_volume
FROM shop.transactions
GROUP BY
    ISNULL(dataset_source, N'unknown'),
    DATEADD(HOUR, DATEDIFF(HOUR, 0, ISNULL(ingested_at, SYSUTCDATETIME())), 0);
GO

-- ============================================================================
-- 8. Stored Procedures phục vụ báo cáo tổng hợp và phân tích rủi ro tài khoản
-- ============================================================================

CREATE OR ALTER PROCEDURE shop.sp_get_executive_kpis
    @dataset_source NVARCHAR(32) = NULL
AS
BEGIN
    SET NOCOUNT ON;

    SELECT
        ISNULL(@dataset_source, N'ALL') AS scope_source,
        COUNT_BIG(*) AS total_transactions,
        SUM(CAST(ISNULL(t.is_fraud_detected, 0) AS BIGINT)) AS total_alerts,
        SUM(CAST(ISNULL(t.isFraud, 0) AS BIGINT)) AS total_actual_frauds,
        SUM(CASE WHEN ISNULL(t.is_fraud_detected, 0) = 1 AND ISNULL(t.isFraud, 0) = 1 THEN 1 ELSE 0 END) AS true_positives,
        SUM(CASE WHEN ISNULL(t.is_fraud_detected, 0) = 1 AND ISNULL(t.isFraud, 0) = 0 THEN 1 ELSE 0 END) AS false_positives,
        ROUND(ISNULL(SUM(t.amount), 0), 2) AS total_amount,
        ROUND(ISNULL(SUM(CASE WHEN ISNULL(t.is_fraud_detected, 0) = 1 THEN t.amount ELSE 0 END), 0), 2) AS alerted_amount,
        SUM(CASE WHEN ISNULL(t.is_fraud_detected, 0) = 1 AND r.decision = N'fraud' THEN 1 ELSE 0 END) AS confirmed_fraud_reviews,
        SUM(CASE WHEN ISNULL(t.is_fraud_detected, 0) = 1 AND r.decision = N'false_positive' THEN 1 ELSE 0 END) AS false_positive_reviews,
        SUM(CASE WHEN ISNULL(t.is_fraud_detected, 0) = 1 AND ISNULL(r.decision, N'pending') = N'pending' THEN 1 ELSE 0 END) AS pending_reviews,
        CONVERT(NVARCHAR(40), MAX(t.synced_at), 127) AS latest_synced_at
    FROM shop.transactions AS t
    OUTER APPLY (
        SELECT TOP (1) e.decision
        FROM shop.alert_review_events AS e
        WHERE e.transaction_id = t.id
        ORDER BY e.id DESC
    ) AS r
    WHERE (@dataset_source IS NULL OR t.dataset_source = @dataset_source);
END
GO

CREATE OR ALTER PROCEDURE shop.sp_get_top_risky_accounts
    @top_n INT = 20,
    @dataset_source NVARCHAR(32) = NULL
AS
BEGIN
    SET NOCOUNT ON;

    WITH ranked AS (
        SELECT
            nameOrig AS account_id,
            ISNULL(dataset_source, N'unknown') AS dataset_source,
            COUNT_BIG(*) AS tx_count,
            SUM(CAST(ISNULL(is_fraud_detected, 0) AS BIGINT)) AS alert_count,
            ROUND(SUM(amount), 2) AS total_exposure,
            ROUND(MAX(ISNULL(model_score, 0)), 6) AS max_model_score,
            MAX(ISNULL(blacklist_flag, 0)) AS hit_blacklist,
            MAX(ISNULL(rule_fraud_flag, 0)) AS hit_rule,
            MAX(ISNULL(model_fraud_flag, 0)) AS hit_model,
            DENSE_RANK() OVER (
                ORDER BY
                    SUM(CAST(ISNULL(is_fraud_detected, 0) AS BIGINT)) DESC,
                    SUM(amount) DESC
            ) AS risk_rank
        FROM shop.transactions
        WHERE (@dataset_source IS NULL OR dataset_source = @dataset_source)
        GROUP BY nameOrig, ISNULL(dataset_source, N'unknown')
        HAVING SUM(CAST(ISNULL(is_fraud_detected, 0) AS BIGINT)) > 0
    )
    SELECT TOP (@top_n)
        risk_rank,
        account_id,
        dataset_source,
        tx_count,
        alert_count,
        total_exposure,
        max_model_score,
        hit_blacklist,
        hit_rule,
        hit_model
    FROM ranked
    ORDER BY risk_rank ASC, total_exposure DESC;
END
GO
