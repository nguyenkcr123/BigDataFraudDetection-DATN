"""Compare adjacent observation windows for one dataset and model version."""

from math import log

from scipy.stats import fisher_exact

MIN_SCORED = 100
MIN_FRAUD = 20
PSI_REVIEW = .25


def score_psi(prior, recent):
    if min(sum(prior), sum(recent)) < MIN_SCORED:
        return None
    prior_total = sum(prior) + .5 * len(prior)
    recent_total = sum(recent) + .5 * len(recent)
    fractions = (((old + .5) / prior_total, (new + .5) / recent_total) for old, new in zip(prior, recent))
    return sum((new - old) * log(new / old) for old, new in fractions)


def recall_has_dropped(prior_hits, prior_fraud, new_hits, new_fraud):
    if min(prior_fraud, new_fraud) < MIN_FRAUD:
        return False
    if prior_hits / prior_fraud - new_hits / new_fraud < .10:
        return False
    _, pvalue = fisher_exact([[prior_hits, prior_fraud - prior_hits], [new_hits, new_fraud - new_hits]],
                             alternative="greater")
    return pvalue < .05


def observation_windows(query, source, version, hours):
    bins = query("""
        WITH anchor AS (
            SELECT max(ingested_at) AS latest
            FROM shop.transactions WHERE dataset_source = :source AND model_version = :version
        )
        SELECT CASE WHEN t.ingested_at > a.latest - :hours * interval '1 hour' THEN 1 ELSE 0 END AS period,
               width_bucket(t.model_score, 0::double precision, 1::double precision, 10) AS bin,
               count(*) AS scored,
               count(*) FILTER (WHERE t.model_fraud_flag = 1) AS flagged,
               count(*) FILTER (WHERE :known AND t.replay_id NOT LIKE 'upload-%' AND t."isFraud" = 1) AS labeled_fraud,
               count(*) FILTER (WHERE :known AND t.replay_id NOT LIKE 'upload-%' AND t."isFraud" = 1
                                 AND t.model_fraud_flag = 1) AS hits,
               max(a.latest) AS latest
        FROM shop.transactions t CROSS JOIN anchor a
        WHERE t.dataset_source = :source AND t.model_version = :version AND t.model_score BETWEEN 0 AND 1
          AND t.ingested_at > a.latest - 2 * :hours * interval '1 hour' AND t.ingested_at <= a.latest
        GROUP BY 1, 2
    """, source=source, version=version, hours=hours, known=source in {"paysim", "ecommerce", "synthetic"})
    latest = bins["latest"].max()
    windows = []
    for period in (0, 1):
        values = bins[bins["period"].eq(period)].copy()
        values["bin"] = values["bin"].clip(upper=10)
        histogram = values.groupby("bin")["scored"].sum().reindex(range(1, 11), fill_value=0)
        windows.append({**values[["scored", "flagged", "labeled_fraud", "hits"]].sum().to_dict(),
                        "histogram": histogram.tolist()})
    return latest, windows
