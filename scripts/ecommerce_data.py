"""Read Fraud Ecommerce with device history available at each purchase time."""

import csv
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from itertools import groupby


def history_features(device_times, ip_times, purchase):
    last_hour = purchase - timedelta(hours=1)
    last_day = purchase - timedelta(hours=24)
    return {
        "device_purchases_1h": len(device_times) - bisect_left(device_times, last_hour),
        "device_purchases_24h": len(device_times) - bisect_left(device_times, last_day),
        "device_seconds_since_previous": (purchase - device_times[-1]).total_seconds() if device_times else None,
        "ip_purchases_1h": len(ip_times) - bisect_left(ip_times, last_hour),
        "ip_purchases_24h": len(ip_times) - bisect_left(ip_times, last_day),
        "ip_previous_purchases": len(ip_times),
    }


def ecommerce_events(path, *, include_temporal_history=False):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: row["purchase_time"])

    history = Counter()
    device_times = defaultdict(list)
    ip_times = defaultdict(list)
    for timestamp, group in groupby(rows, key=lambda row: row["purchase_time"]):
        purchase = datetime.fromisoformat(timestamp)
        purchases_now = Counter()
        ip_purchases_now = Counter()
        for row in group:
            signup = datetime.fromisoformat(row["signup_time"])
            device = row["device_id"]
            event = {
                "purchase_time": purchase,
                "step": int(purchase.replace(tzinfo=timezone.utc).timestamp()) // 3600,
                "type": "ECOMMERCE",
                "amount": float(row["purchase_value"]),
                "nameOrig": f"ECO{row['user_id']}",
                "nameDest": "ECOMMERCE",
                "account_age_seconds": (purchase - signup).total_seconds(),
                "device_previous_purchases": history[device] if device else 0,
                "traffic_source": row["source"],
                "browser": row["browser"],
                "isFraud": int(row["class"]),
            }
            if include_temporal_history:
                ip = row.get("ip_address", "")
                event.update(history_features(device_times.get(device, ()), ip_times.get(ip, ()), purchase))
                if ip:
                    ip_purchases_now[ip] += 1
            yield event
            if device:
                purchases_now[device] += 1
        # Events with the same timestamp cannot use each other's device history.
        history.update(purchases_now)
        if include_temporal_history:
            for device, count in purchases_now.items():
                device_times[device].extend([purchase] * count)
            for ip, count in ip_purchases_now.items():
                ip_times[ip].extend([purchase] * count)
