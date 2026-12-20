"""Validate PaySim upload rows and derive a retry-safe batch ID."""

import csv
from hashlib import sha256
from io import StringIO
import json
import math
import re

MAX_UPLOAD_BYTES = 1024 * 1024
MAX_UPLOAD_ROWS = 1000
REQUIRED_COLUMNS = ("step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
                    "nameDest", "oldbalanceDest", "newbalanceDest")
OPTIONAL_COLUMNS = ("isFraud", "isFlaggedFraud")
SAMPLE_CSV = (",".join(REQUIRED_COLUMNS) + "\n"
              "601,TRANSFER,125,CDemoSender,500,375,CDemoReceiver,300,425\n"
              "601,CASH_OUT,9500,CDemoCash,9500,0,CDemoReceiver,425,9925\n")


def validate_row(row):
    if any(row.get(column) in (None, "") for column in REQUIRED_COLUMNS):
        raise ValueError("Thiếu giá trị ở cột bắt buộc.")
    if row["type"] not in ("TRANSFER", "CASH_OUT"):
        raise ValueError("Loại giao dịch phải là TRANSFER hoặc CASH_OUT.")
    normalized = {"type": row["type"]}
    for field in ("nameOrig", "nameDest"):
        if not re.fullmatch(r"[A-Za-z0-9_-]{2,50}", str(row[field])):
            raise ValueError(f"Mã tài khoản trong {field} không hợp lệ.")
        normalized[field] = str(row[field])
    if not re.fullmatch(r"[0-9]{1,3}", str(row["step"])) or not 1 <= int(row["step"]) <= 744:
        raise ValueError("step phải là số nguyên từ 1 đến 744.")
    normalized["step"] = int(row["step"])
    for field in ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        try:
            value = float(str(row[field]))
        except ValueError as exc:
            raise ValueError(f"{field} phải là số, dùng dấu chấm cho phần thập phân.") from exc
        if not math.isfinite(value) or value < 0 or (field == "amount" and value == 0):
            raise ValueError(f"{field} phải là số hữu hạn và " + ("lớn hơn 0." if field == "amount" else "không âm."))
        normalized[field] = 0.0 if value == 0 else value
    for field in OPTIONAL_COLUMNS:
        value = row.get(field)
        if value not in (None, "") and str(value) not in ("0", "1"):
            raise ValueError(f"{field} phải để trống hoặc có giá trị 0 hay 1.")
        normalized[field] = int(value) if value not in (None, "") else None
    return normalized


def parse_csv(data):
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("CSV vượt quá 1 MB.")
    try:
        reader = csv.DictReader(StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        names = [name.strip() for name in reader.fieldnames or []]
        if len(names) != len(set(names)):
            raise ValueError("CSV có cột trùng tên.")
        if missing := set(REQUIRED_COLUMNS) - set(names):
            raise ValueError("Thiếu cột: " + ", ".join(sorted(missing)))
        reader.fieldnames = names
        rows, errors = [], []
        for index, row in enumerate(reader, 1):
            if index > MAX_UPLOAD_ROWS:
                raise ValueError(f"Mỗi file chỉ chứa tối đa {MAX_UPLOAD_ROWS} giao dịch.")
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("Số ô trên dòng không khớp với hàng tiêu đề.")
                rows.append(validate_row({key: value.strip() for key, value in row.items()}))
            except ValueError as exc:
                errors.append((reader.line_num, str(exc)))
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("Dùng file CSV UTF-8, phân cách các cột bằng dấu phẩy.") from exc
    if not rows and not errors:
        raise ValueError("File chưa có giao dịch.")
    return rows, errors


def upload_batch_id(rows):
    serialized = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return "upload-" + sha256(serialized).hexdigest()[:48]
