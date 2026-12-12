"""Local outcome-blind intake audit for the two supplied workbooks."""
import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

from compact_contract import FEATURES, ROOT

OUT = ROOT / "outputs/hospital_intake"
REPORTING_MINIMUM = 10
SITES = {
    "湘雅三医院": {
        "sheet": 0, "id": 2, "id_header": "住院号", "time": 4, "age": 5, "outcome": 19,
        "columns": (6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18),
        "scales": {},
    },
    "南华大学附属第一医院": {
        "sheet": 1, "id": 1, "id_header": "研究编号", "time": 2, "age": 16, "outcome": 18,
        "columns": (6, 3, 17, 7, 13, 8, 5, 9, 11, 12, 10, 14, 15),
        "scales": {"index_fibrinogen": 100, "bilirubin": 1 / 17.1, "bun": 2.801, "creatinine": 1 / 88.4},
    },
}
HEADER = ("碳酸氢", "纤维蛋白原", "有创", "氯", "白蛋白", "钠", "PTT", "SpO2", "胆红素", "BUN", "乳酸", "肌酐", "心率")


def registered_sites():
    paths = [os.getenv(key) for key in ("XIANGYA_WORKBOOK", "NANHUA_WORKBOOK")]
    if not all(paths):
        raise RuntimeError("Set local workbook paths as described in CLINICAL.md.")
    sources = [Path(path).expanduser().resolve() for path in paths]
    if not all(f.is_file() for f in sources) or sources[0].samefile(sources[1]):
        raise ValueError("Two distinct local workbooks are required.")
    return [{"user_hospital_label": label, "local_path": path}
            for label, path in zip(SITES, sources)]


def numeric(value, allow_hour_suffix=False):
    if isinstance(value, bool) or value is None or not isinstance(value, (str, float, int)):
        return None
    if allow_hour_suffix and isinstance(value, str):
        with_unit = re.fullmatch(
            r"\s*(\d+(?:\.\d+)?)\s*(h|小时|hr|hours|m|min|mins|分钟)\s*", value, re.I
        )
        if with_unit:
            magnitude, unit = with_unit.groups()
            return float(magnitude) / (60 if unit.lower() in {"m", "min", "mins", "分钟"} else 1)
    try:
        x = float(value)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def present(value):
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


def release_level(count, n):
    if n < 50:
        return "suppressed"
    if count == 0:
        return "none"
    if count == n:
        return "all"
    if min(count, n - count) < REPORTING_MINIMUM:
        return "mixed_suppressed"
    return count


def audit(site):
    name = site["user_hospital_label"]
    cfg = SITES[name]
    use_columns = dict(zip(FEATURES, cfg["columns"]))
    use_columns.update(hours_icu_to_t0=cfg["time"], age=cfg["age"])
    markers = dict(zip(FEATURES, HEADER))
    markers.update(hours_icu_to_t0=r"入科.*t0", age="年龄")
    fibrinogen_scale = cfg["scales"].get("index_fibrinogen", 1)
    sheet_index = cfg["sheet"]
    path = Path(site["local_path"])
    book = load_workbook(path, read_only=True, data_only=True, keep_links=False)
    try:
        sheet = book.worksheets[sheet_index]
        headers = next(sheet.iter_rows(min_row=1, max_row=1, values_only=True))
        if not all(re.search(markers[key], str(headers[column-1]), re.I)
                   for key, column in use_columns.items()):
            raise ValueError("Source header differs from the versioned intake map.")
        filled, unparseable, problems = Counter(), Counter(), Counter()
        n = 0
        # Never select identifier or outcome cells into the QA record. The reader
        # streams columns through the last locked input, and they are discarded.
        for row in sheet.iter_rows(min_row=2, max_col=max(use_columns.values()), values_only=True):
            cells = {key: row[column-1] for key, column in use_columns.items()}
            if not any(present(x) for x in cells.values()):
                continue
            n += 1
            numbers = {key: numeric(value, allow_hour_suffix=key == "hours_icu_to_t0")
                       for key, value in cells.items()}
            for key, value in cells.items():
                if present(value):
                    filled[key] += 1
                    if numbers[key] is None:
                        unparseable[key] += 1
            age = numbers["age"]
            offset = numbers["hours_icu_to_t0"]
            fibrinogen = numbers["index_fibrinogen"]
            vent = numbers["invasive_ventilation"]
            spo2 = numbers["spo2"]
            if age is None or age < 18:
                problems["age_missing_or_below_18"] += 1
            if offset is None or not 0 <= offset <= 24:
                problems["offset_missing_or_outside_0_to_24_hours"] += 1
            if fibrinogen is None or not 20 < fibrinogen * fibrinogen_scale < 200:
                problems["fibrinogen_missing_or_outside_open_20_to_200_mg_dL"] += 1
            if vent is not None and vent not in (0, 1):
                problems["ventilation_outside_binary_codes"] += 1
            if spo2 is not None and not 40 <= spo2 <= 100:
                problems["spo2_outside_40_to_100_percent"] += 1
    finally:
        book.close()
    screened = [
        "age_missing_or_below_18", "offset_missing_or_outside_0_to_24_hours",
        "fibrinogen_missing_or_outside_open_20_to_200_mg_dL",
        "ventilation_outside_binary_codes", "spo2_outside_40_to_100_percent",
    ]
    return {
        "site": name,
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "candidate_rows_with_any_mapped_input_or_offset": n if n >= 50 else "suppressed",
        "present_locked_input_headers": len(FEATURES),
        "missing_locked_input_headers": [],
        "mapped_fields_nonempty": {key: release_level(filled[key], n) for key in use_columns},
        "mapped_fields_unparseable": {key: release_level(unparseable[key], n) for key in use_columns},
        "intake_flags": {key: release_level(problems[key], n) for key in screened},
    }


def main():
    sites = registered_sites()
    report = {
        "status": "header_and_input_check_complete",
        "outcome_cells_selected": False, "predictions_generated": False,
        "patient_rows_written": False, "reporting_minimum": REPORTING_MINIMUM,
        "sites": [audit(site) for site in sites],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hospital_intake_qc.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({**report, "sites": [{k: v for k, v in s.items() if k != "file_sha256"} for s in report["sites"]]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
