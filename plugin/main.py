"""Default processing operations for the PanoOne data engine."""

import calendar
import copy
import csv
import json
import math
import random
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
from shapely import contains_xy
from shapely.geometry import Point, shape
from shapely.ops import unary_union

from metadata_groups import coordinates, distance, history_groups
from operation_geometry import EARTH_RADIUS, grid_index, project_shape, shape_geometries, shape_is_points, shape_origin
from operations import OperationV2, _capture_year, _field_reason, _field_source_reason, field_value
from source_catalog import (catalog as source_catalog, native_precision, operation_choices,
                            time_field, time_parts, time_precisions)


KEYVALUE_OPS = ("==", "!=", ">", ">=", "<", "<=", "contains", "not_contains", "empty", "not_empty")
KEYVALUE_EMPTY_OPS = ("empty", "not_empty")


def _coordinates(records):
    return np.radians([[row["latitude"], row["longitude"]] for row in records])


def _rng(params):
    return random.Random(int(params.get("seed", 42)))


def _identity(records, params, context):
    return records


def _normalize_fields(records, params, context):
    for row in records:
        row["source_id"] = row["id"]
        if row.get("sequence"):
            row["sequence_id"] = row["sequence"]
        if isinstance(row.get("is_pano"), bool):
            row["image_type"] = "panorama" if row["is_pano"] else "perspective"
        if not _field_reason(row, "latitude") and not _field_reason(row, "longitude"):
            row["geometry"] = {"type": "Point", "coordinates": [row["longitude"], row["latitude"]]}
    return records


def _deduplicate(records, params, context):
    selected = {}
    for row in records:
        selected.setdefault(row["id"], row)
    return list(selected.values())


def _validate_required(params, provider):
    if not params["required_fields"] or any(not isinstance(key, str) or not key.strip() for key in params["required_fields"]):
        raise ValueError("必需字段需要至少一个有效字段名")


def _validate_years(params, provider):
    if not params["years"] or any(not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 9999 for value in params["years"]):
        raise ValueError("年份需要使用非空整数数组，范围为 1 至 9999")


def _filter_year(records, params, context):
    return [row for row in records if _capture_year(row, context) in params["years"]]


def _sample(records, params, context):
    if "count" in params:
        count = int(params["count"])
    else:
        frac = params["frac"]
        count = int(frac) if frac > 1 else max(1, int(len(records) * frac)) if records else 0
    return _rng(params).sample(records, min(count, len(records)))


def _validate_fraction(params, provider):
    if params["frac"] > 1 and not float(params["frac"]).is_integer():
        raise ValueError("比例大于 1 时必须为抽样数量整数")


def _validate_random_sample(params, provider):
    if params["mode"] == "fraction" and params["frac"] <= 0:
        raise ValueError("抽样比例必须大于 0 且不超过 1")


def _sample_sequence(records, params, context):
    groups = defaultdict(list)
    for row in records:
        groups[row["sequence"]].append(row)
    rng = _rng(params)
    if "sample_per_sequence" in params:
        count = int(params["sample_per_sequence"])
        return [row for key in sorted(groups) for row in rng.sample(groups[key], min(count, len(groups[key])))]
    selected = set(rng.sample(sorted(groups), min(int(params["keep_count"]), len(groups))))
    return [row for row in records if row["sequence"] in selected]


def _prepare_list(params, context):
    context.data["selected"] = set(context.read_file(params["txt_path"]).split())


def _sequence_list(records, params, context):
    return [row for row in records if row["sequence"] in context.data["selected"]]


def _id_list(records, params, context):
    include = params["mode"] == "include"
    return [row for row in records if (row["id"] in context.data["selected"]) == include]


def _spatial_sample(records, params, context):
    if not records:
        return []
    # sklearn/scipy are only needed by the spatial operations. Importing them
    # lazily keeps the frozen runtime's cold start short for project open,
    # inspect and download-preparation requests, which never run DBSCAN.
    from sklearn.cluster import DBSCAN
    labels = DBSCAN(eps=params["interval"] / 2 / EARTH_RADIUS, min_samples=1,
                    metric="haversine", algorithm="ball_tree").fit_predict(_coordinates(records))
    selected = {}
    for label, row in zip(labels, records):
        selected.setdefault(int(label), row)
    return list(selected.values())


def _prepare_points(params, context):
    import io

    reader = csv.DictReader(io.StringIO(context.read_file(params["csv_path"]), newline=""))
    latitude, longitude = params["latitude_field"], params["longitude_field"]
    if not reader.fieldnames or latitude not in reader.fieldnames or longitude not in reader.fieldnames:
        raise ValueError(f"参考点 CSV 需要包含 {latitude}、{longitude}")
    points = []
    for row in reader:
        lat, lon = float(row[latitude]), float(row[longitude])
        if not math.isfinite(lat) or not math.isfinite(lon) or not -90 <= lat <= 90 or not -180 <= lon <= 180:
            raise ValueError("参考点 CSV 包含无效坐标")
        points.append([lat, lon])
    context.data["points"] = points


def _near_points(records, params, context):
    points = context.data["points"]
    if not points or not records:
        return []
    from sklearn.neighbors import BallTree
    tree = BallTree(np.radians(points), metric="haversine")
    counts = tree.query_radius(_coordinates(records), r=params["radius"] / EARTH_RADIUS, count_only=True)
    return [row for row, count in zip(records, counts) if count > 0]


def _point_distance_filter(records, params, context):
    if not records:
        return []
    center = np.radians([params["latitude"], params["longitude"]])
    coordinates = _coordinates(records)
    delta = coordinates - center
    haversine = np.sin(delta[:, 0] / 2) ** 2 + math.cos(center[0]) * np.cos(coordinates[:, 0]) * np.sin(delta[:, 1] / 2) ** 2
    distances = 2 * EARTH_RADIUS * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
    kept = distances <= params["radius"]
    if params["mode"] == "exclude":
        kept = ~kept
    return [row for row, keep in zip(records, kept) if keep]


def _grid_time_key(row):
    if not _field_reason(row, "captured_at"):
        return float(row["captured_at"])
    value = row.get("date") or {}
    return datetime(value["year"], value["month"], value.get("day") or 1, tzinfo=timezone.utc).timestamp() * 1000


def _group_first(order, inverse):
    grouped = inverse[order]
    starts = np.empty(len(order), dtype=bool)
    starts[0] = True
    starts[1:] = grouped[1:] != grouped[:-1]
    return order[starts]


def _resample_grid(records, params, context):
    if not records:
        return []
    coordinates = _coordinates(records)
    spacing = float(params["spacing"])
    if params["origin"] == "manual":
        origin = (math.radians(params["origin_latitude"]), math.radians(params["origin_longitude"]))
    else:
        origin = None
    x, y, cells = grid_index(coordinates, spacing, origin)
    inverse = np.unique(cells, axis=0, return_inverse=True)[1]
    indices = np.arange(len(records))
    if params["keep"] == "first":
        order = np.lexsort((indices, inverse))
    elif params["keep"] == "newest":
        times = np.array([_grid_time_key(row) for row in records])
        order = np.lexsort((indices, -times, inverse))
    else:
        counts = np.bincount(inverse)
        centers_x = np.bincount(inverse, weights=x) / counts
        centers_y = np.bincount(inverse, weights=y) / counts
        squared = (x - centers_x[inverse]) ** 2 + (y - centers_y[inverse]) ** 2
        order = np.lexsort((indices, squared, inverse))
    return [records[index] for index in sorted(_group_first(order, inverse))]


def _resample_requirements(params, provider):
    if params["keep"] != "newest":
        return []
    return [time_field(provider)]


def _resample_record_requirements(row, params, context):
    if params["keep"] != "newest" or _field_reason(row, "captured_at") is None:
        return []
    value = row.get("date") or {}
    year, month, day = value.get("year"), value.get("month"), value.get("day")
    valid_year = isinstance(year, int) and not isinstance(year, bool) and 1 <= year <= 9999
    valid_month = isinstance(month, int) and not isinstance(month, bool) and 1 <= month <= 12
    if not valid_year or not valid_month:
        return ["missing_or_invalid:date.year_month"]
    if day is not None and (not isinstance(day, int) or isinstance(day, bool) or not 1 <= day <= calendar.monthrange(year, month)[1]):
        return ["missing_or_invalid:date.day"]
    return []


def _history_requirements(params, provider):
    return [time_field(provider)]


def _history_record_requirements(row, params, context):
    if time_field(context.provider) == "captured_at":
        try:
            datetime.fromtimestamp(row["captured_at"] / 1000, tz=timezone.utc)
        except (TypeError, ValueError, OverflowError, OSError):
            return ["missing_or_invalid:captured_at"]
        return []
    value = row.get("date") or {}
    year, month, day = value.get("year"), value.get("month"), value.get("day")
    valid_year = isinstance(year, int) and not isinstance(year, bool) and 1 <= year <= 9999
    valid_month = isinstance(month, int) and not isinstance(month, bool) and 1 <= month <= 12
    if not valid_year or not valid_month:
        return ["missing_or_invalid:date.year_month"]
    if day is not None and (not isinstance(day, int) or isinstance(day, bool) or not 1 <= day <= calendar.monthrange(year, month)[1]):
        return ["missing_or_invalid:date.day"]
    return []


def _analyze_history(records, params, context):
    if not records:
        return []
    from sklearn.cluster import DBSCAN
    labels = DBSCAN(eps=params["radius"] / EARTH_RADIUS, min_samples=1,
                    metric="haversine", algorithm="ball_tree").fit_predict(_coordinates(records))
    parts = [time_parts(row, context.provider) for row in records]
    groups = defaultdict(list)
    for index, label in enumerate(labels):
        groups[int(label)].append(index)
    qualifying = []
    for indices in groups.values():
        phases = {parts[index] for index in indices}
        if len(phases) < int(params["min_captures"]):
            continue
        normalized = sorted((year, month, day or 1) for year, month, day in phases)
        span = round((datetime(*normalized[-1], tzinfo=timezone.utc)
                      - datetime(*normalized[0], tzinfo=timezone.utc)).total_seconds() / 86400)
        qualifying.append({"first": min(indices), "indices": indices, "newest": normalized[-1],
                           "count": len(phases), "span": span})
    qualifying.sort(key=lambda group: group["first"])
    annotations = {}
    for number, group in enumerate(qualifying, 1):
        for index in group["indices"]:
            year, month, day = parts[index]
            annotations[index] = {"history_group": f"h{number}", "history_count": group["count"],
                                  "history_span_days": group["span"], "history_newest": (year, month, day or 1) == group["newest"]}
    mode = params["mode"]
    result = []
    for index, row in enumerate(records):
        annotation = annotations.get(index)
        if annotation is None:
            if mode == "mark":
                result.append(row)
        elif mode != "latest_only" or annotation["history_newest"]:
            result.append(dict(row, **annotation))
    return result


def _analyze_density(records, params, context):
    if not records:
        return []
    spacing = float(params["spacing"])
    _, _, cells = grid_index(_coordinates(records), spacing)
    grid = Counter((int(cell[0]), int(cell[1])) for cell in cells)
    per_km2 = (spacing / 1000) ** 2
    mode, minimum = params["mode"], int(params["min_count"])
    result = []
    for row, cell in zip(records, cells):
        key = (int(cell[0]), int(cell[1]))
        count = grid[key]
        if mode == "dense" and count < minimum or mode == "sparse" and count > minimum:
            continue
        result.append(dict(row, density_cell=f"{key[0]}:{key[1]}", density_count=count,
                           density_per_km2=round(count / per_km2, 1)))
    return result


def _split_time_record_requirements(row, params, context):
    if time_field(context.provider) == "captured_at":
        try:
            datetime.fromtimestamp(row["captured_at"] / 1000, tz=timezone.utc)
        except (TypeError, ValueError, OverflowError, OSError):
            return ["missing_or_invalid:captured_at"]
        return []
    value = row.get("date") or {}
    year, month, day = value.get("year"), value.get("month"), value.get("day")
    valid_year = isinstance(year, int) and not isinstance(year, bool) and 1 <= year <= 9999
    valid_month = isinstance(month, int) and not isinstance(month, bool) and 1 <= month <= 12
    if not valid_year or (month is not None and not valid_month) or (params["unit"] == "month" and not valid_month):
        return ["missing_or_invalid:date.year_month"]
    if day is not None and valid_month and (not isinstance(day, int) or isinstance(day, bool)
                                            or not 1 <= day <= calendar.monthrange(year, month)[1]):
        return ["missing_or_invalid:date.day"]
    return []


def _split_time(records, params, context):
    unit = params["unit"]
    result = []
    for row in records:
        year, month, _ = time_parts(row, context.provider)
        result.append(dict(row, time_group=f"{year:04d}" if unit == "year" else f"{year:04d}-{month:02d}"))
    return result


def _split_grid(records, params, context):
    if not records:
        return []
    _, _, cells = grid_index(_coordinates(records), float(params["spacing"]))
    return [dict(row, grid_group=f"{int(cell[0])}:{int(cell[1])}") for row, cell in zip(records, cells)]


def _prepare_polygon(params, context):
    value = params["polygon"]
    if isinstance(value, dict) and value.get("type") == "Feature":
        value = value["geometry"]
    polygon = shape(value)
    if polygon.geom_type not in ("Polygon", "MultiPolygon") or polygon.is_empty or not polygon.is_valid:
        raise ValueError("范围需要使用有效的 GeoJSON Polygon 或 MultiPolygon")
    west, south, east, north = polygon.bounds
    if not -180 <= west <= east <= 180 or not -90 <= south <= north <= 90:
        raise ValueError("多边形坐标超出经纬度范围")
    context.data["polygon"] = polygon


def _polygon_filter(records, params, context):
    polygon = context.data["polygon"]
    return [row for row in records if polygon.covers(Point(row["longitude"], row["latitude"]))]


def _validate_dates(params, provider):
    precision = params["precision"]
    values = []
    for key in ("from", "to"):
        text = params[key]
        if precision == "month":
            if len(text) != 7:
                raise ValueError("月份范围需要使用 YYYY-MM 格式")
            values.append(date.fromisoformat(text + "-01"))
        else:
            parsed = date.fromisoformat(text)
            if text != parsed.isoformat():
                raise ValueError("日期范围需要使用 YYYY-MM-DD 格式")
            values.append(parsed)
    if values[0] > values[1]:
        raise ValueError("开始日期必须早于或等于结束日期")


def _date_parts(row):
    if not _field_reason(row, "captured_at"):
        captured = datetime.fromtimestamp(row["captured_at"] / 1000, tz=timezone.utc)
        return captured.year, captured.month, captured.day
    value = row.get("date") or {}
    return value.get("year", row.get("year")), value.get("month"), value.get("day")


def _date_requirements(row, params, context):
    source_reason = _field_source_reason(row, "date")
    if source_reason:
        return [source_reason]
    try:
        year, month, day = _date_parts(row)
    except (ValueError, OverflowError, OSError):
        return ["missing_or_invalid:captured_at"]
    valid_year = isinstance(year, int) and not isinstance(year, bool) and 1 <= year <= 9999
    valid_month = isinstance(month, int) and not isinstance(month, bool) and 1 <= month <= 12
    if not valid_year or not valid_month:
        return ["missing_or_invalid:date.year_month"]
    if params["precision"] == "day" and (not isinstance(day, int) or isinstance(day, bool) or not 1 <= day <= calendar.monthrange(year, month)[1]):
        return ["missing_or_invalid:date.day"]
    return []


def _date_filter(records, params, context):
    precision = params["precision"]
    result = []
    for row in records:
        year, month, day = _date_parts(row)
        key = f"{year:04d}-{month:02d}" if precision == "month" else f"{year:04d}-{month:02d}-{day:02d}"
        if params["from"] <= key <= params["to"]:
            result.append(row)
    return result


def _load_label_rows(params, context):
    import io

    filename = params["path"]
    content = context.read_file(filename)
    if Path(filename).suffix.lower() == ".csv":
        return list(csv.DictReader(io.StringIO(content, newline="")))
    value = json.loads(content)
    if isinstance(value, dict):
        if value.get("type") == "FeatureCollection":
            value = [feature["properties"] for feature in value["features"]]
        else:
            value = value.get("data", value.get("images", value.get("successResults")))
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError("标签文件需要包含 JSON 数组、data、images 或 CSV 记录")
    return value


def _prepare_labels(params, context):
    matched = {}
    for row in _load_label_rows(params, context):
        key = row.get(params["id_field"])
        if isinstance(key, bool) or not isinstance(key, (str, int)) or not str(key):
            raise ValueError("标签文件包含无效的影像 ID")
        key = str(key)
        if key in matched:
            raise ValueError(f"标签文件包含重复 ID：{key}")
        if params["label_field"] not in row:
            raise ValueError(f"标签文件缺少 {params['label_field']}")
        label = row[params["label_field"]]
        matched[key] = None if label is None or label == "" else str(label)
    context.data["labels"] = matched


def _validate_labels(params, provider):
    allowed = operation_choices(provider, "filter_by_labels", "scope")
    if allowed is not None and params["scope"] not in allowed:
        from source_catalog import catalog as source_catalog
        raise ValueError(f"{source_catalog(provider)['label']} 标签筛选仅支持 {' 或 '.join(allowed)} 范围")


def _label_requirements(row, params, context):
    if params["scope"] == "image" and context.data["labels"].get(row.get("id")) is None:
        return ["missing:external_label"]
    return []


def _labels_filter(records, params, context):
    matched, value = context.data["labels"], params["value"]
    if params["scope"] == "image":
        return [row for row in records if matched[row["id"]] == value]
    groups = defaultdict(dict)
    for row in records:
        if row["id"] in matched:
            groups[row["sequence"]][row["id"]] = matched[row["id"]]
    selected = {key for key, values in groups.items() if len(values) == params["samples_per_sequence"]
                and all(label == value for label in values.values())}
    return [row for row in records if row["sequence"] in selected]


def _copyright_filter(records, params, context):
    text = params["text"].casefold()
    return [row for row in records if text in row["copyright"].casefold()]


def _validate_copyright(params, provider):
    if not params["text"].strip():
        raise ValueError("版权筛选文本不能为空")


def _heading_filter(records, params, context):
    minimum, maximum = params["minimum"], params["maximum"]
    if minimum <= maximum:
        return [row for row in records if minimum <= row["heading"] <= maximum]
    return [row for row in records if row["heading"] >= minimum or row["heading"] <= maximum]


def _dimension_filter(records, params, context):
    return [row for row in records if params["min_width"] <= row["width"] <= params["max_width"]
            and params["min_height"] <= row["height"] <= params["max_height"]]


def _validate_dimensions(params, provider):
    if params["min_width"] > params["max_width"] or params["min_height"] > params["max_height"]:
        raise ValueError("图像尺寸范围的最小值不能大于最大值")


def _keyvalue_number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def _keyvalue_empty(value):
    return value is None or value == "" or value == [] or value == {}


def _keyvalue_match(row, condition):
    value = field_value(row, condition["key"])
    op = condition["op"]
    if op == "empty":
        return _keyvalue_empty(value)
    if op == "not_empty":
        return not _keyvalue_empty(value)
    if _field_reason(row, condition["key"]):
        return False
    target = condition["value"]
    if op in ("contains", "not_contains"):
        contained = str(target).casefold() in str(value).casefold()
        return contained if op == "contains" else not contained
    left, right = _keyvalue_number(value), _keyvalue_number(target)
    if left is not None and right is not None:
        return {"==": left == right, "!=": left != right, ">": left > right,
                ">=": left >= right, "<": left < right, "<=": left <= right}[op]
    if op == "==":
        return str(value) == str(target)
    if op == "!=":
        return str(value) != str(target)
    return False


def _validate_keyvalue(params, provider):
    if params["logic"] not in ("and", "or"):
        raise ValueError("条件关系必须为 and 或 or")
    conditions = params["conditions"]
    if not isinstance(conditions, list) or not conditions:
        raise ValueError("筛选条件需要至少一个条件")
    for index, condition in enumerate(conditions, 1):
        if not isinstance(condition, dict):
            raise ValueError(f"第 {index} 个条件需要使用对象")
        key = condition.get("key")
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"第 {index} 个条件需要提供字段名")
        condition["key"] = key.strip()
        op = condition.get("op")
        if op not in KEYVALUE_OPS:
            raise ValueError(f"第 {index} 个条件使用了不支持的操作符：{op}")
        if op not in KEYVALUE_EMPTY_OPS and condition.get("value") is None:
            raise ValueError(f"第 {index} 个条件需要提供比较值")


def _keyvalue_record_requirements(row, params, context):
    conditions = params["conditions"]
    failures = [None if condition["op"] in KEYVALUE_EMPTY_OPS else _field_reason(row, condition["key"])
                for condition in conditions]
    if params["logic"] == "or" and any(reason is None for reason in failures):
        return []
    return list(dict.fromkeys(reason for reason in failures if reason))


def _keyvalue_filter(records, params, context):
    conditions = params["conditions"]
    if params["logic"] == "or":
        return [row for row in records if any(_keyvalue_match(row, condition) for condition in conditions)]
    return [row for row in records if all(_keyvalue_match(row, condition) for condition in conditions)]


def _prepare_shape(params, context):
    value = json.loads(context.read_file(params["shape_path"]))
    geometries = shape_geometries(value)
    if shape_is_points(geometries):
        points = []
        for geometry in geometries:
            parts = [geometry] if geometry.geom_type == "Point" else geometry.geoms
            points.extend([part.y, part.x] for part in parts)
        context.data["points"] = points
    else:
        context.data["origin"] = shape_origin(geometries)
        context.data["geometry"] = project_shape(unary_union(geometries), context.data["origin"])


def _shape_filter(records, params, context):
    if not records:
        return []
    if "points" in context.data:
        points = context.data["points"]
        if not points:
            return []
        from sklearn.neighbors import BallTree
        tree = BallTree(np.radians(points), metric="haversine")
        counts = tree.query_radius(_coordinates(records), r=params["buffer"] / EARTH_RADIUS, count_only=True)
        kept = counts > 0
    else:
        x, y, _ = grid_index(_coordinates(records), 1.0, context.data["origin"])
        geometry = context.data["geometry"]
        if params["buffer"] > 0:
            geometry = geometry.buffer(params["buffer"], quad_segs=8)
        kept = contains_xy(geometry, x, y)
    if params["mode"] == "exclude":
        kept = ~kept
    return [row for row, keep in zip(records, kept) if keep]


def _spec(key, label, kind="text", **kwargs):
    return dict(key=key, label=label, type=kind, **kwargs)


def _number(key, label, minimum=0, integer=False, maximum=None):
    value = _spec(key, label, "number", min=minimum, integer=integer)
    if maximum is not None:
        value["max"] = maximum
    return value


def validate_selection(params, provider):
    supported = time_precisions(provider)
    if params["time_precision"] not in ("auto", *supported):
        raise ValueError(f"{source_catalog(provider)['label']} 分组时间支持 {' 或 '.join(supported)} 精度")

def grouping(records, params, context):
    relation_data = context.shared
    if params["group_by"] == "sample":
        groups = copy.deepcopy(relation_data.get("sampleResults", []))
        if not groups:
            raise ValueError("当前输入缺少 sampleResults 采样关系，请导入完整采集 JSON")
    else:
        groups = copy.deepcopy(relation_data.get("historyGroups", []))
        groups.extend(history_groups(records, []))
        annotated = defaultdict(list)
        for row in records:
            if isinstance(row.get("history_group"), str) and row["history_group"]:
                annotated[row["history_group"]].append({"panoId": row["id"], "relation": "historic"})
        groups.extend({"groupId": "history_group:" + key, "matches": matches} for key, matches in sorted(annotated.items()))
        merged = {}
        for group in groups:
            existing = merged.setdefault(group["groupId"], dict(group, matches=[]))
            for match in group["matches"]:
                if match not in existing["matches"]:
                    existing["matches"].append(match)
        groups = list(merged.values())
        if not groups:
            raise ValueError("当前输入缺少明确历史关系或 history_group 字段")
    return sorted(groups, key=lambda group: group["groupId"])

def capture_time(row, provider, precision):
    field = time_field(provider)
    if (row.get("field_validity", {}).get(field) is False
            or row.get("field_sources", {}).get(field) in ("default", "probe", "search", "synthetic", "unknown")):
        return None
    if field == "date":
        value = row.get("date") or {}
        year, month, day = value.get("year"), value.get("month"), value.get("day")
        if (not isinstance(year, int) or isinstance(year, bool) or not 1 <= year <= 9999
                or not isinstance(month, int) or isinstance(month, bool) or not 1 <= month <= 12):
            return None
        if precision == "day" and (not isinstance(day, int) or isinstance(day, bool)
                                    or not 1 <= day <= calendar.monthrange(year, month)[1]):
            return None
        stamp = datetime(year, month, day if precision == "day" else 1, tzinfo=timezone.utc)
    else:
        value = row.get("captured_at")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 253402300799999:
            return None
        stamp = datetime.fromtimestamp(value / 1000, tz=timezone.utc)
    if precision == "month":
        start = stamp.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        end = stamp.replace(day=calendar.monthrange(stamp.year, stamp.month)[1], hour=23, minute=59, second=59, microsecond=999000)
        key = stamp.strftime("%Y-%m")
    elif precision == "day":
        start = stamp.replace(hour=0, minute=0, second=0, microsecond=0)
        end = stamp.replace(hour=23, minute=59, second=59, microsecond=999000)
        key = stamp.strftime("%Y-%m-%d")
    else:
        start = end = stamp
        key = round(stamp.timestamp() * 1000)
    return {"key": key, "start": start.timestamp() * 1000, "end": end.timestamp() * 1000}

def group_center(group, lookup, member_ids):
    location = group.get("location")
    if location and coordinates({"location": location}):
        return location, "sample"
    root = lookup.get(group.get("rootPanoId"))
    if root and coordinates(root):
        return coordinates(root), "root"
    points = [coordinates(lookup[key]) for key in member_ids if coordinates(lookup[key])]
    if points:
        return {"lat": sum(point["lat"] for point in points) / len(points),
                "lng": sum(point["lng"] for point in points) / len(points)}, "image_distribution"
    return None, None

def select_group_images(records, params, context):
    groups = grouping(records, params, context)
    lookup = {row["id"]: row for row in records}
    precision = params["time_precision"]
    if precision == "auto":
        precision = native_precision(context.provider)
    reports, selected, membership = [], set(), defaultdict(list)
    related_ids, missing_dates = set(), set()
    for group in groups:
        matches = group["matches"]
        original_ids = sorted({match["panoId"] for match in matches})
        related_ids.update(key for key in original_ids if key in lookup)
        member_ids = sorted({match["panoId"] for match in matches if match["panoId"] in lookup
                             and (params["relations"] == "all" or match["relation"] in ("current", "historic"))})
        center, center_source = group_center(group, lookup, member_ids)
        report = {"groupId": group["groupId"], "sampleId": group.get("sampleId"), "rootPanoId": group.get("rootPanoId"),
                  "center": center, "centerSource": center_source, "inputIds": member_ids, "originalIds": original_ids,
                  "excludedRelationIds": sorted(set(original_ids).intersection(lookup) - set(member_ids)),
                  "excludedInputIds": sorted(set(original_ids) - set(lookup)),
                  "members": [], "selectedIds": [], "selections": [], "pairs": [], "reasons": [], "status": "empty"}
        phases = defaultdict(list)
        for key in member_ids:
            capture = capture_time(lookup[key], context.provider, precision)
            item = {"id": key, "capture": capture, "reasons": []}
            if capture is None:
                item["reasons"].append("missing_or_invalid_date")
                missing_dates.add(key)
                if params["missing_date"] == "error":
                    raise ValueError(f"分组影像 {key} 缺少有效的 {precision} 时间")
            else:
                phases[capture["key"]].append(key)
            point = coordinates(lookup[key])
            item["coordinates"] = point
            item["distanceMeters"] = distance(center, point) if center and point else None
            report["members"].append(item)
        report["phaseCount"] = len(phases)
        member_info = {item["id"]: item for item in report["members"]}
        if not phases:
            report["reasons"].append("no_current_members" if not member_ids else "no_valid_dates")
            reports.append(report)
            continue
        keys = sorted(phases)
        roles = ("oldest", "newest") if params["selection"] == "both" else (params["selection"],)
        candidates = {role: list(phases[keys[0] if role == "oldest" else keys[-1]]) for role in roles}
        single = len(keys) == 1 and params["selection"] == "both"
        if single and params["single_phase"] == "exclude":
            report.update(status="single_phase", reasons=["single_phase_excluded"])
            reports.append(report)
            continue
        if params["selection"] == "both" and not single:
            pairs = []
            for oldest in candidates["oldest"]:
                for newest in candidates["newest"]:
                    first, last = member_info[oldest], member_info[newest]
                    gap = (last["capture"]["start"] - first["capture"]["end"]) / 86400000
                    first_point, last_point = coordinates(lookup[oldest]), coordinates(lookup[newest])
                    separation = distance(first_point, last_point) if first_point and last_point else None
                    reasons = []
                    if gap < params["min_time_gap_days"]:
                        reasons.append("insufficient_time_gap")
                    if params["max_distance_meters"] > 0:
                        if separation is None:
                            reasons.append("missing_pair_coordinates")
                        elif separation > params["max_distance_meters"]:
                            reasons.append("pair_distance_exceeded")
                    pair = {"oldestId": oldest, "newestId": newest, "distanceMeters": separation,
                            "minimumGapDays": round(gap, 6), "accepted": not reasons, "reasons": reasons}
                    report["pairs"].append(pair)
                    if not reasons:
                        pairs.append(pair)
            if params["ties"] == "nearest" and pairs:
                pairs = [pair for pair in pairs if all(member_info[pair[key]]["distanceMeters"] is not None
                                                       for key in ("oldestId", "newestId"))]
                if pairs:
                    pairs = [min(pairs, key=lambda pair: (sum(member_info[pair[key]]["distanceMeters"]
                              for key in ("oldestId", "newestId")), pair["oldestId"], pair["newestId"]))]
            accepted_pairs = {(pair["oldestId"], pair["newestId"]) for pair in pairs}
            for pair in report["pairs"]:
                pair["selected"] = (pair["oldestId"], pair["newestId"]) in accepted_pairs
            candidates = {role: sorted({pair[role + "Id"] for pair in pairs}) for role in roles}
        elif params["ties"] == "nearest":
            for role, ids in candidates.items():
                located = [key for key in ids if member_info[key]["distanceMeters"] is not None]
                candidates[role] = [min(located, key=lambda key: (member_info[key]["distanceMeters"], key))] if located else []
        for role, ids in candidates.items():
            for key in ids:
                report["selections"].append({"id": key, "role": role, "reason": role + "_capture",
                                              "capture": member_info[key]["capture"]["key"]})
                membership[key].append({"groupId": group["groupId"], "role": role})
        report["selectedIds"] = sorted({item["id"] for item in report["selections"]})
        selected.update(report["selectedIds"])
        report["status"] = "single_phase_kept" if single else "selected" if report["selectedIds"] else "unpaired"
        if not report["selectedIds"]:
            report["reasons"].append("no_eligible_pair" if params["selection"] == "both" else "missing_selection_coordinates")
        for item in report["members"]:
            item["selected"] = item["id"] in report["selectedIds"]
            if not item["selected"] and not item["reasons"]:
                item["reasons"].append("not_selected_by_group_rule")
        reports.append(report)
    missing_relations = sorted(set(lookup) - related_ids)
    summary = {"groupCount": len(reports), "selectedGroupCount": sum(bool(item["selectedIds"]) for item in reports),
               "selectedImageCount": len(selected), "selectionCount": sum(len(item["selectedIds"]) for item in reports),
               "missingDateCount": len(missing_dates), "missingRelationCount": len(missing_relations),
               "singlePhaseCount": sum(item.get("phaseCount") == 1 for item in reports),
               "unpairedGroupCount": sum(item["status"] in ("unpaired", "single_phase") for item in reports),
               "pairCount": sum(len(item["pairs"]) for item in reports),
               "acceptedPairCount": sum(pair.get("selected", False) for item in reports for pair in item["pairs"]),
               "statuses": dict(sorted(Counter(item["status"] for item in reports).items())), "timePrecision": precision}
    context.report["groupSummary"] = summary
    document = context.artifacts.setdefault("groups", {"version": 1, "steps": []})
    document["steps"].append({"stepIndex": context.step_index, "parameters": copy.deepcopy(params), "summary": summary,
                              "missingRelationIds": missing_relations, "missingDateIds": sorted(missing_dates), "groups": reports})
    return [dict(lookup[key], selected_group_ids=sorted({item["groupId"] for item in membership[key]}),
                 selection_roles=sorted({item["role"] for item in membership[key]}), group_selections=membership[key])
            for key in sorted(selected)]


def _validate_group_inputs(records, params, context):
    has_history = (context.shared.get("historyGroups") or history_groups(records, [])
                   or any(row.get("history_group") for row in records))
    if params["group_by"] == "history" and not has_history and context.step_index > 1:
        return "requires_prior_step_output"
    grouping(records, params, context)
    return "input_relations_valid"


def register_operations(register, labels):
    def _builtin(name, execute, *, requires=None, required_fields=(), **options):
        fields = options.pop("fields", ())
        return OperationV2(name=name, labels=labels[name], execute=execute,
                           requires=required_fields if requires is None else requires,
                           required_fields=required_fields, _legacy_fields=fields, **options)

    seed = _number("seed", "随机种子", -9007199254740991, True, 9007199254740991)
    spatial = ("latitude", "longitude")
    definitions = [
        _builtin("filter_image_type",
                  lambda rows, params, context: [row for row in rows if row["is_pano"] == (params["image_type"] == "panorama")],
                  required_fields=("is_pano",), defaults={"image_type": "panorama"},
                  fields=(_spec("image_type", "影像类型", "choice", choices=["panorama", "perspective"], choiceLabels={"panorama": "全景影像", "perspective": "普通影像"}),)),
        _builtin("random_sample", _sample,
                  defaults={"mode": "fraction", "frac": 0.3, "count": 100, "seed": 42},
                  fields=(_spec("mode", "抽样方式", "choice", choices=["fraction", "count"], choiceLabels={"fraction": "按比例", "count": "按数量"}),
                          dict(_number("frac", "抽样比例", 0, maximum=1), visibleWhen={"mode": "fraction"}),
                          dict(_number("count", "抽样数量", 1, True), visibleWhen={"mode": "count"}), seed), validate=_validate_random_sample),
        _builtin("normalize_fields", _normalize_fields),
        _builtin("deduplicate", _deduplicate),
        _builtin("remove_missing_fields", _identity,
                  defaults={"required_fields": ["captured_at", "latitude", "longitude"]}, fields=(_spec("required_fields", "必需字段", "list"),),
                  validate=_validate_required, requirements=lambda params, provider: params["required_fields"]),
        _builtin("only_pano",
                  lambda rows, params, context: [row for row in rows if row["is_pano"]], required_fields=("is_pano",)),
        _builtin("only_perspective",
                  lambda rows, params, context: [row for row in rows if not row["is_pano"]], required_fields=("is_pano",)),
        _builtin("filter_year", _filter_year, requires=("time.year",),
                  required_fields=("year",), defaults={"years": [2024, 2025, 2026]}, fields=(_spec("years", "拍摄年份", "list", itemType="integer"),), validate=_validate_years),
        _builtin("filter_date_range", _date_filter, requires=("time",),
                  defaults={"precision": "month", "from": "2020-01", "to": "2026-12"},
                  fields=(_spec("precision", "日期精度", "choice", choices=["month", "day"]), _spec("from", "开始日期"), _spec("to", "结束日期")),
                  validate=_validate_dates, record_requirements=_date_requirements),
        _builtin("filter_by_polygon", _polygon_filter, requires=("geometry.point",),
                  required_fields=spatial, defaults={"polygon": {"type": "Polygon", "coordinates": []}},
                  fields=(_spec("polygon", "范围 GeoJSON", "json"),), prepare=_prepare_polygon),
        _builtin("filter_by_csv_points", _near_points, requires=("geometry.point",),
                  required_fields=spatial, defaults={"csv_path": "", "radius": 20, "latitude_field": "latitude", "longitude_field": "longitude"},
                  fields=(_spec("csv_path", "参考点 CSV", "file"), _number("radius", "距离（米）", 0.000001), _spec("latitude_field", "纬度字段"), _spec("longitude_field", "经度字段")), prepare=_prepare_points),
        _builtin("filter_by_interval", _spatial_sample, requires=("geometry.point",),
                  required_fields=spatial, defaults={"interval": 50}, fields=(_number("interval", "距离参数（米）", 0.000001),),
                  description="使用 DBSCAN，每个距离连通分组保留一条；邻域半径为距离参数的一半。"),
        _builtin("filter_by_point_distance", _point_distance_filter, requires=("geometry.point",),
                  required_fields=spatial, defaults={"latitude": 0, "longitude": 0, "radius": 50, "mode": "include"},
                  fields=(_number("latitude", "中心点纬度", -90, False, 90), _number("longitude", "中心点经度", -180, False, 180),
                          _number("radius", "距离（米）", 0.000001),
                          _spec("mode", "保留方式", "choice", choices=["include", "exclude"], choiceLabels={"include": "保留范围内", "exclude": "排除范围内"})),
                  description="使用单点 haversine 距离筛选；include 保留半径内影像，exclude 排除半径内影像。"),
        _builtin("resample_grid", _resample_grid, requires=("geometry.point",),
                  required_fields=spatial, defaults={"spacing": 50, "origin": "auto", "origin_latitude": 0, "origin_longitude": 0, "keep": "first"},
                  fields=(_number("spacing", "网格间距（米）", 0.000001),
                          _spec("origin", "原点方式", "choice", choices=["auto", "manual"], choiceLabels={"auto": "数据均值", "manual": "手动指定"}),
                          dict(_number("origin_latitude", "原点纬度", -90, False, 90), visibleWhen={"origin": "manual"}),
                          dict(_number("origin_longitude", "原点经度", -180, False, 180), visibleWhen={"origin": "manual"}),
                          _spec("keep", "保留方式", "choice", choices=["first", "newest", "center"], choiceLabels={"first": "按 ID 首个", "newest": "时间最新", "center": "距格内图片分布中心最近"})),
                  requirements=_resample_requirements, record_requirements=_resample_record_requirements,
                  description="使用等距局部平面近似按网格分组，每格保留一条；keep=newest 需要影像时间。"),
        _builtin("select_group_images", select_group_images, requires=("time",),
                  defaults={"group_by": "sample", "selection": "newest", "relations": "root_history", "time_precision": "auto",
                            "ties": "all", "max_distance_meters": 0, "min_time_gap_days": 0, "single_phase": "exclude", "missing_date": "exclude"},
                  fields=(_spec("group_by", "分组来源", "choice", choices=["sample", "history"]),
                          _spec("selection", "选择时间", "choice", choices=["newest", "oldest", "both"]),
                          _spec("relations", "关系范围", "choice", choices=["root_history", "all"]),
                          _spec("time_precision", "时间精度", "choice", choices=["auto", "month", "day", "timestamp"]),
                          _spec("ties", "同时间影像", "choice", choices=["all", "nearest"]),
                          _number("max_distance_meters", "配对最大距离（米，0 表示不限制）", 0),
                          _number("min_time_gap_days", "配对最小时间间隔（天）", 0),
                          _spec("single_phase", "单个时相处理", "choice", choices=["exclude", "keep"]),
                          _spec("missing_date", "缺少日期处理", "choice", choices=["exclude", "error"])),
                  validate=validate_selection, validate_batch=_validate_group_inputs,
                  description="按明确采样或历史关系选择最新、最早或成对影像，保存全部分组选择原因；Google 自动按月份，Mapillary 自动按时间戳。"),
        _builtin("analyze_history", _analyze_history, requires=("geometry.point", "time"),
                  required_fields=spatial, defaults={"radius": 15, "min_captures": 2, "mode": "mark"},
                  fields=(_number("radius", "邻域半径（米）", 0.000001), _number("min_captures", "最小时相数", 1, True),
                          _spec("mode", "输出方式", "choice", choices=["mark", "history_only", "latest_only"],
                                choiceLabels={"mark": "标注全部", "history_only": "仅历史组", "latest_only": "仅最新时相"})),
                  requirements=_history_requirements, record_requirements=_history_record_requirements,
                  description="使用 DBSCAN 按邻域半径（无 1/2 换算）聚类同一位置，按年月日时相统计；达标组标注 history_group、history_count、history_span_days、history_newest。"),
        _builtin("analyze_density", _analyze_density, requires=("geometry.point",),
                  required_fields=spatial, defaults={"spacing": 50, "mode": "mark", "min_count": 2},
                  fields=(_number("spacing", "网格间距（米）", 0.000001),
                          _spec("mode", "输出方式", "choice", choices=["mark", "dense", "sparse"],
                                choiceLabels={"mark": "标注全部", "dense": "仅密集网格", "sparse": "仅稀疏网格"}),
                          _number("min_count", "最小计数", 1, True)),
                  description="使用与网格重采样一致的局部平面近似分格，标注 density_cell、density_count、density_per_km2；dense/sparse 按 min_count 过滤。"),
        _builtin("split_by_time", _split_time, requires=("time",),
                  defaults={"unit": "year"},
                  fields=(_spec("unit", "时间单位", "choice", choices=["year", "month"], choiceLabels={"year": "按年", "month": "按年月"}),),
                  requirements=_history_requirements, record_requirements=_split_time_record_requirements,
                  split_field="time_group",
                  description="按影像时间标注 time_group（Google 用 date、Mapillary 用 captured_at）；unit=year 使用四位年份，unit=month 使用 YYYY-MM；仅标注组键，不删除记录。"),
        _builtin("split_by_grid", _split_grid, requires=("geometry.point",),
                  required_fields=spatial, defaults={"spacing": 50}, fields=(_number("spacing", "网格间距（米）", 0.000001),),
                  split_field="grid_group",
                  description="使用与网格重采样一致的局部平面近似按间距（米）分格，标注 grid_group（gx:gy）；仅标注组键，不删除记录。"),
        _builtin("sample_by_frac", _sample,
                  defaults={"frac": 0.3, "seed": 42}, fields=(_number("frac", "抽样比例", 0.000001), seed), validate=_validate_fraction),
        _builtin("sample_count", _sample,
                  defaults={"count": 100, "seed": 42}, fields=(_number("count", "抽样数量", 1, True), seed)),
        _builtin("sample_by_sequence", _sample_sequence,
                  required_fields=("sequence",), defaults={"sample_per_sequence": 3, "seed": 42}, fields=(_number("sample_per_sequence", "每条 sequence 数量", 1, True), seed)),
        _builtin("filter_by_random_sequence", _sample_sequence,
                  required_fields=("sequence",), defaults={"keep_count": 10, "seed": 42}, fields=(_number("keep_count", "sequence 数量", 1, True), seed)),
        _builtin("filter_by_sequence_txt", _sequence_list,
                  required_fields=("sequence",), defaults={"txt_path": ""}, fields=(_spec("txt_path", "sequence 清单", "file"),), prepare=_prepare_list),
        _builtin("filter_by_ids", _id_list,
                  defaults={"txt_path": "", "mode": "include"}, fields=(_spec("txt_path", "影像 ID 清单", "file"), _spec("mode", "保留方式", "choice", choices=["include", "exclude"])), prepare=_prepare_list),
        _builtin("filter_by_labels", _labels_filter,
                  defaults={"path": "", "id_field": "matched_id", "label_field": "response", "value": "A", "scope": "image", "samples_per_sequence": 3},
                  fields=(_spec("path", "标签文件", "file"), _spec("id_field", "影像 ID 字段"), _spec("label_field", "标签字段"), _spec("value", "保留标签"),
                          _spec("scope", "筛选范围", "choice", choices=["image", "sequence"]), _number("samples_per_sequence", "每条 sequence 标签数量", 1, True)),
                  validate=_validate_labels, prepare=_prepare_labels, requirements=lambda params, provider: ["sequence"] if params["scope"] == "sequence" else [], record_requirements=_label_requirements),
        _builtin("filter_copyright", _copyright_filter,
                  required_fields=("copyright",), defaults={"text": ""}, fields=(_spec("text", "版权文本"),), validate=_validate_copyright),
        _builtin("filter_capture_type",
                  lambda rows, params, context: [row for row in rows if field_value(row, "captureType") == params["capture_type"]], required_fields=("captureType",),
                  defaults={"capture_type": "current"}, fields=(_spec("capture_type", "发现类型", "choice", choices=["current", "historic", "adjacent"]),),
                  description="使用已记录的发现类型；current 表示接口发现时的当前影像。"),
        _builtin("filter_heading", _heading_filter,
                  required_fields=("heading",), defaults={"minimum": 0, "maximum": 360}, fields=(_number("minimum", "起始朝向", 0, False, 360), _number("maximum", "结束朝向", 0, False, 360)),
                  description="需要真实朝向值；起始值大于结束值时，选择跨越 0 度的范围。"),
        _builtin("filter_dimensions", _dimension_filter,
                  required_fields=("width", "height"), defaults={"min_width": 1, "max_width": 100000, "min_height": 1, "max_height": 100000},
                  fields=(_number("min_width", "最小宽度", 1, True), _number("max_width", "最大宽度", 1, True), _number("min_height", "最小高度", 1, True), _number("max_height", "最大高度", 1, True)),
                  validate=_validate_dimensions, description="按照元信息中的图像尺寸筛选；Google 尺寸对应记录中的 zoom。"),
        _builtin("filter_by_keyvalue", _keyvalue_filter,
                  defaults={"logic": "and", "conditions": []},
                  fields=(_spec("logic", "条件关系", "choice", choices=["and", "or"], choiceLabels={"and": "全部满足", "or": "任一满足"}),
                          _spec("conditions", "筛选条件", "json")),
                  validate=_validate_keyvalue, record_requirements=_keyvalue_record_requirements,
                  description="使用字段键、操作符与比较值筛选记录；and 需要全部条件满足，or 需要任一条件满足。contains/not_contains 使用不区分大小写的子串匹配；empty/not_empty 匹配空值，缺失字段视为空。数值比较在两侧均可数值化时按数值，否则 ==/!= 按字符串比较，范围比较不匹配。"),
        _builtin("filter_by_shape", _shape_filter, requires=("geometry.point",),
                  required_fields=spatial, defaults={"shape_path": "", "buffer": 0, "mode": "include"},
                  fields=(_spec("shape_path", "形状 GeoJSON", "file"), _number("buffer", "缓冲距离（米）", 0),
                          _spec("mode", "保留方式", "choice", choices=["include", "exclude"],
                                choiceLabels={"include": "保留形状范围内", "exclude": "排除形状范围内"})),
                  prepare=_prepare_shape,
                  description="使用 GeoJSON 形状筛选影像；点状形状使用球面距离，线/面形状使用以形状质心为原点的局部平面近似与米制缓冲。include 保留形状（含缓冲）内影像，exclude 排除形状（含缓冲）内影像。"),
    ]
    for operation in definitions:
        register(operation)
