"""Curate immutable benchmark workloads and their independently archived series."""

import hashlib
import json
import time
import uuid

from .benchmark import validate_workload
from .store import Conflict, encode

ACTIONS = {
    "workload_list": "read",
    "workload_history": "read",
    "workload_preview": "read",
    "workload_save": "write",
    "workload_archive": "write",
    "workload_restore": "write",
    "workload_export": "read",
}


def _digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def _series_id(workload):
    return workload.get("series_id") or "series:" + workload["id"]


def _load(store):
    """Include workloads created through the original benchmark API."""
    versions = store.list("benchmark_workload")
    series = {item["id"]: item for item in store.list("workload_series")}
    result = {}
    for item in versions:
        sid = _series_id(item)
        if sid not in result:
            result[sid] = []
        result[sid].append(item)
    rows = []
    for sid, items in result.items():
        items.sort(key=lambda w: (w.get("version", 1), w["created"], w["id"]))
        meta = series.get(sid, {})
        head = next((w for w in items if w["id"] == meta.get("head_id")), items[-1])
        rows.append(
            {
                "series_id": sid,
                "head_id": head["id"],
                "archived": meta.get("archived", False),
                "current": head,
                "version_count": len(items),
                "versions": list(reversed(items)),
            }
        )
    return sorted(
        rows, key=lambda r: (r["current"]["created"], r["head_id"]), reverse=True
    )


def _lookup(store, uid):
    for row in _load(store):
        if uid == row["series_id"] or any(w["id"] == uid for w in row["versions"]):
            return row
    raise ValueError(f"Unknown workload {uid}")


def _tags(tags):
    if tags is None:
        return []
    if not isinstance(tags, list) or len(tags) > 50:
        raise ValueError("Workload tags must be a list of up to 50 labels")
    result = []
    for tag in tags:
        if not isinstance(tag, str) or not tag.strip() or len(tag.strip()) > 80:
            raise ValueError("Each workload tag must be text of 1 to 80 characters")
        tag = tag.strip()
        if tag.casefold() not in {x.casefold() for x in result}:
            result.append(tag)
    return result


def _preview(store, p):
    workload = validate_workload(p)
    if len(workload["name"]) > 200:
        raise ValueError("Workload name must be at most 200 characters")
    workload["tags"] = _tags(p.get("tags", []))
    if p.get("provenance") is not None:
        if not isinstance(p["provenance"], dict):
            raise ValueError("Workload provenance must be an object")
        workload["provenance"] = p["provenance"]
    for case in workload["cases"]:
        for key in ("timeout", "max_new_tokens", "max_turns"):
            value = case.get(key)
            if value is not None and (
                type(value) is not int or value < 1 or value > 2**31 - 1
            ):
                raise ValueError(f"Case {case['id']} requires a positive integer {key}")
    # Reproducible inputs stay valid JSON, including every case's extra fields.
    try:
        encode(workload)
    except (TypeError, ValueError) as exc:
        raise ValueError("Workload must contain valid JSON") from exc
    parent = p.get("id") or None
    row = _lookup(store, parent) if parent else None
    if row and (row["head_id"] != parent or row["archived"]):
        raise Conflict("Select the current, active workload version before saving")
    version = (len(row["versions"]) + 1) if row else 1
    data = {
        "workload": workload,
        "parent_id": parent,
        "series_id": row["series_id"] if row else None,
        "version": version,
        "case_count": len(workload["cases"]),
        "measured": sum(
            c.get("phase", "measured") == "measured" for c in workload["cases"]
        ),
        "warmup": sum(
            c.get("phase", "measured") == "warmup" for c in workload["cases"]
        ),
    }
    return {"plan": data, "digest": _digest(data)}


def _save(store, p):
    review = _preview(store, p)
    if p.get("digest") != review["digest"]:
        raise Conflict("Workload changed since preview. Review it again.")
    plan = review["plan"]
    uid = uuid.uuid4().hex
    sid = plan["series_id"] or "series:" + uid
    now = time.time()
    record = dict(
        plan["workload"],
        id=uid,
        kind="benchmark_workload",
        created=now,
        series_id=sid,
        version=plan["version"],
        parent_id=plan["parent_id"],
        content_digest=_digest(plan["workload"]),
    )
    metadata = dict(
        id=sid,
        kind="workload_series",
        created=now,
        head_id=uid,
        archived=False,
        updated=now,
    )
    with store.db(True) as db:
        existing = db.execute(
            "SELECT data FROM records WHERE id=? AND kind='workload_series'", (sid,)
        ).fetchone()
        if existing:
            previous = json.loads(existing[0])
            if previous["head_id"] != plan["parent_id"] or previous.get("archived"):
                raise Conflict("Workload changed since preview. Review it again.")
            metadata["created"] = previous["created"]
        elif plan["parent_id"] and sid != "series:" + plan["parent_id"]:
            raise Conflict("Workload changed since preview. Review it again.")
        db.execute(
            "INSERT INTO records VALUES(?,?,?,?)",
            (uid, record["kind"], now, encode(record)),
        )
        db.execute(
            "INSERT OR REPLACE INTO records VALUES(?,?,?,?)",
            (sid, metadata["kind"], metadata["created"], encode(metadata)),
        )
    return record


def handle(store, action, p):
    if action == "workload_list":
        rows = _load(store)
        return {
            "items": [{k: v for k, v in row.items() if k != "versions"} for row in rows]
        }
    if action == "workload_history":
        return _lookup(store, p["id"])
    if action == "workload_preview":
        return _preview(store, p)
    if action == "workload_save":
        return _save(store, p)
    if action in ("workload_archive", "workload_restore"):
        row = _lookup(store, p["id"])
        archived = action == "workload_archive"
        # A series is metadata only. Experiment plans continue to reference
        # the exact immutable benchmark_workload row they froze.
        now = time.time()
        old = next(
            (x for x in store.list("workload_series") if x["id"] == row["series_id"]),
            {},
        )
        store.put(
            "workload_series",
            {
                "head_id": row["head_id"],
                "archived": archived,
                "updated": now,
                **({"created": old["created"]} if old else {}),
            },
            row["series_id"],
        )
        return {
            "series_id": row["series_id"],
            "head_id": row["head_id"],
            "archived": archived,
        }
    if action == "workload_export":
        item = store.get(p["id"], "benchmark_workload")
        return {
            "format": "lorafactory.workload",
            "format_version": 1,
            "name": item["name"],
            "mode": item.get("mode", "custom_prompt"),
            "cases": item["cases"],
            "tags": item.get("tags", []),
            "source": {
                "id": item["id"],
                "series_id": _series_id(item),
                "version": item.get("version", 1),
                "digest": _digest(item["cases"]),
                **{
                    key: item[key]
                    for key in ("origin", "release", "split", "source_digest")
                    if key in item
                },
                **(
                    {"provenance": item["provenance"]} if item.get("provenance") else {}
                ),
            },
        }
    raise ValueError("Unknown workload action")
