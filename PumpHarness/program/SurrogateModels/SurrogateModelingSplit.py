"""Lightweight case discovery and reproducible split planning shared by main and UI.

Planning reads geometry JSON only; CFD interpolation starts after membership is fixed.
One case is a complete flow field, never a random subset of its spatial grid points.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "val", "test")


def default_split_config() -> dict[str, Any]:
    return {
        "mode": "ratio",  # ratio / manual / manifest / all_train
        "train_ratio": 0.8,
        "val_ratio": 0.1,
        "test_ratio": 0.1,
        "seed": 42,
        "group_by": "blade",  # blade: same geometry stays together; folder: case-wise
        "recursive": False,
        "train_folders": [],
        "val_folders": [],
        "test_folders": [],
        "manifest_path": None,
    }


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def path_key(value: str | Path) -> str:
    return str(resolve_path(value)).casefold()


def discover_case_folders(folders: Sequence[str | Path], *, recursive: bool = False) -> list[Path]:
    result: list[Path] = []
    seen: set[str] = set()
    for value in folders:
        path = resolve_path(value)
        if path.name.lower() == "blade_params.json":
            path = path.parent
        if recursive:
            matches = sorted(path.rglob("blade_params.json"), key=lambda item: str(item).casefold())
        elif (path / "blade_params.json").is_file():
            matches = [path / "blade_params.json"]
        else:
            matches = sorted(path.rglob("blade_params.json"), key=lambda item: str(item).casefold())
            if len(matches) > 1:
                raise ValueError(f"{path} 包含多个案例，请启用递归扫描或逐行指定案例目录。")
        if not matches:
            raise ValueError(f"未找到 blade_params.json：{path}")
        for blade in matches:
            folder = blade.parent.resolve()
            key = path_key(folder)
            if key not in seen:
                result.append(folder)
                seen.add(key)
    if not result:
        raise ValueError("请至少提供一个包含 blade_params.json 的案例目录。")
    return result


def geometry_digest(folder: str | Path) -> str:
    data = json.loads((resolve_path(folder) / "blade_params.json").read_text(encoding="utf-8-sig"))
    if "global_parameters" not in data or "blade_layers" not in data:
        raise ValueError(f"叶型 JSON 缺少 global_parameters 或 blade_layers：{folder}")

    def normalize(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return value

    # Generation timestamps and other provenance fields are not geometry.
    geometry = normalize({key: data[key] for key in ("global_parameters", "blade_layers")})
    return hashlib.sha256(json.dumps(geometry, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def allocate_group_counts(count: int, ratios: Sequence[float]) -> list[int]:
    values = [float(value) for value in ratios]
    if len(values) != 3 or any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("训练、验证、测试比例必须是三个有限非负数。")
    if values[0] <= 0 or not math.isclose(sum(values), 1.0, abs_tol=1e-8):
        raise ValueError("训练比例必须大于 0，三个比例之和必须等于 1。")
    active = [index for index, value in enumerate(values) if value > 0]
    if count < len(active):
        raise ValueError(f"只有 {count} 个独立分组，无法分给 {len(active)} 个非空集合；请调整比例或选择全部训练。")
    quotas = [count * value for value in values]
    counts = [math.floor(value) for value in quotas]
    order = sorted(active, key=lambda index: (-(quotas[index] - counts[index]), index))
    for index in order[:count - sum(counts)]:
        counts[index] += 1
    for index in active:
        if counts[index] == 0:
            donor = max((item for item in active if counts[item] > 1), key=lambda item: counts[item] - quotas[item])
            counts[donor] -= 1
            counts[index] = 1
    return counts


def plan_dataset_split(
    folders: Sequence[str | Path],
    config: Mapping[str, Any] | None = None,
    *,
    saved_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    settings = {**default_split_config(), **dict(config or {})}
    mode = settings["mode"]
    if mode not in {"ratio", "manual", "manifest", "all_train"}:
        raise ValueError(f"未知划分模式：{mode}")
    group_by = settings["group_by"]
    if group_by not in {"blade", "folder"}:
        raise ValueError("group_by 必须为 blade 或 folder。")
    manifest = saved_manifest
    if mode == "manifest":
        if not settings.get("manifest_path"):
            raise ValueError("请填写 dataset_split.json 路径。")
        manifest = json.loads(resolve_path(settings["manifest_path"]).read_text(encoding="utf-8"))
    if manifest is not None:
        group_by = manifest["group_by"]
        if not folders:
            folders = [item["folder"] for item in manifest["records"]]
    manual: dict[str, list[Path]] = {}
    if mode == "manual" and manifest is None:
        for split in SPLITS:
            values = settings[f"{split}_folders"]
            manual[split] = discover_case_folders(values, recursive=settings["recursive"]) if values else []
        if not folders:
            folders = [path for split in SPLITS for path in manual[split]]

    resolved = discover_case_folders(folders, recursive=settings["recursive"])
    records = [
        {"folder": str(folder), "blade_params": str(folder / "blade_params.json"), "geometry_sha256": geometry_digest(folder)}
        for folder in resolved
    ]
    groups: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        group = record["geometry_sha256"] if group_by == "blade" else path_key(record["folder"])
        record["group_id"] = group
        groups.setdefault(group, []).append(index)
    assignment: dict[str, str] = {}
    if manifest is not None:
        saved = {path_key(item["folder"]): item for item in manifest["records"]}
        current = {path_key(item["folder"]) for item in records}
        if len(saved) != len(manifest["records"]) or current != set(saved):
            raise ValueError("当前案例目录与保存的划分清单不一致；增加数据后请生成新的划分用于新训练。")
        for record in records:
            old = saved[path_key(record["folder"])]
            if old["geometry_sha256"] != record["geometry_sha256"]:
                raise ValueError(f"叶型内容与划分清单不一致：{record['folder']}")
            assignment[path_key(record["folder"])] = old["split"]
    elif mode == "manual":
        for split, members in manual.items():
            for folder in members:
                key = path_key(folder)
                if key in assignment:
                    raise ValueError(f"同一目录被分配到多个集合：{folder}")
                assignment[key] = split
        if set(assignment) != {path_key(record["folder"]) for record in records}:
            raise ValueError("手工划分必须恰好覆盖案例列表中的全部目录，不能遗漏或额外添加。")
    else:
        ratios = [settings[f"{split}_ratio"] for split in SPLITS] if mode == "ratio" else [1.0, 0.0, 0.0]
        counts = allocate_group_counts(len(groups), ratios)
        group_ids = sorted(groups)
        random.Random(int(settings["seed"])).shuffle(group_ids)
        offset = 0
        for split, count in zip(SPLITS, counts):
            for group in group_ids[offset:offset + count]:
                for index in groups[group]:
                    assignment[path_key(records[index]["folder"])] = split
            offset += count

    for record in records:
        record["split"] = assignment[path_key(record["folder"])]
        if record["split"] not in SPLITS:
            raise ValueError("划分清单包含未知集合。")
    for members in groups.values():
        if len({records[index]["split"] for index in members}) != 1:
            raise ValueError("同一叶型分组被分到多个集合，请将该组全部目录放入同一集合。")
    if not any(item["split"] == "train" for item in records):
        raise ValueError("训练集不能为空。")
    return {
        "version": 1,
        "mode": manifest.get("mode", "manifest") if manifest is not None else mode,
        "group_by": group_by,
        "seed": manifest.get("seed", 42) if manifest is not None else int(settings["seed"]),
        "ratios": manifest.get("ratios") if manifest is not None else (
            [settings[f"{split}_ratio"] for split in SPLITS] if mode == "ratio" else None
        ),
        "counts": {split: sum(item["split"] == split for item in records) for split in SPLITS},
        "group_counts": {split: len({item["group_id"] for item in records if item["split"] == split}) for split in SPLITS},
        "records": records,
    }
