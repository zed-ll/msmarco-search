"""从真实 qrels 与 BM25 run 流式构造可恢复的 hard-negative triples。

MS MARCO 全量训练 run 约 8,087 万行，绝不能用 ``load_trec_run`` 一次性装入
Python 字典。本模块将流程拆成两段：先顺序扫描 TREC run，生成只含 ID 的
plan 分片；再汇总所需 pid，只扫描一次 collection，写入文本 triples 分片。
每个分片先写 ``.partial``，完成后原子 rename，因此中断不会产出假“完成”样本。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Iterator

from .io import fetch_passages_by_id, iter_grouped_trec_run, load_pairs, load_qrels, require_file


FORMAT_VERSION = 1
NEGATIVE_SOURCE = "bm25_topk_not_in_qrels"


def _file_signature(path: str | Path) -> dict[str, Any]:
    """记录输入文件身份，恢复时阻止把不同 run/qrels 混进同一输出目录。"""
    p = require_file(path)
    stat = p.stat()
    return {"path": str(p.resolve()), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """原子写 metadata/state；中断时只会留下可忽略的 ``.partial``。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    partial.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def _atomic_write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """写一个 JSONL 分片并返回记录数，只有完整写完才发布最终文件名。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    written = 0
    with partial.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    partial.replace(path)
    return written


def _iter_jsonl(path: Path, *, label: str) -> Iterator[dict[str, Any]]:
    """带路径、行号的 JSONL 读取器，遇到损坏分片时明确失败。"""
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{label} {path}:{line_no} 不是合法 JSONL。") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{label} {path}:{line_no} 应为 JSON 对象。")
            yield row


def _part_path(directory: Path, index: int) -> Path:
    return directory / f"part-{index:05d}.jsonl"


def _sorted_parts(directory: Path) -> list[Path]:
    return sorted(directory.glob("part-*.jsonl"))


def _load_state(path: Path, expected_source: dict[str, Any], *, resume: bool, phase: str) -> dict[str, Any]:
    """读取或创建阶段状态，并阻止不同输入文件的危险混用。"""
    if path.exists():
        if not resume:
            raise FileExistsError(f"发现已有 {phase} 状态文件：{path}。确认输入相同后请显式传 --resume。")
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{phase} 状态文件损坏：{path}") from exc
        if state.get("format_version") != FORMAT_VERSION or state.get("source") != expected_source:
            raise ValueError(
                f"{phase} 的输入签名与已有状态不一致。请使用一个新的 output-dir，"
                "不要把不同 BM25 run/qrels 的结果混在一起。"
            )
        return state
    return {
        "format_version": FORMAT_VERSION,
        "phase": phase,
        "source": expected_source,
        "records": 0,
        "completed_parts": [],
        "complete": False,
    }


def _build_source_signature(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "queries": _file_signature(args.queries),
        "qrels": _file_signature(args.qrels),
        "collection": _file_signature(args.collection),
        "run": _file_signature(args.run),
        "negatives_per_query": args.negatives_per_query,
        "positive_min_rel": args.positive_min_rel,
        "negative_source": NEGATIVE_SOURCE,
    }


def _plan_for_query(
    qid: str,
    ranked: list[tuple[str, float]],
    *,
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    negatives_per_query: int,
    positive_min_rel: int,
) -> tuple[dict[str, Any] | None, bool]:
    """为一个 qid 选择稳定的正例与 BM25 hard negatives。

    第二个返回值表示该 qid 是否因候选负例不足被跳过。query/qrels 不相交
    不计入该统计，因为它们不属于当前训练标注集合。
    """
    judged = qrels.get(qid)
    if qid not in queries or not judged:
        return None, False
    positives = sorted(pid for pid, rel in judged.items() if rel >= positive_min_rel)
    if not positives:
        return None, False
    positive_set = set(positives)
    negatives = [pid for pid, _score in ranked if pid not in positive_set]
    if len(negatives) < negatives_per_query:
        return None, True
    return {
        "qid": qid,
        "positive_pid": positives[0],
        "negative_pids": negatives[:negatives_per_query],
    }, False


def build_plan(
    *,
    plan_dir: Path,
    source: dict[str, Any],
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    run: str | Path,
    negatives_per_query: int,
    positive_min_rel: int,
    records_per_shard: int,
    resume: bool,
) -> dict[str, Any]:
    """流式生成 ID plan，状态只在完整分片边界推进。"""
    plan_dir.mkdir(parents=True, exist_ok=True)
    state_path = plan_dir / "state.json"
    state = _load_state(state_path, source, resume=resume, phase="plan")
    existing_parts = _sorted_parts(plan_dir)
    expected_names = state.get("completed_parts", [])
    if [path.name for path in existing_parts] != expected_names:
        raise ValueError("plan 分片与 state.json 不一致；为避免重复/遗漏，拒绝继续。")
    if state.get("complete"):
        return state

    start_offset = int(state.get("run_offset", 0))
    next_part = len(existing_parts)
    records = int(state.get("records", 0))
    skipped_no_negative = int(state.get("skipped_no_negative", 0))
    buffer: list[dict[str, Any]] = []

    for qid, ranked, group_end_offset in iter_grouped_trec_run(run, start_offset=start_offset):
        plan_row, skipped = _plan_for_query(
            qid,
            ranked,
            queries=queries,
            qrels=qrels,
            negatives_per_query=negatives_per_query,
            positive_min_rel=positive_min_rel,
        )
        skipped_no_negative += int(skipped)
        if plan_row is not None:
            buffer.append(plan_row)
        if len(buffer) < records_per_shard:
            continue
        part = _part_path(plan_dir, next_part)
        if part.exists():
            raise FileExistsError(f"意外发现待写 plan 分片：{part}")
        written = _atomic_write_jsonl(part, buffer)
        records += written
        state.update(
            {
                "records": records,
                "completed_parts": [*state["completed_parts"], part.name],
                "run_offset": group_end_offset,
                "skipped_no_negative": skipped_no_negative,
            }
        )
        _atomic_write_json(state_path, state)
        next_part += 1
        buffer = []

    if buffer:
        part = _part_path(plan_dir, next_part)
        if part.exists():
            raise FileExistsError(f"意外发现待写 plan 分片：{part}")
        records += _atomic_write_jsonl(part, buffer)
        state["completed_parts"] = [*state["completed_parts"], part.name]

    # 即使末尾只有跳过的 qid，也推进至文件尾，避免每次 resume 重扫它们。
    state.update(
        {
            "records": records,
            "run_offset": require_file(run).stat().st_size,
            "skipped_no_negative": skipped_no_negative,
            "complete": True,
        }
    )
    _atomic_write_json(state_path, state)
    return state


def _needed_pids(plan_parts: Iterable[Path]) -> set[str]:
    """从轻量 plan 收集 passage ID，而不是把完整 collection 装入内存。"""
    wanted: set[str] = set()
    for part in plan_parts:
        for row in _iter_jsonl(part, label="plan"):
            try:
                positive_pid = str(row["positive_pid"])
                negative_pids = row["negative_pids"]
            except KeyError as exc:
                raise ValueError(f"plan {part} 缺少字段：{exc.args[0]}") from exc
            if not isinstance(negative_pids, list) or not negative_pids:
                raise ValueError(f"plan {part} 的 negative_pids 必须是非空数组。")
            wanted.add(positive_pid)
            wanted.update(str(pid) for pid in negative_pids)
    if not wanted:
        raise ValueError("plan 没有任何可训练记录；请检查 qrels、run 和负例数量。")
    return wanted


def _count_records(path: Path) -> int:
    return sum(1 for _ in _iter_jsonl(path, label="triples"))


def build_triple_parts(
    *,
    output_dir: Path,
    plan_dir: Path,
    source: dict[str, Any],
    queries: dict[str, str],
    collection: str | Path,
    resume: bool,
) -> dict[str, Any]:
    """单次 collection join 后写文本 triples 分片，可在分片边界恢复。"""
    state_path = output_dir / "state.json"
    state = _load_state(state_path, source, resume=resume, phase="triples")
    plan_parts = _sorted_parts(plan_dir)
    if not plan_parts:
        raise ValueError("plan 目录没有完整分片，不能生成 triples。")

    complete_parts = _sorted_parts(output_dir)
    expected_names = state.get("completed_parts", [])
    if [path.name for path in complete_parts] != expected_names:
        raise ValueError("triples 分片与 state.json 不一致；为避免混入旧结果，拒绝继续。")
    manifest_path = output_dir / "manifest.json"
    if state.get("complete"):
        if not manifest_path.is_file():
            raise ValueError("triples state 标记为完成，但缺少 manifest.json。")
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    # 这是唯一一次全 collection 扫描。需要 pid 的数量至多约为训练 qid 数 ×
    # (1 个正例 + negatives_per_query)，在 62 GB 内存机器上可承受。
    passages = fetch_passages_by_id(collection, _needed_pids(plan_parts))
    completed_names = set(expected_names)
    records = int(state.get("records", 0))
    part_summaries: list[dict[str, Any]] = []

    for part in plan_parts:
        output_part = output_dir / part.name
        if output_part.name in completed_names:
            part_summaries.append({"file": output_part.name, "records": _count_records(output_part)})
            continue

        def records_for_part() -> Iterator[dict[str, Any]]:
            for plan in _iter_jsonl(part, label="plan"):
                qid = str(plan.get("qid", ""))
                if qid not in queries:
                    raise KeyError(f"plan {part} 的 qid {qid!r} 不在 queries 中。")
                pos_pid = str(plan.get("positive_pid", ""))
                neg_pids = [str(pid) for pid in plan.get("negative_pids", [])]
                if not pos_pid or not neg_pids:
                    raise ValueError(f"plan {part} 的 qid {qid!r} 缺少正例或负例。")
                try:
                    positive = passages[pos_pid]
                    negatives = [passages[pid] for pid in neg_pids]
                except KeyError as exc:
                    raise KeyError(f"collection join 缺少 pid：{exc.args[0]}") from exc
                yield {
                    "qid": qid,
                    "query": queries[qid],
                    "positive_pid": pos_pid,
                    "positive": positive,
                    "negative_pids": neg_pids,
                    "negatives": negatives,
                    "negative_source": NEGATIVE_SOURCE,
                }

        if output_part.exists():
            raise FileExistsError(f"发现未登记的 triples 分片：{output_part}")
        written = _atomic_write_jsonl(output_part, records_for_part())
        records += written
        state.update(
            {
                "records": records,
                "completed_parts": [*state["completed_parts"], output_part.name],
            }
        )
        _atomic_write_json(state_path, state)
        completed_names.add(output_part.name)
        part_summaries.append({"file": output_part.name, "records": written})

    manifest = {
        "format_version": FORMAT_VERSION,
        "records": records,
        "parts": part_summaries,
        "source": source,
        "warning": "not-in-qrels 不保证真正不相关；这是有噪声的 BM25 hard negative。",
    }
    _atomic_write_json(manifest_path, manifest)
    state["complete"] = True
    _atomic_write_json(state_path, state)
    return manifest


def _materialize_legacy_output(parts: Iterable[Path], output: Path, manifest: dict[str, Any]) -> None:
    """兼容旧 ``--output train.jsonl``；正式全量训练应优先读分片目录。"""
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f"{output.name}.partial")
    with partial.open("w", encoding="utf-8") as destination:
        for part in parts:
            with part.open("r", encoding="utf-8") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), ""):
                    destination.write(chunk)
    partial.replace(output)
    _atomic_write_json(
        output.with_suffix(".meta.json"),
        {
            "records": manifest["records"],
            "negative_per_query": manifest["source"]["negatives_per_query"],
            "positive_min_rel": manifest["source"]["positive_min_rel"],
            "warning": manifest["warning"],
            "streaming_directory": str(output.parent / f".{output.stem}_streaming"),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", required=True)
    parser.add_argument("--qrels", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--run", required=True)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output", help="兼容旧版单 JSONL；全量训练建议改用 --output-dir。")
    destination.add_argument("--output-dir", help="可恢复的分片 triples 输出目录。")
    parser.add_argument("--negatives-per-query", type=int, default=1)
    parser.add_argument("--positive-min-rel", type=int, default=1)
    parser.add_argument("--records-per-shard", type=int, default=50_000)
    parser.add_argument("--resume", action="store_true", help="从完整分片边界继续，并校验输入文件签名。")
    args = parser.parse_args()
    if args.negatives_per_query <= 0:
        raise ValueError("negatives-per-query 必须为正数。")
    if args.records_per_shard <= 0:
        raise ValueError("records-per-shard 必须为正数。")

    # query/qrels 相比 collection 和完整 run 小得多，常驻内存换来一次流式 run 扫描。
    queries = load_pairs(args.queries)
    qrels = load_qrels(args.qrels)
    source = _build_source_signature(args)
    legacy_output = Path(args.output) if args.output else None
    output_dir = legacy_output.parent / f".{legacy_output.stem}_streaming" if legacy_output else Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_dir = output_dir / "plan"

    plan_state = build_plan(
        plan_dir=plan_dir,
        source=source,
        queries=queries,
        qrels=qrels,
        run=args.run,
        negatives_per_query=args.negatives_per_query,
        positive_min_rel=args.positive_min_rel,
        records_per_shard=args.records_per_shard,
        resume=args.resume,
    )
    manifest = build_triple_parts(
        output_dir=output_dir,
        plan_dir=plan_dir,
        source=source,
        queries=queries,
        collection=args.collection,
        resume=args.resume,
    )
    if legacy_output is not None:
        _materialize_legacy_output(_sorted_parts(output_dir), legacy_output, manifest)
        print(f"已写入 {manifest['records']} 条真实数据 triples：{legacy_output}")
    else:
        print(f"已写入 {manifest['records']} 条真实数据 triples（{len(manifest['parts'])} 个分片）：{output_dir}")
    print(
        f"plan 跳过 {plan_state.get('skipped_no_negative', 0)} 个负例不足的 qid；"
        "未标注候选仍可能是未发现的正例，详见 manifest warning。"
    )


if __name__ == "__main__":
    main()
