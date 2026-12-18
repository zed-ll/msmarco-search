"""统一处理 MS MARCO 的 TSV、TREC run 和 qrels。

这里集中解析逻辑，避免训练、评测、服务各自拆字段而出现 pid 错位。
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Sequence, Tuple


def require_file(path: str | Path) -> Path:
    """返回存在且非空的文件；失败时给出可行动的错误信息。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"找不到文件：{p}。请先执行下载或预处理阶段。")
    if p.stat().st_size == 0:
        raise ValueError(f"文件为空：{p}。请删除后重新下载，或检查上游命令。")
    return p


def iter_tsv_pairs(path: str | Path) -> Iterator[Tuple[str, str]]:
    """读取两列 TSV（qid-text 或 pid-text），文本中额外 tab 会被保留。"""
    p = require_file(path)
    with p.open("r", encoding="utf-8", errors="replace") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.rstrip("\n")
            if not line:
                continue
            if "\t" not in line:
                raise ValueError(f"{p}:{line_no} 缺少 tab 分隔符，不能解析为 id-text 记录。")
            key, text = line.split("\t", 1)
            if not key:
                raise ValueError(f"{p}:{line_no} 的 ID 为空。")
            yield key, text


def load_pairs(path: str | Path) -> Dict[str, str]:
    """将小型 query 文件读入内存；不要把 884 万 collection 调用本函数。"""
    values: Dict[str, str] = {}
    for key, text in iter_tsv_pairs(path):
        if key in values:
            raise ValueError(f"{path} 出现重复 ID：{key}")
        values[key] = text
    return values


def iter_collection(path: str | Path) -> Iterator[Tuple[str, str]]:
    """collection 的流式迭代器，避免全量 passage 常驻内存。"""
    yield from iter_tsv_pairs(path)


def load_qrels(path: str | Path) -> Dict[str, Dict[str, int]]:
    """读取四列 qrels，返回 qid -> pid -> graded relevance。"""
    p = require_file(path)
    qrels: Dict[str, Dict[str, int]] = defaultdict(dict)
    with p.open("r", encoding="utf-8", errors="replace") as handle:
        for line_no, raw in enumerate(handle, start=1):
            fields = raw.rstrip("\n").split()
            if not fields:
                continue
            if len(fields) != 4:
                raise ValueError(f"{p}:{line_no} 应为四列 qrels，实际 {len(fields)} 列。")
            qid, _iteration, pid, rel_text = fields
            try:
                relevance = int(rel_text)
            except ValueError as exc:
                raise ValueError(f"{p}:{line_no} relevance 不是整数：{rel_text}") from exc
            old = qrels[qid].get(pid)
            qrels[qid][pid] = relevance if old is None else max(old, relevance)
    if not qrels:
        raise ValueError(f"qrels 没有任何可解析记录：{p}")
    return dict(qrels)


def iter_trec_run(path: str | Path) -> Iterator[Tuple[str, str, int, float, str]]:
    """读取标准 TREC run：qid Q0 pid rank score tag。"""
    p = require_file(path)
    with p.open("r", encoding="utf-8", errors="replace") as handle:
        for line_no, raw in enumerate(handle, start=1):
            fields = raw.rstrip("\n").split()
            if not fields:
                continue
            if len(fields) < 6:
                raise ValueError(f"{p}:{line_no} 少于 6 列，不能作为 TREC run。")
            qid, _q0, pid, rank_text, score_text, tag = fields[:6]
            try:
                rank = int(rank_text)
                score = float(score_text)
            except ValueError as exc:
                raise ValueError(f"{p}:{line_no} rank 或 score 非法。") from exc
            yield qid, pid, rank, score, tag


def _parse_trec_line(raw: bytes, path: Path, byte_offset: int) -> Tuple[str, str, int, float, str] | None:
    """解析一条二进制读取的 TREC 行。

    全量 ``bm25_train.trec`` 约有八千万行。为了让上层能够记录一个可靠的
    *字节偏移量* 并在中断后续跑，流式分组函数使用二进制 ``readline``；此处
    复用与 :func:`iter_trec_run` 相同的校验语义。
    """
    line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
    if not line:
        return None
    fields = line.split()
    if len(fields) < 6:
        raise ValueError(f"{path}:字节偏移 {byte_offset} 少于 6 列，不能作为 TREC run。")
    qid, _q0, pid, rank_text, score_text, tag = fields[:6]
    try:
        rank = int(rank_text)
        score = float(score_text)
    except ValueError as exc:
        raise ValueError(f"{path}:字节偏移 {byte_offset} 的 rank 或 score 非法。") from exc
    return qid, pid, rank, score, tag


def _deduplicate_ranked_rows(rows: Sequence[Tuple[str, int, float]]) -> List[Tuple[str, float]]:
    """按 TREC rank、score、pid 排序并移除同一 qid 下的重复 passage。"""
    seen: set[str] = set()
    ordered: List[Tuple[str, float]] = []
    for pid, rank, score in sorted(rows, key=lambda item: (item[1], -item[2], item[0])):
        if pid in seen:
            continue
        seen.add(pid)
        ordered.append((pid, score))
    return ordered


def iter_grouped_trec_run(
    path: str | Path,
    *,
    start_offset: int = 0,
) -> Iterator[Tuple[str, List[Tuple[str, float]], int]]:
    """按 qid 流式产生 TREC 候选及该 qid 后的安全续跑偏移量。

    参数 ``start_offset`` 必须是本函数此前返回的偏移量，亦即某个完整 qid
    group 的末尾。输出的第三个值可以安全写入状态文件：下次从该字节位置重新
    读取，不会把半个 qid group 当成完成结果。

    MS MARCO 的 Pyserini run 应按 query/qid 连续输出。若已结束的 qid 再次
    出现，说明 run 的排序或拼接有问题，函数会立即失败，而不是静默产生重复
    triples。为控制内存，每次只暂存一个 qid 的候选（通常为 top-100）和已完成
    qid 的 ID 集合；不会把 8,000 多万行 run 建成一个巨大的字典。
    """
    p = require_file(path)
    if start_offset < 0 or start_offset > p.stat().st_size:
        raise ValueError(f"{p} 的 start_offset={start_offset} 不在文件范围内。")
    if start_offset:
        # 续跑 offset 只能来自完整行末尾，防止人为配置导致首条记录截断。
        with p.open("rb") as boundary_handle:
            boundary_handle.seek(start_offset - 1)
            if boundary_handle.read(1) != b"\n":
                raise ValueError(f"{p} 的 start_offset={start_offset} 不在换行边界。")

    completed_qids: set[str] = set()
    current_qid: str | None = None
    current_rows: List[Tuple[str, int, float]] = []
    current_end_offset = start_offset

    with p.open("rb") as handle:
        handle.seek(start_offset)
        while True:
            row_start = handle.tell()
            raw = handle.readline()
            if not raw:
                break
            row_end = handle.tell()
            parsed = _parse_trec_line(raw, p, row_start)
            if parsed is None:
                continue
            qid, pid, rank, score, _tag = parsed

            if current_qid is None:
                current_qid = qid
            elif qid != current_qid:
                if current_qid in completed_qids:
                    # 理论上不会发生；保留此检查使故障消息更易定位。
                    raise ValueError(f"{p} 的 qid {current_qid!r} 出现了不连续的重复 group。")
                completed_qids.add(current_qid)
                yield current_qid, _deduplicate_ranked_rows(current_rows), current_end_offset
                if qid in completed_qids:
                    raise ValueError(f"{p} 的 qid {qid!r} 在结束后再次出现；run 必须按 qid 连续分组。")
                current_qid = qid
                current_rows = []

            current_rows.append((pid, rank, score))
            current_end_offset = row_end

    if current_qid is not None:
        if current_qid in completed_qids:
            raise ValueError(f"{p} 的 qid {current_qid!r} 出现了不连续的重复 group。")
        yield current_qid, _deduplicate_ranked_rows(current_rows), current_end_offset


def load_trec_run(path: str | Path) -> Dict[str, List[Tuple[str, float]]]:
    """qids 内按 rank/score 排序，且剔除重复 pid。"""
    grouped: Dict[str, List[Tuple[int, float, str]]] = defaultdict(list)
    for qid, pid, rank, score, _tag in iter_trec_run(path):
        grouped[qid].append((rank, score, pid))
    result: Dict[str, List[Tuple[str, float]]] = {}
    for qid, rows in grouped.items():
        seen = set()
        ordered: List[Tuple[str, float]] = []
        for _rank, score, pid in sorted(rows, key=lambda item: (item[0], -item[1], item[2])):
            if pid not in seen:
                seen.add(pid)
                ordered.append((pid, score))
        result[qid] = ordered
    return result


def write_trec_run(rows: Iterable[Tuple[str, Sequence[Tuple[str, float]]]], output: str | Path, tag: str) -> None:
    """写稳定、可复现的 TREC run；重复 pid 自动忽略。"""
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for qid, ranked in rows:
            seen = set()
            for rank, (pid, score) in enumerate(ranked, start=1):
                if pid in seen:
                    continue
                seen.add(pid)
                handle.write(f"{qid} Q0 {pid} {rank} {float(score):.8f} {tag}\n")


def fetch_passages_by_id(collection: str | Path, wanted_ids: set[str]) -> Dict[str, str]:
    """只流式抓取指定 pid，避免将全 collection 放进内存。"""
    found: Dict[str, str] = {}
    for pid, text in iter_collection(collection):
        if pid in wanted_ids:
            found[pid] = text
            if len(found) == len(wanted_ids):
                break
    missing = wanted_ids.difference(found)
    if missing:
        preview = ", ".join(sorted(list(missing))[:5])
        raise KeyError(f"collection 中缺少 {len(missing)} 个 pid，例如：{preview}")
    return found
