"""可恢复、低内存的 PyTorch 双塔训练器。

训练样本来自真实 qrels 与 BM25 hard negative；这里不下载任何已经训练好的
MS MARCO 双塔模型，也不会用公开 checkpoint 冒充本项目训练结果。

全量 MS MARCO 的 triples 可能有几十万行甚至更多。旧实现将整个 JSONL 读进
``list``，在 62 GB 内存的租用服务器上没有安全余量。本模块改为：

* 按 ``part-*.jsonl`` 分片流式读取；
* 每次仅保留一个有限的 shuffle window；
* checkpoint 记录下一个 window/记录位置，便于关机后恢复；
* 仅在 optimizer update 完成后保存 checkpoint，避免恢复到半个梯度累积步骤。

为了让恢复位置与 shuffle 顺序完全可重建，分片读取使用单 worker。对这类以 GPU
计算为主、JSONL 顺序读为辅的训练，稳定且可恢复比把多个 worker 的隐含队列状态
塞进 checkpoint 更重要。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm


def seed_everything(seed: int) -> None:
    """固定新训练的随机性；恢复训练时会再还原 checkpoint 中的 RNG 状态。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class StreamCursor:
    """下一条待消费样本的位置。

    ``window_index`` 指向输入顺序中的 shuffle window，``row_offset`` 指向该
    window 经确定性 shuffle 后的下一个元素。这样不必保存一个很大的 Python
    shuffle buffer，也能在恢复时得到同一条下一样本。
    """

    window_index: int = 0
    row_offset: int = 0

    def as_dict(self) -> dict[str, int]:
        return {"window_index": self.window_index, "row_offset": self.row_offset}

    @classmethod
    def from_mapping(cls, value: dict[str, Any] | None) -> "StreamCursor":
        value = value or {}
        return cls(int(value.get("window_index", 0)), int(value.get("row_offset", 0)))


class TripleIterableDataset(IterableDataset):
    """按分片流式读取双塔 triples，内存只保留一个有限窗口。

    每条记录必须包含 ``query``、``positive`` 和非空 ``negatives``。输出的最后
    一个元素是 *下一条* 的 :class:`StreamCursor`，训练循环据此保存 checkpoint。

    ``triples_dir`` 是推荐格式，目录内只读取已原子落盘的 ``part-*.jsonl``；
    ``*.partial`` 文件会被自然忽略。``triples`` 保留给旧的单 JSONL 文件，以便
    小样本调试和已有实验可以继续读取。
    """

    def __init__(
        self,
        *,
        triples_dir: str | Path | None = None,
        triples: str | Path | None = None,
        shuffle_buffer_size: int = 10_000,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if (triples_dir is None) == (triples is None):
            raise ValueError("必须且只能指定 triples_dir 或 triples。")
        if shuffle_buffer_size <= 0:
            raise ValueError("shuffle_buffer_size 必须为正数。")

        self.shuffle_buffer_size = int(shuffle_buffer_size)
        self.seed = int(seed)
        self.epoch = 1
        self.start_cursor = StreamCursor()
        self.files: list[Path]
        self._manifest_records: int | None = None

        if triples_dir is not None:
            directory = Path(triples_dir)
            if not directory.is_dir():
                raise FileNotFoundError(f"triples-dir 不存在或不是目录：{directory}")
            # 只接受完成的分片。负例挖掘器会先写 .partial 再原子 rename。
            self.files = sorted(directory.glob("part-*.jsonl"))
            if not self.files:
                raise ValueError(f"{directory} 中没有已完成的 part-*.jsonl triples 分片。")
            manifest = directory / "manifest.json"
            if manifest.is_file():
                try:
                    metadata = json.loads(manifest.read_text(encoding="utf-8"))
                    records = metadata.get("records")
                    if isinstance(records, int) and records > 0:
                        self._manifest_records = records
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{manifest} 不是合法 JSON。") from exc
        else:
            path = Path(triples)  # type: ignore[arg-type]
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"triples 文件不存在或为空：{path}")
            self.files = [path]

        # manifest 是上游的完成承诺；没有 manifest 时才额外做一次流式计数。
        self.total_records = self._manifest_records or self._count_records()
        if self.total_records <= 0:
            raise ValueError("triples 没有任何可训练记录。")

    def source_signature(self) -> list[dict[str, Any]]:
        """记录输入分片签名，恢复时拒绝在已变化的数据上继续训练。"""

        return [
            {
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
            }
            for path in self.files
        ]

    def set_epoch(self, epoch: int, start_cursor: StreamCursor | None = None) -> None:
        """在创建 DataLoader iterator 前设置 epoch 和恢复位置。"""

        if epoch <= 0:
            raise ValueError("epoch 从 1 开始。")
        cursor = start_cursor or StreamCursor()
        if cursor.window_index < 0 or cursor.row_offset < 0:
            raise ValueError("恢复 cursor 不能为负数。")
        self.epoch = epoch
        self.start_cursor = cursor

    def __len__(self) -> int:
        return self.total_records

    def _iter_records(self) -> Iterator[dict[str, Any]]:
        for path in self.files:
            with path.open("r", encoding="utf-8") as handle:
                for line_no, raw in enumerate(handle, start=1):
                    if not raw.strip():
                        continue
                    try:
                        row = json.loads(raw)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path}:{line_no} 不是合法 JSONL。") from exc
                    query = row.get("query")
                    positive = row.get("positive")
                    negatives = row.get("negatives")
                    if not isinstance(query, str) or not query:
                        raise ValueError(f"{path}:{line_no} 缺少非空 query。")
                    if not isinstance(positive, str) or not positive:
                        raise ValueError(f"{path}:{line_no} 缺少非空 positive。")
                    if not isinstance(negatives, list) or not negatives or not isinstance(negatives[0], str) or not negatives[0]:
                        raise ValueError(f"{path}:{line_no} 缺少至少一个非空 negative。")
                    yield row

    def _count_records(self) -> int:
        return sum(1 for _ in self._iter_records())

    def __iter__(self) -> Iterator[tuple[str, str, str, StreamCursor]]:
        # 多 worker 会各自拥有独立的预取队列和 shuffle window；仅保存一个 cursor
        # 无法精确描述它们的共同状态。因此显式拒绝，避免“看似能恢复、实则漏数据”。
        if torch.utils.data.get_worker_info() is not None:
            raise RuntimeError("可恢复流式训练要求 DataLoader(num_workers=0)。")

        raw_records = self._iter_records()
        records_to_skip = self.start_cursor.window_index * self.shuffle_buffer_size
        for _ in range(records_to_skip):
            try:
                next(raw_records)
            except StopIteration:
                return

        window_index = self.start_cursor.window_index
        while True:
            window = list(islice(raw_records, self.shuffle_buffer_size))
            if not window:
                return
            # 每个 window 独立、确定性打乱。恢复时重建当前 window 即可，不需要将
            # 数千条文本塞进 checkpoint。
            window_rng = random.Random(self.seed + self.epoch * 1_000_003 + window_index)
            window_rng.shuffle(window)
            begin = self.start_cursor.row_offset if window_index == self.start_cursor.window_index else 0
            if begin > len(window):
                raise ValueError("checkpoint cursor 超出当前 triples window 范围；输入分片可能已变更。")
            for offset in range(begin, len(window)):
                row = window[offset]
                if offset + 1 == len(window):
                    next_cursor = StreamCursor(window_index + 1, 0)
                else:
                    next_cursor = StreamCursor(window_index, offset + 1)
                yield row["query"], row["positive"], row["negatives"][0], next_cursor
            window_index += 1


# 兼容旧代码中可能存在的导入名称；其行为现已是流式而非全量 list 读取。
TripleDataset = TripleIterableDataset


def move_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _config_signature(cfg: dict[str, Any]) -> str:
    canonical = json.dumps(cfg, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: dict[str, Any]) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def _move_optimizer_state_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    """``torch.load(..., map_location='cpu')`` 后将 Adam 状态迁回 GPU。"""

    for values in optimizer.state.values():
        for key, value in values.items():
            if isinstance(value, torch.Tensor):
                values[key] = value.to(device)


def _atomic_write_json(path: Path, value: Any) -> None:
    partial = path.with_name(f"{path.name}.partial")
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    partial.replace(path)


def _save_checkpoint(
    *,
    checkpoint_dir: Path,
    model: Any,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    epoch: int,
    batch_in_epoch: int,
    next_cursor: StreamCursor,
    global_step: int,
    running_loss: float,
    history: Sequence[dict[str, Any]],
    config_signature: str,
    source_signature: list[dict[str, Any]],
) -> None:
    """完整状态先写入同级 ``.partial`` 目录，再原子发布。"""

    if checkpoint_dir.exists():
        raise FileExistsError(f"checkpoint 已存在，拒绝覆盖：{checkpoint_dir}")
    partial = checkpoint_dir.with_name(f"{checkpoint_dir.name}.partial")
    if partial.exists():
        raise FileExistsError(f"发现未完成 checkpoint：{partial}。请检查后再决定是否删除。")
    partial.mkdir(parents=True)
    model.encoder.save_pretrained(partial)
    tokenizer.save_pretrained(partial)
    state = {
        "version": 1,
        "epoch": epoch,
        "batch_in_epoch": batch_in_epoch,
        "next_cursor": next_cursor.as_dict(),
        "global_step": global_step,
        "running_loss": running_loss,
        "history": list(history),
        "config_signature": config_signature,
        "source_signature": source_signature,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "rng_state": _rng_state(),
    }
    torch.save(state, partial / "training_state.pt")
    _atomic_write_json(partial / "history.json", list(history))
    partial.replace(checkpoint_dir)


def _resolve_resume_checkpoint(output_dir: Path, resume: bool, resume_from: str | None) -> Path | None:
    if resume_from:
        candidate = Path(resume_from)
        candidate = candidate.parent if candidate.name == "training_state.pt" else candidate
        if not (candidate / "training_state.pt").is_file():
            raise FileNotFoundError(f"resume checkpoint 缺少 training_state.pt：{candidate}")
        return candidate
    if not resume:
        return None
    candidates = [
        path for path in (output_dir / "checkpoints").glob("*")
        if path.is_dir() and not path.name.endswith(".partial") and (path / "training_state.pt").is_file()
    ]
    if not candidates:
        raise FileNotFoundError("指定了 --resume，但没有找到已完成 checkpoint。")
    # 文件名可能混有 ``step_...`` 和 ``epoch_...``，按字典序会错误地把旧 step
    # 排在新的 epoch checkpoint 之后。以实际恢复状态排序才是唯一可靠依据。
    def progress_key(path: Path) -> tuple[int, int, int]:
        state = torch.load(path / "training_state.pt", map_location="cpu", weights_only=False)
        return int(state.get("global_step", 0)), int(state.get("epoch", 0)), int(state.get("batch_in_epoch", 0))

    return max(candidates, key=progress_key)


def _make_collate(tokenizer: Any, cfg: dict[str, Any]):
    def collate(rows: list[tuple[str, str, str, StreamCursor]]):
        queries, positives, negatives, cursors = zip(*rows)
        return (
            tokenizer(list(queries), padding=True, truncation=True, max_length=int(cfg["max_query_length"]), return_tensors="pt"),
            tokenizer(list(positives), padding=True, truncation=True, max_length=int(cfg["max_passage_length"]), return_tensors="pt"),
            tokenizer(list(negatives), padding=True, truncation=True, max_length=int(cfg["max_passage_length"]), return_tensors="pt"),
            cursors[-1],
        )

    return collate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--triples", help="旧版单文件 JSONL；仅适合小样本或兼容历史实验。")
    source.add_argument("--triples-dir", help="推荐：含 part-*.jsonl 与 manifest.json 的完成分片目录。")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume", action="store_true", help="从 output-dir/checkpoints 中最新完成 checkpoint 恢复。")
    parser.add_argument("--resume-from", help="指定 checkpoint 目录（或其 training_state.pt）恢复。")
    parser.add_argument("--shuffle-buffer-size", type=int, help="覆盖配置中的 shuffle_buffer_size，默认 10000。")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("训练配置必须是 YAML mapping。")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(int(cfg["seed"]))

    if not torch.cuda.is_available():
        raise RuntimeError("未发现 CUDA GPU。全量双塔训练请在 GPU 服务器上执行。")
    device = torch.device("cuda")
    buffer_size = int(args.shuffle_buffer_size or cfg.get("shuffle_buffer_size", 10_000))
    dataset = TripleIterableDataset(
        triples_dir=args.triples_dir,
        triples=args.triples,
        shuffle_buffer_size=buffer_size,
        seed=int(cfg["seed"]),
    )
    source_signature = dataset.source_signature()
    config_signature = _config_signature(cfg)

    # 延迟 import 让纯数据流单元测试不要求下载 Hugging Face 模型或安装完整 Transformers。
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    from .models import BiEncoder

    resume_checkpoint = _resolve_resume_checkpoint(output_dir, args.resume, args.resume_from)
    if resume_checkpoint:
        state = torch.load(resume_checkpoint / "training_state.pt", map_location="cpu", weights_only=False)
        if state.get("config_signature") != config_signature:
            raise ValueError("恢复 checkpoint 的训练配置已变化；请使用原配置，或新建 output-dir。")
        if state.get("source_signature") != source_signature:
            raise ValueError("triples 分片在 checkpoint 后发生变化；拒绝在不一致数据上恢复。")
        model_source = str(resume_checkpoint)
        tokenizer_source = str(resume_checkpoint)
    else:
        state = None
        model_source = str(cfg["model_name"])
        tokenizer_source = str(cfg["model_name"])

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    model = BiEncoder(model_source).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"])
    )
    accumulation = int(cfg["gradient_accumulation_steps"])
    if accumulation <= 0:
        raise ValueError("gradient_accumulation_steps 必须为正数。")
    batches_per_epoch = math.ceil(dataset.total_records / int(cfg["batch_size"]))
    updates_per_epoch = math.ceil(batches_per_epoch / accumulation)
    total_updates = max(1, updates_per_epoch * int(cfg["epochs"]))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_updates // 20),
        num_training_steps=total_updates,
    )
    use_amp = bool(cfg.get("fp16", True))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if state:
        optimizer.load_state_dict(state["optimizer"])
        _move_optimizer_state_to_device(optimizer, device)
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        _restore_rng_state(state.get("rng_state", {}))
        start_epoch = int(state["epoch"])
        start_batch = int(state["batch_in_epoch"])
        start_cursor = StreamCursor.from_mapping(state.get("next_cursor"))
        global_step = int(state["global_step"])
        running_loss = float(state.get("running_loss", 0.0))
        history: list[dict[str, Any]] = list(state.get("history", []))
        print(f"从 {resume_checkpoint} 恢复：epoch={start_epoch}, batch={start_batch}, update={global_step}。")
    else:
        start_epoch = 1
        start_batch = 0
        start_cursor = StreamCursor()
        global_step = 0
        running_loss = 0.0
        history = []

    # 精确的 stream cursor 与多个 worker 的预取队列无法同时成立，故固定为 0。
    requested_workers = int(cfg.get("num_workers", 0))
    if requested_workers:
        print("为保证 checkpoint 精确恢复，流式 DataLoader 使用 num_workers=0（忽略配置中的 num_workers）。")
    save_every = int(cfg.get("save_every_steps", 1_000))
    if save_every <= 0:
        raise ValueError("save_every_steps 必须为正数。")
    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(exist_ok=True)
    _atomic_write_json(output_dir / "input_manifest.json", {
        "records": dataset.total_records,
        "shuffle_buffer_size": buffer_size,
        "source_signature": source_signature,
        "config_signature": config_signature,
    })
    (output_dir / "train_config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, int(cfg["epochs"]) + 1):
        if epoch == start_epoch:
            cursor = start_cursor
            batch_in_epoch = start_batch
            epoch_running_loss = running_loss
        else:
            cursor = StreamCursor()
            batch_in_epoch = 0
            epoch_running_loss = 0.0

        dataset.set_epoch(epoch, cursor)
        loader = DataLoader(
            dataset,
            batch_size=int(cfg["batch_size"]),
            num_workers=0,
            pin_memory=True,
            collate_fn=_make_collate(tokenizer, cfg),
        )
        progress = tqdm(loader, total=batches_per_epoch, initial=batch_in_epoch, desc=f"dual-encoder epoch {epoch}")
        for q_batch, p_batch, n_batch, next_cursor in progress:
            batch_in_epoch += 1
            q_batch, p_batch, n_batch = (move_to_device(batch, device) for batch in (q_batch, p_batch, n_batch))
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                query_vec = model.encode(q_batch)
                positive_vec = model.encode(p_batch)
                negative_vec = model.encode(n_batch)
                # 候选矩阵含 B 个正例和 B 个 hard negative。第 i 个 query 的正确
                # 位置是 i；其余正例也是 in-batch negatives。
                candidates = torch.cat([positive_vec, negative_vec], dim=0)
                logits = query_vec @ candidates.T / float(cfg["temperature"])
                labels = torch.arange(query_vec.size(0), device=device)
                loss = torch.nn.functional.cross_entropy(logits, labels) / accumulation
            scaler.scale(loss).backward()
            should_update = batch_in_epoch % accumulation == 0 or batch_in_epoch == batches_per_epoch
            if should_update:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
            epoch_running_loss += loss.item() * accumulation
            progress.set_postfix(loss=f"{epoch_running_loss / batch_in_epoch:.4f}", update=global_step)

            # 最后一个 batch 由下面的 epoch checkpoint 负责保存，避免出现“模型已
            # 更新、但 epoch history 尚未写入”的不一致窄窗口。
            if should_update and batch_in_epoch < batches_per_epoch and global_step % save_every == 0:
                _save_checkpoint(
                    checkpoint_dir=checkpoints_dir / f"step_{global_step:08d}",
                    model=model,
                    tokenizer=tokenizer,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch,
                    batch_in_epoch=batch_in_epoch,
                    next_cursor=next_cursor,
                    global_step=global_step,
                    running_loss=epoch_running_loss,
                    history=history,
                    config_signature=config_signature,
                    source_signature=source_signature,
                )

        # 若 checkpoint 正好在上个 epoch 后恢复，epoch iterator 可能为空；该状态
        # 只可能来自旧版本/手工构造，明确报错而不是悄悄写入假的 epoch 指标。
        if batch_in_epoch != batches_per_epoch:
            raise RuntimeError(
                f"epoch {epoch} 只读取到 {batch_in_epoch}/{batches_per_epoch} 个 batch；"
                "triples manifest 或 checkpoint cursor 可能不一致。"
            )
        epoch_loss = epoch_running_loss / max(1, batch_in_epoch)
        history.append({"epoch": epoch, "train_loss": epoch_loss, "updates": global_step})
        _atomic_write_json(output_dir / "history.json", history)
        _save_checkpoint(
            checkpoint_dir=checkpoints_dir / f"epoch_{epoch:03d}",
            model=model,
            tokenizer=tokenizer,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch + 1,
            batch_in_epoch=0,
            next_cursor=StreamCursor(),
            global_step=global_step,
            running_loss=0.0,
            history=history,
            config_signature=config_signature,
            source_signature=source_signature,
        )
        # 下一 epoch 不能继承旧的 resume 局部状态。
        start_batch, start_cursor, running_loss = 0, StreamCursor(), 0.0

    final_dir = output_dir / "final"
    if final_dir.exists():
        raise FileExistsError(f"最终模型目录已存在，拒绝覆盖：{final_dir}")
    final_partial = final_dir.with_name("final.partial")
    if final_partial.exists():
        raise FileExistsError(f"发现未完成最终模型目录：{final_partial}")
    final_partial.mkdir()
    model.encoder.save_pretrained(final_partial)
    tokenizer.save_pretrained(final_partial)
    final_partial.replace(final_dir)
    print(f"训练完成。最终 checkpoint：{final_dir}")


if __name__ == "__main__":
    main()
