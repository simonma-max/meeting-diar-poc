r"""MOSS CLI 服务层 — MOSS-Transcribe-Diarize 封装

提供 MOSS CLI 的单段转写能力：
- 单段独立调用（不用 --batch），失败只影响该 chunk
- 文本格式输出解析（正则匹配 [start -> end] Spk: text）
- 失败分类：截断 / 无数据 / 成功

硬规则：
- 单段调用必须注入 --n-ctx 32768（否则 Vulkan OOM）
- 输出格式：[\s*([\d.]+)\s*->\s*([\d.]+)\s*\]\s*(S\d+):\s*(.+)
- 时间值单位为秒，字段名 start/end（v3.0 起 t0_ms/t1_ms 已移除，历史误命名）
- speaker_id 为整数（1, 2, ...）
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# 单段 CLI 输出正则：[ 0.11 -> 1.03] S1: 我觉得是吧。
SEGMENT_PATTERN = re.compile(r"\[\s*([\d.]+)\s*->\s*([\d.]+)\s*\]\s*(S\d+):\s*(.+)")


class MOSSService:
    """MOSS CLI 封装。

    调用 MOSS-Transcribe-Diarize CLI 工具进行音频转写和说话人分离。

    Args:
        cfg: MOSSConfig 配置对象
    """

    def __init__(self, cfg: Any):
        self.cfg = cfg
        # 路径已在 load_config 中解析为绝对路径
        self.cli_path = getattr(cfg, "cli_path", "./external/transcribe.cpp/transcribe-cli.exe")
        self.model_path = getattr(cfg, "model_path", "./models/MOSS-Transcribe-Diarize-Q6_K.gguf")
        self.backend = getattr(cfg, "backend", "vulkan")
        self.device = getattr(cfg, "device", 0)
        self.language = getattr(cfg, "language", None)
        self.timeout_sec = getattr(cfg, "timeout_sec", 900)
        self.n_ctx = getattr(cfg, "n_ctx", 32768)
        # n_ctx=0 表示"使用模型默认值"，但模型默认值通常过小（~4096），
        # 会导致 prefill 后无生成预算。统一回退到 32768。
        if self.n_ctx <= 0:
            self.n_ctx = 32768
            logger.warning("n_ctx=%d <= 0，回退到默认值 32768", self.n_ctx)

        # 校验文件存在性
        cli_p = Path(self.cli_path)
        if not cli_p.exists():
            logger.warning("MOSS CLI 不存在: %s", self.cli_path)

        model_p = Path(self.model_path)
        if not model_p.exists():
            logger.warning("MOSS 模型不存在: %s", self.model_path)

        logger.info(
            "MOSSService init: cli=%s, model=%s, backend=%s, n_ctx=%d",
            self.cli_path,
            self.model_path,
            self.backend,
            self.n_ctx,
        )

    # ================================================================
    # 单段调用（Phase A 新增）
    # ================================================================

    def transcribe_single(self, audio_path: str | Path) -> dict[str, Any]:
        """
        单段独立调用 transcribe-cli。

        与 transcribe_batch() 的区别：
        - 不用 --batch/--batch-jsonl
        - 直接传 audio_path 作为目标文件
        - 输出格式：文本（不是 JSONL）
        - 失败只影响该 chunk，其他 chunk 结果保留

        Args:
            audio_path: 单个音频文件路径

        Returns:
            {
                "segments": [
                    # start/end 单位秒（v3.0 起不再输出 t0_ms/t1_ms）。
                    {"start": 0.11, "end": 1.03, "speaker_id": 1, "text": "我觉得是吧。"},
                    ...
                ],
                "error": "output truncated" | None,
            }
        """
        audio_path = Path(audio_path)
        work_path = audio_path.parent.resolve()

        cmd = self._build_single_cmd(audio_path, str(work_path))

        t0 = time.monotonic()
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_sec,
                cwd=str(work_path),
                check=False,
            )
            elapsed = time.monotonic() - t0

            if result.returncode != 0:
                # 检查是否为"输出截断"（exit code 1 但 stdout 有内容）
                stdout_stripped = result.stdout.strip() if result.stdout else ""
                if "output truncated" in stdout_stripped or "context/generation cap" in stdout_stripped:
                    logger.warning(
                        "MOSS CLI 输出截断 (rc=%d, %.1fs): %s",
                        result.returncode,
                        elapsed,
                        stdout_stripped[:200],
                    )
                    # 返回特殊标记，调用方可据此触发 chunk 细分重试
                    return {
                        "error": "output truncated",
                        "segments": [],
                        "_truncated": True,
                        "_inference_time": round(elapsed, 2),
                    }

                error_msg = result.stderr.strip()[:500] if result.stderr else "unknown error"
                logger.error(
                    "MOSS CLI failed (rc=%d, %.1fs): %s",
                    result.returncode,
                    elapsed,
                    error_msg,
                )
                return {"error": error_msg, "segments": [], "_inference_time": round(elapsed, 2)}

            # 解析文本输出
            parsed = self._parse_single_output(result.stdout)
            parsed["_inference_time"] = round(elapsed, 2)
            return parsed

        except subprocess.TimeoutExpired:
            elapsed = time.monotonic() - t0
            logger.error("MOSS CLI timeout (%ds, %.1fs)", self.timeout_sec, elapsed)
            return {"error": f"timeout after {self.timeout_sec}s", "segments": [], "_inference_time": round(elapsed, 2)}
        except (OSError, MemoryError, RuntimeError):
            # 环境错误：文件不存在、模型加载失败、OOM 等，重新抛出
            elapsed = time.monotonic() - t0
            logger.exception("MOSS CLI environment error (%.1fs)", elapsed)
            raise
        except Exception:
            # 未预期的异常：记录但返回 error dict（调用方已适配此语义）
            elapsed = time.monotonic() - t0
            logger.exception("MOSS CLI unexpected error (%.1fs)", elapsed)
            return {"error": "MOSS CLI exception", "segments": [], "_inference_time": round(elapsed, 2)}

    def _build_single_cmd(self, audio_path: Path, work_dir: str) -> list[str]:
        """构建 MOSS CLI 单文件命令（注入 --n-ctx 32768）。

        Args:
            audio_path: 音频文件路径
            work_dir: 工作目录

        Returns:
            CLI 命令列表
        """
        cli_abs = Path(self.cli_path).resolve() if not Path(self.cli_path).is_absolute() else Path(self.cli_path)
        model_abs = (
            Path(self.model_path).resolve() if not Path(self.model_path).is_absolute() else Path(self.model_path)
        )

        # 将音频路径转为相对于 work_dir 的相对路径
        try:
            rel_audio = str(audio_path.relative_to(work_dir)).replace("/", "\\")
        except ValueError:
            rel_audio = str(audio_path.resolve()).replace("/", "\\")

        cmd = [
            str(cli_abs),
            "-m",
            str(model_abs),
            "--backend",
            self.backend,
        ]
        if self.backend != "cpu":
            cmd.extend(["--device", str(self.device)])
        cmd.extend(
            [
                "--diarize",
                "--timestamps",
                "segment",
            ]
        )
        if self.language is not None:
            cmd.extend(["-l", self.language])
        cmd.extend(
            [
                "--n-ctx",
                str(self.n_ctx),
                rel_audio,
            ]
        )
        logger.debug("MOSS CLI single cmd: %s", " ".join(cmd))
        return cmd

    @staticmethod
    def _parse_single_output(stdout: str) -> dict[str, Any]:
        """
        解析单段 CLI 文本输出。

        格式：
          [ 0.11 -> 1.03] S1: 我觉得是吧。
          [0.11 -> 1.03] S1: 我觉得是吧。

        Args:
            stdout: CLI 标准输出

        Returns:
            {"segments": [...], "error": "output truncated" | None}
        """
        segments = []
        error = None

        for line in stdout.splitlines():
            line = line.strip()
            if not line:
                continue

            m = SEGMENT_PATTERN.match(line)
            if m:
                segments.append(
                    {
                        "start": float(m.group(1)),
                        "end": float(m.group(2)),
                        "speaker_id": int(m.group(3)[1:]),  # "S1" → 1
                        "text": m.group(4).strip(),
                    }
                )

            if "output truncated" in line:
                error = "output truncated"

        result: dict[str, Any] = {"segments": segments, "error": error}
        if "output truncated" in stdout or "context/generation cap" in stdout:
            result["_truncated"] = True
        return result

    @staticmethod
    def _classify_failure(result: dict | None) -> str | None:
        """
        判断失败类型。

        Args:
            result: MOSS CLI 返回的结果字典

        Returns:
            "truncated"  - 截断：前半段有数据
            "no_data"    - 无数据：超时/OOM/崩溃/返回空
            None         - 成功
        """
        if result is None:
            return "no_data"

        # 截断：有 error 且包含 "truncated"，且有 segments
        if result.get("error") and "truncated" in result.get("error", ""):
            if result.get("segments"):
                return "truncated"
            return "no_data"

        # 返回空 segments：可能是任何失败
        if not result.get("segments"):
            return "no_data"

        return None

    # ================================================================
    # 批量调用（保留向后兼容，Phase 末删除）
    # ================================================================

    def transcribe_batch(
        self,
        chunk_paths: list[str],
        work_dir: str,
    ) -> list[dict[str, Any]]:
        """
        批量转写音频 chunks（--batch-jsonl 模式）。

        .. deprecated::
            2026-10-01 — 不再被当前管线调用，保留仅用于向后兼容。
            请使用 transcribe_single() 替代。
            此方法将在后续版本中移除。

        流程：
        1. 写入 chunk 路径列表到 file.list
        2. 调用 MOSS CLI --batch + --batch-jsonl
        3. 解析 JSONL 输出（跳过 batch_header，校验 chunk 数量）
        4. 清理 work_dir 中的所有临时文件（finally 块）

        Args:
            chunk_paths: 音频文件路径列表
            work_dir: 工作目录

        Returns:
            chunk 结果列表，每个元素含 {file, segments, speakers, raw_text, ...}
        """
        if not chunk_paths:
            logger.warning("MOSSService: 无输入 chunks")
            return []

        logger.info("MOSSService.transcribe_batch: %d chunks", len(chunk_paths))

        work_path = Path(work_dir).resolve()
        try:
            # 构建 CLI 命令（--batch-jsonl 模式）
            cmd = self._build_cmd(chunk_paths, work_dir)

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_sec,
                cwd=str(work_path),
                check=False,
            )

            # 保存原始 stdout 到文件（审计用途）
            stdout_path = work_path / "moss_stdout.txt"
            stdout_path.write_text(result.stdout, encoding="utf-8")
            logger.debug("Saved moss_stdout.txt: %s", stdout_path)

            if result.returncode != 0:
                logger.error(
                    "MOSS CLI failed (rc=%d): %s",
                    result.returncode,
                    result.stderr[:500] if result.stderr else "unknown",
                )
                return []

            # 解析 JSONL 输出（传入 expected_chunks 校验）
            return self._parse_jsonl(result.stdout, expected_chunks=len(chunk_paths))

        except subprocess.TimeoutExpired:
            logger.error("MOSS CLI timeout (%ds)", self.timeout_sec)
            return []
        except (OSError, MemoryError, RuntimeError):
            # 环境错误：文件不存在、模型加载失败等，重新抛出
            logger.exception("MOSS CLI environment error")
            raise
        except Exception:
            # 未预期的异常：记录但返回空列表（向后兼容语义）
            logger.exception("MOSS CLI unexpected error")
            return []
        finally:
            # 清理 CLI 工作目录中的临时文件
            try:
                if work_path.is_dir():
                    shutil.rmtree(work_path, ignore_errors=True)
            except OSError:
                logger.debug("Failed to clean work_dir: %s", work_path)

    def _build_cmd(self, chunk_paths: list[str], work_dir: str) -> list[str]:
        """构建 MOSS CLI 命令（--batch-jsonl 模式）。

        Args:
            chunk_paths: 音频文件路径列表（相对或绝对路径均可）
            work_dir: 工作目录（chunks 所在目录）

        Returns:
            CLI 命令列表
        """
        # 将 chunk_paths 转为相对于 work_dir 的相对路径。
        # 原因：MOSS CLI batch 模式无法正确处理含中文字符的绝对路径。
        # 使用相对路径 + CLI 从 work_dir 执行，可避免此问题。
        work_path = Path(work_dir).resolve()
        work_path.mkdir(parents=True, exist_ok=True)

        rel_chunk_paths = []
        for p in chunk_paths:
            abs_p = Path(p).resolve()
            try:
                rel = abs_p.relative_to(work_path)
                rel_chunk_paths.append(str(rel).replace("/", "\\"))
            except ValueError:
                # 如果不在 work_dir 下，使用绝对路径（回退）
                rel_chunk_paths.append(str(abs_p).replace("/", "\\"))

        # 写入 chunk 路径列表（每行一个路径）
        # 注意：使用 newline="" 防止 Windows 将 \n 转为 \r\n，MOSS CLI 无法处理 \r
        list_file = work_path / "file.list"
        with open(list_file, "w", encoding="utf-8", newline="") as f:
            f.write("\n".join(rel_chunk_paths))
            if rel_chunk_paths:
                f.write("\n")

        # 将 cli_path 和 model_path 转为绝对路径，避免 cwd=work_path 时
        # 相对路径解析到错误目录（如 moss_chunks/models/...）
        cli_abs = Path(self.cli_path).resolve() if not Path(self.cli_path).is_absolute() else Path(self.cli_path)
        model_abs = (
            Path(self.model_path).resolve() if not Path(self.model_path).is_absolute() else Path(self.model_path)
        )

        cmd = [
            str(cli_abs),
            "-m",
            str(model_abs),
            "--backend",
            self.backend,
        ]
        if self.backend != "cpu":
            cmd.extend(["--device", str(self.device)])
        elif self.backend == "cpu":
            cmd.extend(["--threads", "11"])
        cmd.extend(
            [
                "--diarize",
                "--timestamps",
                "segment",
                "-l",
                self.language,
                "--batch",
                str(list_file),
                "--batch-jsonl",
            ]
        )
        logger.debug("MOSS CLI cmd: %s", " ".join(cmd))
        return cmd

    @staticmethod
    def _parse_jsonl(
        stdout: str,
        *,
        expected_chunks: int | None = None,
    ) -> list[dict[str, Any]]:
        """解析 MOSS CLI 的 --batch-jsonl 输出。

        输出格式：
        - 第 1 行: batch_header {"type": "batch_header", "total_chunks": N} — 跳过
        - 后续行: 每个 chunk 的结果，含 segments 数组

        Args:
            stdout: CLI 标准输出
            expected_chunks: 期望的 chunk 数量（用于校验）

        Returns:
            chunk 结果列表，每个元素含 {file, segments, speakers, raw_text, ...}
        """
        results: list[dict[str, Any]] = []
        header_seen = False

        for line in stdout.strip().split("\n"):
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning("MOSS JSONL parse error: %s, line=%s", e, line[:100])
                continue

            # 跳过 batch_header（同时提取 total_chunks 作为 fallback）
            if obj.get("type") == "batch_header":
                header_seen = True
                total_chunks = obj.get("total_chunks")
                if total_chunks is not None and expected_chunks is None:
                    expected_chunks = total_chunks
                continue

            # 只保留含 segments 的记录
            if "segments" not in obj:
                continue

            results.append(obj)

        # 校验 chunk 数量
        if expected_chunks is not None and len(results) != expected_chunks:
            raise ValueError(f"MOSS JSONL chunk count mismatch: expected {expected_chunks}, got {len(results)}")

        if not header_seen:
            logger.warning("MOSS JSONL: batch_header not found — output may be from non-batch mode")

        logger.info("MOSSService._parse_jsonl: %d chunk results", len(results))
        return results

    def transcribe(self, audio_path: str | Path) -> dict[str, Any]:
        """转写单个音频文件（非 batch 模式，已废弃）。

        .. deprecated::
            2026-10-01 — 不再被当前管线调用。
            请使用 transcribe_single() 替代。
            此方法将在后续版本中移除。

        Args:
            audio_path: 单个音频文件路径

        Returns:
            {
                "segments": [...],
                "speakers": [...],
                "raw_text": ...,
            }
        """
        audio_path = Path(audio_path)
        work_path = audio_path.parent.resolve()

        cmd = self._build_single_cmd(audio_path, str(work_path))

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_sec,
                cwd=str(work_path),
                check=False,
            )

            if result.returncode != 0:
                error_msg = result.stderr.strip()[:500] if result.stderr else "unknown error"
                logger.error(
                    "MOSS CLI failed (rc=%d): %s",
                    result.returncode,
                    error_msg,
                )
                return {"error": error_msg, "segments": []}

            # 解析 JSONL 输出（非 batch 模式，只有 chunk 结果）
            chunk_results = self._parse_jsonl(result.stdout, expected_chunks=None)
            # 非 batch 模式：取最后一个 chunk 的结果作为单文件结果
            if chunk_results:
                return chunk_results[-1]
            return {"segments": [], "speakers": [], "raw_text": ""}

        except subprocess.TimeoutExpired:
            logger.error("MOSS CLI timeout (%ds)", self.timeout_sec)
            return {"error": f"timeout after {self.timeout_sec}s", "segments": []}
        except (OSError, MemoryError, RuntimeError):
            # 环境错误：文件不存在、模型加载失败等，重新抛出
            logger.exception("MOSS CLI environment error")
            raise
        except Exception:
            # 未预期的异常：记录但返回 error dict（向后兼容语义）
            logger.exception("MOSS CLI unexpected error")
            return {"error": "MOSS CLI exception", "segments": []}
