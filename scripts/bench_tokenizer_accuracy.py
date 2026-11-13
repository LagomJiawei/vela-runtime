"""Compare token estimators against the real tokenizer.

Reports the error of two estimators on the same corpus:

* ``len(text) // 4`` — a language-agnostic baseline;
* the calibrated character-class estimator — the offline fallback of this runtime.

Usage::

    python scripts/bench_tokenizer_accuracy.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
try:
    import vela  # noqa: F401
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(REPO / "src"))

from vela.tokens import CalibratedCounter, TiktokenCounter  # noqa: E402
from vela.tokens.base import TokenizerUnavailable  # noqa: E402


@dataclass(frozen=True)
class Sample:
    """One corpus entry: its language class, a readable label and the text."""

    category: str
    label: str
    text: str


SAMPLES: tuple[Sample, ...] = (
    Sample("zh", "短句+标点", "这是一个用来测试中文分词准确率的句子，包含标点符号。"),
    Sample("zh", "命令式需求", "请把 /var/log/app.log 里最近 200 行的 ERROR 提取出来，并按出现次数排序。"),
    Sample("zh", "技术说明", "上下文压缩需要准确的 token 计数，否则会在错误的时机触发摘要，导致关键信息丢失。"),
    Sample("zh", "口语化描述", "用户说：这个 bug 只有在并发超过 16 的时候才会复现，你先看看 scheduler 的锁。"),
    Sample("zh", "长篇段落",
           "在长会话里，历史消息会不断增长。如果不做压缩，最终会超出模型的上下文窗口。"
           "压缩的时机应当由真实 token 计数决定，而不是由字符数粗略估算。"
           "对中文而言，一个汉字通常就是一个 token，因此按四个字符一个 token 估算会少算约四分之三。"),
    Sample("mixed", "中英混排", "中文与 English 混排的段落，含有 code_like_identifiers、数字 12345 以及表情符号。"),
    Sample("mixed", "工程语境",
           "我们先把 logger 的 level 调到 DEBUG，然后复跑一遍 integration test，"
           "看 trace 里有没有 permission.requested 事件。"),
    Sample("en", "自然语言", "The quick brown fox jumps over the lazy dog and keeps running through the field."),
    Sample("en", "工程说明",
           "The scheduler computes a conflict graph from each tool's declared read and write sets, "
           "then executes independent calls concurrently while preserving the order of dependent ones."),
    Sample("code", "Python 片段", "def handler(request):\n    return {'ok': True, 'tokens': 42}\n"),
    Sample("code", "JSON 配置",
           '{"agent": {"max_steps": 24, "parallel_tools": "auto"}, "llm": {"default_model": "gpt-4o"}}'),
    Sample("code", "Shell 命令",
           "grep -rn 'permission.requested' src/ --include='*.py' | head -20"),
)


def measure(encoding: str) -> dict[str, Any]:
    try:
        exact_counter = TiktokenCounter(encoding)
    except TokenizerUnavailable as exc:  # pragma: no cover - offline machine
        raise SystemExit(f"tiktoken encoding {encoding!r} unavailable: {exc}") from exc

    heuristic = CalibratedCounter()
    rows: list[dict[str, Any]] = []
    for sample in SAMPLES:
        exact = exact_counter.count_text(sample.text)
        naive = len(sample.text) // 4
        calibrated = heuristic.count_text(sample.text)
        rows.append(
            {
                "category": sample.category,
                "label": sample.label,
                "characters": len(sample.text),
                "exact": exact,
                "naive": naive,
                "calibrated": calibrated,
                "naive_error": round(abs(naive - exact) / exact, 4),
                "calibrated_error": round(abs(calibrated - exact) / exact, 4),
            }
        )

    def aggregate(subset: list[dict[str, Any]]) -> dict[str, float]:
        return {
            "samples": len(subset),
            "naive_mean_error": round(
                statistics.fmean(float(row["naive_error"]) for row in subset), 4
            ),
            "calibrated_mean_error": round(
                statistics.fmean(float(row["calibrated_error"]) for row in subset), 4
            ),
            "naive_max_error": round(max(float(row["naive_error"]) for row in subset), 4),
            "calibrated_max_error": round(
                max(float(row["calibrated_error"]) for row in subset), 4
            ),
        }

    by_category = {
        category: aggregate([row for row in rows if row["category"] == category])
        for category in sorted({str(row["category"]) for row in rows})
    }
    return {
        "encoding": encoding,
        "rows": rows,
        "overall": aggregate(rows),
        "by_category": by_category,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoding", default="cl100k_base")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO / "benchmarks" / "results" / "tokenizer_accuracy.json",
    )
    args = parser.parse_args()

    result = measure(args.encoding)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": sys.platform,
        **result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")

    print(f"encoding {args.encoding} · {len(SAMPLES)} samples")
    print(f"{'category':<8} {'chars':>6} {'exact':>6} {'naive':>6} {'calib':>6} "
          f"{'naive err':>10} {'calib err':>10}")
    for row in result["rows"]:
        print(
            f"{row['category']:<8} {row['characters']:>6} {row['exact']:>6} "
            f"{row['naive']:>6} {row['calibrated']:>6} "
            f"{row['naive_error']:>9.1%} {row['calibrated_error']:>10.1%}"
        )
    overall = result["overall"]
    print(
        f"\nmean error: len//4 {overall['naive_mean_error']:.1%} "
        f"vs calibrated {overall['calibrated_mean_error']:.1%}"
    )
    print(f"written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

