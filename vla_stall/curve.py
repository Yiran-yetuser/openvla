"""Draw the two historic training monitors from all 351 saved points. Pure SVG, no dependencies."""

import argparse
import json

from .score import RESULTS
from .training import verify


def draw(rows, summary):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="374" viewBox="0 0 1100 374" role="img">',
        "<title>本地 QLoRA 动作 token 准确率与归一化动作误差</title>",
        "<desc>原始 W&amp;B 日志点与各 500 步区间的日志均值。两者均为训练集指标。</desc>",
        '<rect width="1100" height="374" fill="#f5f8f8" rx="14"/>',
        '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif" fill="#173541" font-size="16">',
        '<text x="30" y="41" font-weight="bold" font-size="21">本地 QLoRA　/　训练中的动作预测</text>',
        '<path stroke="#9aafbc" stroke-width="2" d="M647 34h30"/>',
        '<text x="685" y="40">日志点</text>',
        '<path stroke="#00765d" stroke-width="5" d="M795 34h30"/>',
        '<text x="835" y="40">每 500 步的日志均值</text>',
    ]
    windows = summary["windows"]
    for left, col, name, unit in [(84, 2, "动作 token 准确率", "action_accuracy"), (617, 3, "归一化动作 L1", "l1_loss")]:
        scale = 0.5
        width = 427

        def x(step, left=left, width=width):
            return left + width * step / 3500

        def y(value, scale=scale):
            return 280 - 169 * value / scale

        def fmt(v, col=col):
            return f"{v:.2%}" if col == 2 else f"{v:.3f}"

        out.append(f'<text x="{left}" y="86" font-size="18" font-weight="bold">{name}</text>')
        last = fmt(windows[-1][unit])
        out.append(f'<text x="{x(3500)}" y="86" text-anchor="end" fill="#00765d">末段均值 {last}</text>')
        for level in range(6):
            v = level / 10
            label = f"{v:.0%}" if col == 2 else f"{v:.1f}"
            out.append(f'<path d="M{left} {y(v)}h{width}" stroke="#d7e2e5"/>')
            out.append(f'<text x="{left - 11}" y="{y(v) + 5}" text-anchor="end" fill="#526976">{label}</text>')
        for step in range(0, 3501, 500):
            out.append(f'<text x="{x(step)}" y="305" text-anchor="middle" fill="#526976" font-size="14">{step}</text>')
        raw = " ".join(f"{x(r[0]):.2f},{y(r[col]):.2f}" for r in rows)
        out.append(f'<polyline fill="none" points="{raw}" stroke="#92a9b6" stroke-width="1.35"/>')
        for w in windows:
            start, end = x(w["above"]) + 2, x(w["through"]) - 2
            out.append(f'<path d="M{start} {y(w[unit]):.2f}H{end}" stroke="#00765d" stroke-width="4.5"/>')
    out += [
        '<text x="30" y="350" fill="#526976">横轴为日志中的更新步索引。间隔 10 步。均值不含第 0 步。</text>',
        "</g></svg>",
    ]
    return "\n".join(out) + "\n"


def svg():
    path = RESULTS / "training.json"
    return draw(json.loads(path.read_text())["readings"], verify(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    if p.parse_args().check:
        if (RESULTS / "training.svg").read_text() != svg():
            raise SystemExit("training plot differs")
        print("Verified training curves.")
    else:
        print(svg(), end="")
