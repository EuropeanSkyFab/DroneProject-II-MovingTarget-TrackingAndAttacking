"""测试参数基线：生产参数从 launch 解析，能力参数单独声明。

生产参数直接读 ``launch/algorithm.launch.py`` 里的参数字典，测试不再手写
第二份副本；launch 改了，生产基线自动跟着改。能力参数用于“极限能力”测试，
只说明算法在更快的速度和更大的单帧位移下能做什么，不能当成交付验收结论。
"""

from __future__ import annotations

import ast
import re
from math import radians
from pathlib import Path

from algorithm_pkg.plan_params import PlanParams

LAUNCH_PATH = (
    Path(__file__).resolve().parents[2] / "launch" / "algorithm.launch.py"
)

# launch 里每个参数写成一个 dict：{'name': value}，值不含花括号。
_ENTRY = re.compile(r"\{\s*'([a-z_]+)'\s*:\s*([^{}]+?)\s*\}")


def parse_launch_values(source: str | None = None) -> dict[str, object]:
    """把 launch 文件里的参数字典解析成普通字典。

    参数名按 launch 书写约定只含小写字母和下划线；值用 ``ast.literal_eval``
    求值，支持数字、布尔、字符串和列表。
    """
    text = LAUNCH_PATH.read_text(encoding="utf-8") if source is None else source
    values: dict[str, object] = {}
    for name, raw in _ENTRY.findall(text):
        values[name] = ast.literal_eval(raw.strip().rstrip(","))
    if len(values) < 30:
        raise AssertionError(f"launch 参数解析不完整：只解析到 {len(values)} 个")
    return values


LAUNCH_VALUES = parse_launch_values()

# 生产基线：与 launch 同源。只取 PlanParams 认识的字段，其余参数由节点使用。
PRODUCTION_PARAMS = PlanParams(
    **{
        name: value
        for name, value in LAUNCH_VALUES.items()
        if name in PlanParams.__dataclass_fields__
    }
)

# 能力基线：旧的行为测试基线，保留用于极限能力测试，不参与交付验收。
CAPABILITY_PARAMS = PlanParams(
    v_max=4.50,
    v_max_intercept=7.60,
    v_max_attack=14.80,
    a_max=9.79,
    yaw_rate_max=radians(172.4),
    max_step=0.74,
)
