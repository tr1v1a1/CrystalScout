"""A final goal is a value, independent of the mutable search route."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from dataclasses import asdict, dataclass

from memory.library import DOMAIN
from physics.edit_geometry import view
from tools.compiler import sandbox
from tools.compiler.protocol import nullable, obj


# ===========================================================
#                       Geometry Fields
# ===========================================================
def geometry_fields():
    """描述母体筛选可用的几何字段及其类型。"""
    flag = nullable(dict(type="boolean"))
    array = dict(type="array", items=dict(type="string"))
    return dict(
        centro=flag,
        heavy=flag,
        rank=nullable(dict(type="integer")),
        rank_min=nullable(dict(type="integer")),
        sg=nullable(dict(type="array", items=dict(type="integer"))),
        any_elements=array,
        elements=array,
        triangle=flag,
        local_inversion=flag,
        min_gap=nullable(dict(type="number")),
    )


def final_schema():
    """构造冻结终态约束的工具参数定义。"""
    return obj(
        **geometry_fields(),
        channel=dict(type="string", enum=["any", "TI_or_TCI", "TSM"]),
        predicate=dict(type="string"),
    )


def validate_filters(data, *, search=False):
    """检查母体筛选条件及各字段的合法范围。"""
    if not isinstance(data, dict):
        raise ValueError("Expected a filter object")
    flags = {"centro", "heavy", "triangle", "local_inversion"}
    if search:
        flags.update(("dual_ti", "unknown_only"))
    result = {}
    for key, value in data.items():
        if key in flags:
            valid = value is None or type(value) is bool
        elif key in ("rank", "rank_min"):
            valid = value is None or (type(value) is int and 0 <= value <= 3)
        elif key == "sg":
            valid = value is None or (
                isinstance(value, (tuple, list))
                and len(value) == 2
                and all(type(i) is int for i in value)
                and 1 <= value[0] <= value[1] <= 230
            )
        elif key == "min_gap":
            valid = value is None
        elif key in ("elements", "any_elements"):
            valid = isinstance(value, (tuple, list)) and all(
                isinstance(x, str) and x in DOMAIN for x in value
            )
        else:
            raise ValueError(f"Unknown filter {key}")
        if not valid:
            raise ValueError(f"Invalid {key} constraint")
        if value is not None and value not in ([], ()):
            result[key] = list(value) if isinstance(value, (tuple, list)) else value
    if result.get("rank", 3) < result.get("rank_min", 0):
        raise ValueError("rank below rank_min")
    return result


# ===========================================================
#                          Final Goal
# ===========================================================
@dataclass(frozen=True)
class FinalGoal:
    """保存编译后固定不变的终态验收条件。"""
    channel: str
    predicate: str
    elements: tuple = ()
    any_elements: tuple = ()
    sg: tuple | None = None
    rank: int | None = None
    rank_min: int | None = None
    centro: bool | None = None
    heavy: bool | None = None
    triangle: bool | None = None
    local_inversion: bool | None = None
    min_gap: float | None = None

    def __post_init__(self):
        """在数据对象建立后检查字段间的约束。"""
        if self.channel not in ("any", "TI_or_TCI", "TSM"):
            raise ValueError("Invalid terminal channel")
        validate_filters(
            {k: v for k, v in asdict(self).items() if k not in ("predicate", "channel")}
        )
        for name in ("elements", "any_elements", "sg"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, tuple(value))
        sandbox.validate_code(self.predicate, final_only=True)

    def evaluate(self, cell):
        """在待评结构上运行冻结的目标谓词。"""
        # Only the current geometry crosses the sandbox boundary.
        return sandbox.evaluate(self.predicate, {}, {}, view(cell), final_only=True)

    def check_example(self, cell):
        """检查给定样例能否满足声明的终态要求。"""
        # A false response is valid. An edit may satisfy a goal its parent fails.
        try:
            self.evaluate(cell)
        except ValueError as exc:
            raise ValueError(
                f"Final predicate failed on a sample. Return a bool for every child. {exc}"
            ) from exc

    def record(self):
        """将当前对象转换为可序列化的记录。"""
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_tool(cls, data):
        """从已验证的工具参数建立终态目标。"""
        if (
            not isinstance(data, dict)
            or data.keys() != final_schema()["properties"].keys()
        ):
            raise ValueError(
                "Supply every final_goal field. Use null for unused flags and [] for elements"
            )
        return cls(**data)
