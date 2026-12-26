"""Small, non-reflective interpreter for public crystal predicates.

Every parse and invocation runs under an isolated interpreter. Only JSON crosses
the pipe. Attribute access, mutation, imports and arbitrary call targets have
no grammar or runtime representation.
"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import ast
import json
import math
import operator
import subprocess
import sys
from pathlib import Path


# ===========================================================
#                 Configuration and Constants
# ===========================================================
MAX_STEPS = 200_000
MAX_SECONDS = 3.0
MAX_SOURCE = 8192
MAX_ITEMS = 32768
MAX_WIRE = 4 * 1024 * 1024
ARGS = ("parent", "action", "child")
CELL_KEYS = frozenset(
    """num_sites volume volume_per_atom lattice abc angles conv_abc Z symbols
frac_coords cart_coords space_group crystal_system point_group is_centrosymmetric
primitive_electrons watanabe_mult equivalent_atoms wyckoffs conv_multiplicities
site_symmetries site_has_inversion""".split()
)
ACTION_KEYS = frozenset(("operation", "sites", "from_Z", "to_Z"))
BUILTINS = {
    f.__name__: f
    for f in (
        all,
        any,
        min,
        max,
        sum,
        len,
        abs,
        round,
        sorted,
        set,
        list,
        tuple,
        range,
        enumerate,
        zip,
    )
}
PRIMITIVES = {
    "el_info",
    "first_shell",
    "periodic_bonds",
    "min_pair_ratio",
    "periodic_ranks",
}
CALLS = set(BUILTINS) | PRIMITIVES
BIN = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
CMP = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.Gt: operator.gt,
    ast.LtE: operator.le,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}
ALLOWED = (
    ast.Assign,
    ast.For,
    ast.If,
    ast.Return,
    ast.Name,
    ast.Store,
    ast.Load,
    ast.Constant,
    ast.Tuple,
    ast.List,
    ast.Set,
    ast.Dict,
    ast.Subscript,
    ast.Slice,
    ast.BoolOp,
    ast.Or,
    ast.And,
    ast.UnaryOp,
    ast.Not,
    ast.USub,
    ast.UAdd,
    ast.BinOp,
    ast.Compare,
    ast.IfExp,
    ast.ListComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.Call,
    ast.keyword,
    *BIN,
    *CMP,
)


# ===========================================================
#               Predicate Validation and Errors
# ===========================================================
class Rejected(ValueError):
    """表示谓词语法、访问范围或执行预算不符合约束。"""
    pass


def scalar(value):
    """检查谓词使用的标量是否在允许范围内。"""
    if value is None or type(value) is bool:
        return value
    if type(value) in (float, int) and abs(value) <= 1e15 and math.isfinite(value):
        return value
    if type(value) is str and len(value) <= 160 and not value.startswith("_"):
        return value
    raise Rejected("Unsupported scalar")


def check_target(target):
    """限制赋值目标，防止改写宿主数据。"""
    if isinstance(target, (ast.List, ast.Tuple)):
        for item in target.elts:
            check_target(item)
    elif not isinstance(target, ast.Name) or target.id in CALLS or target.id in ARGS:
        raise Rejected("Local variables only")


def parse(source, *, final_only=False):
    """把谓词源码解析为受限语法树并检查允许的操作。"""
    if type(source) is not str or len(source.encode()) > MAX_SOURCE:
        raise Rejected("Source size")
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise Rejected("One predicate required")
    f = tree.body[0]
    a = f.args
    if (
        f.name != "predicate"
        or tuple(x.arg for x in a.args) != ARGS
        or f.decorator_list
        or f.returns
        or a.posonlyargs
        or a.defaults
        or a.kwonlyargs
        or a.vararg
        or a.kwarg
        or any(x.annotation for x in a.args)
        or getattr(f, "type_params", None)
    ):
        raise Rejected("Signature")
    nodes = [n for stmt in f.body for n in ast.walk(stmt)]
    if len(nodes) > 1500 or not any(isinstance(n, ast.Return) for n in nodes):
        raise Rejected("Predicate size or missing return")
    names = set(ARGS) | {
        n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    for node in nodes:
        if (
            final_only
            and isinstance(node, ast.Name)
            and node.id in ("parent", "action")
        ):
            raise Rejected(
                "Final predicate may read child only, never parent or action"
            )
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Add)
            and any(
                isinstance(side, (ast.List, ast.ListComp, ast.Tuple))
                for side in (node.left, node.right)
            )
        ):
            raise Rejected(
                "Numeric + only. For max([0] + xs) use max(0, max(xs, default=0))"
            )
        if type(node) not in ALLOWED:
            raise Rejected("Forbidden syntax " + type(node).__name__)
        if isinstance(node, ast.Constant):
            scalar(node.value)
        if isinstance(node, ast.Name) and (
            node.id.startswith("_") or node.id not in names | CALLS
        ):
            raise Rejected("Unbound or private name")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in CALLS:
                raise Rejected("Forbidden call")
            keys = [k.arg for k in node.keywords]
            if len(set(keys)) != len(keys) or not set(keys) <= {
                "tol",
                "factor",
                "sites",
                "sites_a",
                "sites_b",
                "reverse",
                "default",
                "start",
            }:
                raise Rejected("Forbidden keyword")
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1:
                raise Rejected("One assignment target")
            check_target(node.targets[0])
        if isinstance(node, (ast.For, ast.comprehension)):
            check_target(node.target)
            if getattr(node, "is_async", False) or getattr(node, "orelse", []):
                raise Rejected("Loop form")
        if isinstance(node, ast.Dict) and None in node.keys:
            raise Rejected("No unpacking mappings")
    return f.body


# ===========================================================
#                         Interpreter
# ===========================================================
class Interpreter:
    """在受限作用域和计算预算内求值谓词。"""
    def __init__(self, row, primitives):
        """Initialize Interpreter state and dependencies."""
        self.steps = MAX_STEPS
        self.env = row.copy()
        self.functions = {**BUILTINS, **primitives}

    def charge(self, amount=1):
        """从可用预算中扣除本次操作的开销。"""
        self.steps -= amount
        if self.steps < 0:
            raise Rejected("Step limit")

    def collection(self, x):
        """检查集合大小和元素是否符合解释器限制。"""
        if type(x) not in (list, tuple, set, dict, range, str) or len(x) > MAX_ITEMS:
            raise Rejected("Collection limit")
        self.charge(len(x))
        return x

    def bind(self, target, value):
        """将赋值结果绑定到解释器的局部变量。"""
        if isinstance(target, ast.Name):
            self.env[target.id] = value
        else:
            for sub, item in zip(target.elts, self.collection(value), strict=True):
                self.bind(sub, item)

    def statements(self, body):
        """依次解释语句并处理提前返回。"""
        for stmt in body:
            self.charge()
            if isinstance(stmt, ast.Assign):
                self.bind(stmt.targets[0], self.visit(stmt.value))
            elif isinstance(stmt, ast.Return):
                value = self.visit(stmt.value)
                if type(value) is not bool:
                    raise Rejected("Return a boolean")
                return value
            elif isinstance(stmt, ast.If):
                result = self.statements(
                    stmt.body if self.visit(stmt.test) else stmt.orelse
                )
                if result is not None:
                    return result
            elif isinstance(stmt, ast.For):
                for item in self.collection(self.visit(stmt.iter)):
                    self.charge()
                    self.bind(stmt.target, item)
                    result = self.statements(stmt.body)
                    if result is not None:
                        return result
            else:
                raise Rejected("Unexpected statement")

    def comprehension(self, node, depth=0):
        """按受限迭代规则求值推导式。"""
        if depth == len(node.generators):
            yield self.visit(node.elt)
            return
        group = node.generators[depth]
        for item in self.collection(self.visit(group.iter)):
            self.charge()
            self.bind(group.target, item)
            if all(self.visit(cond) for cond in group.ifs):
                yield from self.comprehension(node, depth + 1)

    def call(self, node):
        """分派允许的函数调用。"""
        name = node.func.id
        if (
            name in ("any", "all")
            and len(node.args) == 1
            and not node.keywords
            and isinstance(node.args[0], ast.GeneratorExp)
        ):
            before, self.env = self.env, self.env.copy()
            try:
                return BUILTINS[name](self.comprehension(node.args[0]))
            finally:
                self.env = before
        args = [self.visit(a) for a in node.args]
        kw = {k.arg: self.visit(k.value) for k in node.keywords}
        if name in ("first_shell", "periodic_bonds", "min_pair_ratio"):
            if not args or not any(args[0] is self.env[k] for k in ("parent", "child")):
                raise Rejected("Original public cell required")
            self.charge(len(args[0]["Z"]) ** 2)
        if name in (
            "zip",
            "enumerate",
            "sorted",
            "sum",
            "min",
            "max",
            "all",
            "any",
            "list",
            "set",
            "tuple",
            "periodic_ranks",
        ):
            for arg in args:
                if type(arg) in (list, tuple, set, dict, range, str):
                    self.collection(arg)
        if name == "round" and len(args) > 1 and abs(args[1]) > 15:
            raise Rejected("Precision")
        result = self.functions[name](*args, **kw)
        if name in ("zip", "enumerate"):
            result = list(result)
        if type(result) in (list, tuple, dict, range, set):
            return self.collection(result)
        return scalar(result)

    def visit(self, node):
        """按语法节点类型解释表达式。"""
        self.charge()
        if isinstance(node, ast.Name):
            return self.env[node.id]
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Subscript):
            obj, index = self.visit(node.value), self.visit(node.slice)
            if isinstance(index, slice):
                return self.collection(obj[index])
            return obj[index]
        if isinstance(node, ast.Slice):
            return slice(
                *(
                    self.visit(x) if x else None
                    for x in (node.lower, node.upper, node.step)
                )
            )
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return {ast.List: list, ast.Tuple: tuple, ast.Set: set}[type(node)](
                self.visit(x) for x in node.elts
            )
        if isinstance(node, ast.Dict):
            return {
                self.visit(k): self.visit(v) for k, v in zip(node.keys, node.values)
            }
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            before, self.env = self.env, self.env.copy()
            try:
                # Materialize within the same bounded lexical frame, never expose iterators.
                return self.collection(
                    (set if isinstance(node, ast.SetComp) else list)(
                        self.comprehension(node)
                    )
                )
            finally:
                self.env = before
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, ast.BoolOp):
            for part in node.values:
                x = self.visit(part)
                if bool(x) == isinstance(node.op, ast.Or):
                    return x
            return x
        if isinstance(node, ast.IfExp):
            return self.visit(node.body if self.visit(node.test) else node.orelse)
        if isinstance(node, ast.UnaryOp):
            x = self.visit(node.operand)
            return scalar(
                {
                    ast.UAdd: operator.pos,
                    ast.USub: operator.neg,
                    ast.Not: operator.not_,
                }[type(node.op)](x)
            )
        if isinstance(node, ast.BinOp):
            a, b = self.visit(node.left), self.visit(node.right)
            if type(a) not in (int, float) or type(b) not in (int, float):
                raise Rejected(
                    "Numeric arithmetic only. No list +. Use max(xs, default=0) for an empty list"
                )
            if isinstance(node.op, ast.Pow) and abs(b) > 12:
                raise Rejected("Exponent")
            return scalar(BIN[type(node.op)](a, b))
        if isinstance(node, ast.Compare):
            a = self.visit(node.left)
            for op, term in zip(node.ops, node.comparators):
                b = self.visit(term)
                if isinstance(op, (ast.In, ast.NotIn)):
                    self.collection(b)
                if not CMP[type(op)](a, b):
                    return False
                a = b
            return True
        raise Rejected("Unexpected expression")


# ===========================================================
#                 Partial Predicate Evaluation
# ===========================================================
class Partial(Interpreter):
    """Prove Boolean outcomes on incomplete rows. None means run the full predicate."""

    def call(self, node):
        """分派允许的函数调用。"""
        if node.func.id in PRIMITIVES - {"el_info"}:
            raise KeyError("geometry")
        return super().call(node)

    def truth(self, expr):
        """在信息不完整时区分确定和未知的布尔结果。"""
        self.charge()
        if isinstance(expr, ast.BoolOp):
            decisive = isinstance(expr.op, ast.Or)
            uncertain = False
            for part in expr.values:
                value = self.truth(part)
                if value is decisive:
                    return decisive
                uncertain |= value is None
            return None if uncertain else not decisive
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
            value = self.truth(expr.operand)
            return None if value is None else not value
        if isinstance(expr, ast.IfExp):
            condition = self.truth(expr.test)
            if condition is not None:
                return self.truth(expr.body if condition else expr.orelse)
            left, right = self.truth(expr.body), self.truth(expr.orelse)
            return left if left is right else None
        try:
            return bool(self.visit(expr))
        except (KeyError, TypeError, IndexError, ArithmeticError, ValueError):
            return None

    def paths(self, body):
        """枚举部分信息下仍可能到达的执行路径。"""
        for i, stmt in enumerate(body):
            self.charge()
            if isinstance(stmt, ast.Return):
                return self.truth(stmt.value)
            if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
                name = stmt.targets[0].id
                try:
                    self.env[name] = self.visit(stmt.value)
                except (KeyError, TypeError, IndexError, ArithmeticError, ValueError):
                    self.env.pop(name, None)
                continue
            if not isinstance(stmt, ast.If):
                return None
            test = self.truth(stmt.test)
            tail = body[i + 1 :]
            if test is not None:
                return self.paths((stmt.body if test else stmt.orelse) + tail)
            before = self.env.copy()
            left = self.paths(stmt.body + tail)
            self.env = before
            if left is None:
                return None
            right = self.paths(stmt.orelse + tail)
            return left if left is right else None
        return None

    def prove(self, program):
        """检查当前已知字段是否足以确定谓词结果。"""
        # An incomplete mapping cannot be observed as a whole, e.g. via len(child).
        # Identity and unordered iteration can depend on the isolated process.
        for stmt in program:
            for node in ast.walk(stmt):
                if isinstance(node, (ast.Is, ast.IsNot, ast.Set, ast.SetComp)):
                    return None
                if isinstance(node, ast.Call) and node.func.id == "set":
                    return None
                for arg in ast.iter_child_nodes(node):
                    if isinstance(arg, ast.Name) and arg.id in ("parent", "child"):
                        if isinstance(node, ast.Call) and node.func.id in PRIMITIVES - {
                            "el_info"
                        }:
                            continue
                        if not isinstance(node, ast.Subscript) or node.value is not arg:
                            return None
        try:
            return self.paths(program)
        except (Rejected, RecursionError):
            return None


def _worker():
    """在隔离进程中读取并执行一批谓词任务。"""
    import os
    import resource

    os.environ.clear()
    # 隔离进程只加载无第三方依赖的周期几何函数，不能依赖宿主的模块搜索路径。
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "physics"))
    import periodic

    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.platform == "linux":
        resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))

    def forbid(event, args):
        """拒绝超出允许范围的操作。"""
        if event.startswith(
            ("open", "import", "socket.", "os.", "subprocess.", "ctypes.", "exec")
        ):
            raise PermissionError("Unavailable")

    sys.addaudithook(forbid)
    try:
        data = json.loads(sys.stdin.buffer.read(MAX_WIRE + 1))
        table = {e[k]: e for e in data["elements"] for k in ("Z", "symbol")}

        def lookup(key):
            """按允许的键类型访问容器。"""
            if type(key) not in (int, str):
                raise Rejected("Expected element")
            return table[key]

        functions = dict(
            el_info=lookup,
            first_shell=periodic.first_shell,
            periodic_ranks=periodic.periodic_ranks,
            periodic_bonds=lambda v, *a, **k: periodic.bonds(v, lookup, *a, **k),
            min_pair_ratio=lambda v, *a, **k: periodic.minimum_ratio(
                v, lookup, *a, **k
            ),
        )
        programs = [
            parse(code, final_only=data.get("final_only", False))
            for code in data["sources"]
        ]
        output = []
        for row in data["rows"]:
            if (
                set(row) != set(ARGS)
                or not row["action"].keys() <= ACTION_KEYS
                or any(not row[k].keys() <= CELL_KEYS for k in ("parent", "child"))
            ):
                raise Rejected("Public fields only")
            for cell in (row["parent"], row["child"]):
                for field in (
                    "Z",
                    "symbols",
                    "abc",
                    "angles",
                    "conv_abc",
                    "equivalent_atoms",
                    "wyckoffs",
                    "conv_multiplicities",
                    "site_symmetries",
                    "site_has_inversion",
                ):
                    if field in cell:
                        cell[field] = tuple(cell[field])
            if data.get("partial"):
                output.append([Partial(row, functions).prove(p) for p in programs])
                continue
            values = [
                Interpreter(row, functions).statements(program) for program in programs
            ]
            if any(type(x) is not bool for x in values):
                raise Rejected("Missing boolean return")
            output.append(values)
        print(json.dumps({"values": output}))
    except Exception as exc:
        print(
            json.dumps(
                {
                    "error": (
                        str(exc)[:120] if type(exc) is Rejected else type(exc).__name__
                    )
                }
            )
        )


# ===========================================================
#                  Batch Predicate Execution
# ===========================================================
def _batch(sources, rows, timeout, partial=False, *, final_only=False):
    """批量提交几何记录，按输入顺序取回谓词判定。"""
    from physics.crystal_primitives import el_info

    payload = json.dumps(
        dict(
            sources=sources,
            rows=rows,
            partial=partial,
            final_only=final_only,
            elements=[el_info(i) for i in range(1, 119)],
        ),
        allow_nan=False,
        separators=(",", ":"),
    ).encode()
    if len(payload) > MAX_WIRE:
        raise Rejected("Message length")
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve())],
            env={},
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=min(MAX_SECONDS, timeout),
            check=True,
        )
        reply = json.loads(proc.stdout)
    except (subprocess.SubprocessError, ValueError) as exc:
        raise Rejected("Isolated interpreter stopped") from exc
    if "error" in reply:
        raise Rejected(reply["error"])
    if len(reply["values"]) != len(rows):
        raise Rejected("Short reply")
    return reply["values"]


def run_many(sources, rows, *, timeout=MAX_SECONDS, partial=False):
    """Batch the pipe only. Each row and predicate gets a new 200,000-step interpreter."""
    if not 1 <= len(sources) <= 8:
        raise Rejected("Program count")
    if not rows:
        return _batch(sources, [], timeout, partial)
    output = []
    for i in range(0, len(rows), 48):
        output.extend(_batch(sources, rows[i : i + 48], timeout, partial))
    return output


def validate_code(source, *, final_only=False):
    """在不执行谓词的情况下检查其定义。"""
    _batch([source], [], MAX_SECONDS, final_only=final_only)


def evaluate(source, parent, action, child, *, timeout=MAX_SECONDS, final_only=False):
    """在给定母体、编辑和子结构上求值。"""
    return _batch(
        [source],
        [dict(parent=parent, action=action, child=child)],
        timeout,
        final_only=final_only,
    )[0][0]


# ===========================================================
#                      Script Entry Point
# ===========================================================
if __name__ == "__main__":
    _worker()
