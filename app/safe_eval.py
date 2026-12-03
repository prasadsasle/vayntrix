"""Safe arithmetic evaluator for claim formulas. No eval(): only whitelisted AST nodes are executed."""
import ast
import math
import operator as op

_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow, ast.Mod: op.mod}
_UN = {ast.USub: op.neg, ast.UAdd: op.pos}
_FUNCS = {"abs": abs, "sqrt": math.sqrt, "log": math.log, "exp": math.exp, "min": min, "max": max, "round": round}


class FormulaError(ValueError):
    pass


def safe_eval(formula: str, variables: dict) -> float:
    if not isinstance(formula, str) or not formula.strip() or len(formula) > 300:
        raise FormulaError("formula missing or too long")
    try:
        tree = ast.parse(formula.strip(), mode="eval")
    except SyntaxError as e:
        raise FormulaError(f"syntax error: {e.msg}") from None

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.Name):
            if n.id not in variables:
                raise FormulaError(f"unknown fact '{n.id}'")
            return variables[n.id]
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
            return _UN[type(n.op)](ev(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 10:
                raise FormulaError("exponent too large")
            try:
                return _BIN[type(n.op)](a, b)
            except ZeroDivisionError:
                raise FormulaError("division by zero") from None
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            return _FUNCS[n.func.id](*[ev(a) for a in n.args])
        raise FormulaError(f"operation not allowed: {type(n).__name__}")

    try:
        out = float(ev(tree))
    except FormulaError:
        raise
    except Exception as e:   # math domain errors etc.
        raise FormulaError(str(e)) from None
    if math.isnan(out) or math.isinf(out):
        raise FormulaError("result is not finite")
    return out
