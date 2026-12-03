"""Interpret short episode-local skill calls without giving the router a Python runtime."""
import ast
import inspect


def run_cell(robot, code, functions):
    """A cell has 1-4 calls. Each can depend on the previous result's ok or measured fields."""
    if not isinstance(code, str) or len(code) > 1600:
        raise ValueError("send up to 1600 characters of skill calls")
    steps = []
    for statement in ast.parse(code).body:
        condition = None
        if isinstance(statement, ast.If):
            if statement.orelse or len(statement.body) != 1:
                raise ValueError("use one call after if ok or if not ok")
            condition = ast.unparse(statement.test)
            if condition not in ("ok", "not ok"):
                raise ValueError("only if ok or if not ok is supported")
            statement = statement.body[0]
        call = statement.value if isinstance(statement, ast.Expr) else None
        if not isinstance(call, ast.Call) or call.args:
            raise ValueError("use a listed skill with named arguments")
        name = ast.unparse(call.func)
        if name not in functions:
            raise ValueError(f"unknown skill: {name}")
        args = {}
        for kw in call.keywords:
            if kw.arg is None or kw.arg in args:
                raise ValueError("use unique named arguments")
            expr = kw.value
            if (isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name)
                    and expr.value.id == "measured" and isinstance(expr.slice, ast.Constant)
                    and isinstance(expr.slice.value, str)):
                args[kw.arg] = (True, expr.slice.value)
            else:
                args[kw.arg] = (False, ast.literal_eval(expr))
        inspect.signature(functions[name]).bind(robot, **args)
        steps.append((condition, name, args))
    if not 1 <= len(steps) <= 4:
        raise ValueError("use one to four calls per cell")
    result = {"ok": True, "measured": {}, "why": "start"}
    history = []
    for condition, name, arguments in steps:
        if condition and (condition == "ok") != bool(result["ok"]):
            continue
        params = {}
        for key, (reference, value) in arguments.items():
            if reference and value not in result["measured"]:
                return {"ok": False, "measured": {"calls": history}, "why": f"missing measurement {value}"}
            params[key] = result["measured"][value] if reference else value
        result = functions[name](robot, **params)
        history.append({"skill": name, "args": params, "result": result})
    return {**result, "measured": {**result["measured"], "calls": history}}
