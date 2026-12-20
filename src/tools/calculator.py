"""Calculator tool: exact arithmetic, so the model never does sums in its head."""

import ast
import operator
from collections.abc import Callable, Mapping

from tools.base import Tool, ToolError, ToolResult

# Powers are left out on purpose: 9**9**9 would hang the program.
_BINARY: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_MAX_LENGTH = 200


def evaluate(expression: str) -> float:
    """Evaluate + - * / and brackets. The text is parsed, never run as code."""
    if len(expression) > _MAX_LENGTH:
        raise ToolError(f"The expression is longer than {_MAX_LENGTH} characters.")

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](visit(node.operand))
        raise ToolError("Only plain numbers, brackets and + - * / are allowed.")

    try:
        return visit(ast.parse(expression.strip(), mode="eval").body)
    except ZeroDivisionError as error:
        raise ToolError("The expression divides by zero.") from error
    except (SyntaxError, ValueError, OverflowError, RecursionError, MemoryError) as error:
        raise ToolError("The expression is not valid. Write numbers without $, % or commas.") from error


def calculate(expression: str) -> ToolResult:
    return ToolResult(data={"expression": expression, "result": round(evaluate(expression), 6)})


def create_calculator(text: Mapping[str, str]) -> Tool:
    return Tool(
        name="calculate",
        description=text["calculate"],
        parameters={
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": text["calculate.expression"]},
            },
            "required": ["expression"],
        },
        run=calculate,
        describe_call=lambda args: f"Calculator - {args.get('expression', '')}",
        needs_known_numbers=True,
    )
