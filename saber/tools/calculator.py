import ast
import math
import operator

# Define safe math operations
ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

# Define safe math functions
ALLOWED_FUNCTIONS = {
    'sqrt': math.sqrt,
    'sin': math.sin,
    'cos': math.cos,
    'tan': math.tan,
    'log': math.log,
    'ln': math.log,
    'log2': math.log2,
    'log10': math.log10,
    'exp': math.exp,
    'abs': abs,
    'pow': pow,
    'pi': math.pi,
    'e': math.e
}

def safe_eval(node):
    if isinstance(node, ast.Num):  # <number>
        return node.n
    elif isinstance(node, ast.Constant):  # Python 3.8+
        if not isinstance(node.value, (int, float, complex)):
            raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
        return node.value
    elif isinstance(node, ast.BinOp):  # <left> <operator> <right>
        op = ALLOWED_OPERATORS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        # Prevent massive exponentiation (e.g., 99999**99999)
        if type(node.op) == ast.Pow:
            left = safe_eval(node.left)
            right = safe_eval(node.right)
            if right > 1000 or right < -1000:
                raise ValueError("Exponent too large")
            return op(left, right)
        return op(safe_eval(node.left), safe_eval(node.right))
    elif isinstance(node, ast.UnaryOp):  # <operator> <operand> e.g., -1
        op = ALLOWED_OPERATORS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op(safe_eval(node.operand))
    elif isinstance(node, ast.Call):  # <function>(<args>)
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only simple function calls are allowed")
        func = ALLOWED_FUNCTIONS.get(node.func.id)
        if func is None:
            raise ValueError(f"Unsupported function: {node.func.id}")
        args = [safe_eval(arg) for arg in node.args]
        return func(*args)
    elif isinstance(node, ast.Name): # constants like pi or e
        if node.id in ALLOWED_FUNCTIONS:
             return ALLOWED_FUNCTIONS[node.id]
        raise ValueError(f"Unsupported variable: {node.id}")
    else:
        raise TypeError(f"Unsupported expression type: {type(node).__name__}")

def calculate(expression: str) -> str:
    """
    Safely evaluate a mathematical string expression using Python's AST.
    """
    try:
        # Strip potential markdown formatting that model might add
        expression = expression.strip(" `\n")
        
        import re
        
        # Preprocess common mathematical notations to valid Python syntax
        expression = expression.replace("\\times", "*")
        expression = expression.replace("\\cdot", "*")
        expression = expression.replace("\\div", "/")
        expression = expression.replace("\\sqrt", "sqrt")
        expression = expression.replace("^", "**")
        expression = expression.replace("×", "*")
        expression = expression.replace("·", "*")
        expression = expression.replace("÷", "/")
        expression = expression.replace("−", "-") # unicode minus
        expression = expression.replace("{", "(").replace("}", ")")
        expression = expression.replace("[", "(").replace("]", ")")
        
        # Sometimes models use 'x' for multiplication if there are numbers around it (e.g. 3 x 10**8)
        expression = re.sub(r'(?<=\d)\s*x\s*(?=\d)', '*', expression, flags=re.IGNORECASE)
        
        # Handle implicit multiplication: e.g. 2(3+4) -> 2*(3+4) or (2)(3) -> (2)*(3)
        expression = re.sub(r'(?<=\d)\s*\(', '*(', expression)
        expression = re.sub(r'\)\s*\(', ')*(', expression)
        
        # Remove commas from numbers (e.g. 1,000,000 -> 1000000)
        expression = re.sub(r'(?<=\d),(?=\d)', '', expression)
        
        # Parse the expression into an AST
        node = ast.parse(expression, mode='eval').body
        result = safe_eval(node)
        
        # Format the result nicely (prevent super long floats if not needed)
        if isinstance(result, (int, float)):
            if isinstance(result, float) and result.is_integer():
                return str(int(result))
            # Use scientific notation for very large or very small numbers
            if abs(result) > 1e10 or (abs(result) < 1e-4 and result != 0):
                return f"{result:.6e}"
            return f"{result:.8g}"
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"
