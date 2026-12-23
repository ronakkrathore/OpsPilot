
import json
import sys
import traceback


def main():
    try:
        request = json.load(sys.stdin)

        code = request.get("code")
        data = request.get("data", {})

        if not isinstance(code, str) or not code.strip():
            raise ValueError("Python code cannot be empty")

        if not isinstance(data, dict):
            raise ValueError("Input data must be a JSON object")

        namespace = {
            "__builtins__": __builtins__,
            "data": data,
        }

        exec(compile(code, "<analysis>", "exec"), namespace)

        result = namespace.get("result")

        print(json.dumps({
            "success": True,
            "result": result,
        }, default=str))

    except Exception as exc:
        print(json.dumps({
            "success": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }))
        sys.exit(1)


if __name__ == "__main__":
    main()