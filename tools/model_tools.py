import sys
import io
import traceback
from typing import Dict, Any


class ModelTools:
    """Tools for the Model Trainer Agent"""

    def __init__(self, logger):
        self.logger = logger

    def execute_python_code(self, code: str) -> Dict[str, Any]:
        """
        Executes Python code and captures output
        Returns dict with stdout, stderr, and any errors
        """
        # Capture stdout and stderr
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        redirected_output = io.StringIO()
        redirected_error = io.StringIO()
        sys.stdout = redirected_output
        sys.stderr = redirected_error

        result = {
            "success": False,
            "stdout": "",
            "stderr": "",
            "error": None
        }

        try:
            # Execute the code
            exec_globals = {}
            exec(code, exec_globals)

            result["success"] = True
            result["stdout"] = redirected_output.getvalue()
            result["stderr"] = redirected_error.getvalue()

            self.logger.log_tool_call("Model Trainer", "execute_python_code",
                                      {"code_length": len(code)},
                                      "Code executed successfully")

        except Exception as e:
            result["error"] = str(e)
            result["stderr"] = redirected_error.getvalue() + "\n" + traceback.format_exc()

            self.logger.logger.error(f"Code execution failed: {str(e)}")

        finally:
            # Restore stdout and stderr
            sys.stdout = old_stdout
            sys.stderr = old_stderr

        return result