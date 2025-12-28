import re
import pandas as pd
from .base_agent import BaseAgent
from utils.prompts import MODEL_TRAINER_SYSTEM_PROMPT, get_model_trainer_prompt


class ModelTrainerAgent(BaseAgent):
    """Agent responsible for model training and iteration"""

    def __init__(self, logger, tools):
        super().__init__(
            name="Model Trainer (The Coder)",
            system_prompt=MODEL_TRAINER_SYSTEM_PROMPT,
            logger=logger,
            tools=tools
        )
        self.max_iterations = 3

    def execute(self, engineer_summary: str, target_column: str) -> dict:
        """
        Executes model training with iterative improvement
        Returns: dict with final metrics and code
        """
        self.log_action("Starting Model Training",
                        f"Target: {target_column}\nMax iterations: {self.max_iterations}")

        # Load engineered data
        df = pd.read_csv("engineered_data.csv")

        data_info = {
            "shape": df.shape,
            "columns": list(df.columns),
            "target": target_column,
            "task_type": "classification" if df[target_column].nunique() < 20 else "regression"
        }

        self.log_action("Data Loaded", f"Shape: {data_info['shape']}, Task: {data_info['task_type']}")

        iteration = 0
        previous_metrics = None
        best_metrics = None
        best_code = None

        while iteration < self.max_iterations:
            self.log_action(f"Iteration {iteration + 1}", "Generating training code...")

            # Step 1: Get LLM to generate code
            user_prompt = get_model_trainer_prompt(
                engineer_summary,
                data_info,
                iteration,
                previous_metrics
            )
            llm_response = self.call_llm(user_prompt, temperature=0.5)

            if "error" in llm_response:
                self.log_action("ERROR", llm_response["error"])
                break

            self.log_action("Strategy", llm_response.get("reasoning", "No reasoning provided"))

            code = llm_response.get("code", "")

            if not code:
                self.log_action("ERROR", "No code generated")
                break

            self.log_action("Code Generated", f"```python\n{code}\n```")

            # Step 2: Execute the code
            execution_result = self.tools.execute_python_code(code)

            if not execution_result["success"]:
                self.log_action("Execution Failed",
                                f"Error: {execution_result['error']}\n{execution_result['stderr']}")
                iteration += 1
                continue

            # Step 3: Parse metrics from output
            output = execution_result["stdout"]
            self.log_action("Execution Output", output)

            metrics = self._parse_metrics(output, data_info["task_type"])

            if metrics:
                self.log_action("Metrics Extracted", str(metrics))

                # Track best metrics
                if best_metrics is None or self._is_better(metrics, best_metrics, data_info["task_type"]):
                    best_metrics = metrics
                    best_code = code

                previous_metrics = metrics

            # Step 4: Check if LLM is satisfied
            is_satisfactory = llm_response.get("is_satisfactory", False)

            if is_satisfactory:
                self.log_action("Training Complete", "LLM determined the model is satisfactory")
                break

            iteration += 1

        # Final summary
        final_summary = {
            "iterations": iteration + 1,
            "best_metrics": best_metrics,
            "best_code": best_code,
            "task_type": data_info["task_type"]
        }

        self.log_action("Final Results", str(best_metrics))

        return final_summary

    def _parse_metrics(self, output: str, task_type: str) -> dict:
        """Extracts metrics from code output"""
        metrics = {}

        if task_type == "classification":
            # Look for accuracy, precision, recall, f1
            patterns = {
                "accuracy": r"accuracy[:\s]+([0-9.]+)",
                "precision": r"precision[:\s]+([0-9.]+)",
                "recall": r"recall[:\s]+([0-9.]+)",
                "f1": r"f1[:\s]+([0-9.]+)"
            }
        else:
            # Look for rmse, mae, r2
            patterns = {
                "rmse": r"rmse[:\s]+([0-9.]+)",
                "mae": r"mae[:\s]+([0-9.]+)",
                "r2": r"r2[:\s]+([0-9.]+)"
            }

        for metric_name, pattern in patterns.items():
            match = re.search(pattern, output.lower())
            if match:
                metrics[metric_name] = float(match.group(1))

        return metrics if metrics else None

    def _is_better(self, current: dict, best: dict, task_type: str) -> bool:
        """Determines if current metrics are better than best"""
        if task_type == "classification":
            # Higher accuracy is better
            return current.get("accuracy", 0) > best.get("accuracy", 0)
        else:
            # Lower RMSE is better
            return current.get("rmse", float('inf')) < best.get("rmse", float('inf'))