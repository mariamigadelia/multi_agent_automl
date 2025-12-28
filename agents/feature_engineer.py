import pandas as pd
from .base_agent import BaseAgent
from utils.prompts import FEATURE_ENGINEER_SYSTEM_PROMPT, get_feature_engineer_prompt


class FeatureEngineerAgent(BaseAgent):
    """Agent responsible for feature engineering and selection"""

    def __init__(self, logger, tools):
        super().__init__(
            name="Feature Engineer (The Architect)",
            system_prompt=FEATURE_ENGINEER_SYSTEM_PROMPT,
            logger=logger,
            tools=tools
        )

    def execute(self, df: pd.DataFrame, cleaner_summary: str, target_column: str) -> tuple[pd.DataFrame, str]:
        """
        Executes feature engineering process
        Returns: (engineered_dataframe, summary_text)
        """
        self.log_action("Starting Feature Engineering",
                        f"Received dataset with shape {df.shape}\nTarget: {target_column}")

        # Step 1: Prepare data info
        data_info = {
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "target": target_column,
            "numeric_columns": df.select_dtypes(include=['number']).columns.tolist(),
            "categorical_columns": df.select_dtypes(include=['object', 'category']).columns.tolist()
        }

        # Step 2: Get LLM decision
        user_prompt = get_feature_engineer_prompt(cleaner_summary, data_info)
        llm_response = self.call_llm(user_prompt)

        if "error" in llm_response:
            self.log_action("ERROR", llm_response["error"])
            return df, "Error in LLM processing"

        self.log_action("Strategy Determined", llm_response.get("reasoning", "No reasoning provided"))

        # Step 3: Execute actions
        engineered_df = df.copy()

        for action in llm_response.get("actions", []):
            tool_name = action.get("tool")
            params = action.get("params", {})
            reason = action.get("reason", "")

            self.log_action(f"Executing: {tool_name}", f"Reason: {reason}\nParams: {params}")

            try:
                if tool_name == "create_interaction":
                    engineered_df = self.tools.create_interaction(
                        engineered_df,
                        params.get("col1"),
                        params.get("col2"),
                        params.get("operation"),
                        params.get("new_col_name")
                    )
                elif tool_name == "encode_categorical":
                    engineered_df = self.tools.encode_categorical(
                        engineered_df,
                        params.get("col"),
                        params.get("method")
                    )
                elif tool_name == "create_polynomial":
                    engineered_df = self.tools.create_polynomial(
                        engineered_df,
                        params.get("col"),
                        params.get("degree")
                    )
                elif tool_name == "create_binning":
                    engineered_df = self.tools.create_binning(
                        engineered_df,
                        params.get("col"),
                        params.get("n_bins")
                    )
                elif tool_name == "correlation_analysis":
                    correlations = self.tools.correlation_analysis(
                        engineered_df,
                        params.get("target", target_column)
                    )
                    self.log_action("Correlation Analysis", str(correlations))
                elif tool_name == "select_top_features":
                    engineered_df = self.tools.select_top_features(
                        engineered_df,
                        params.get("target", target_column),
                        params.get("k")
                    )
            except Exception as e:
                self.log_action("ERROR", f"Failed to execute {tool_name}: {str(e)}")

        # Step 4: Save engineered data
        engineered_df.to_csv("engineered_data.csv", index=False)
        self.log_action("Data Saved", "Saved engineered data to engineered_data.csv")

        summary = llm_response.get("summary", "Feature engineering complete")
        self.log_action("Summary", summary)

        return engineered_df, summary