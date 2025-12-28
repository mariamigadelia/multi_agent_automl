import pandas as pd
from .base_agent import BaseAgent
from utils.prompts import DATA_CLEANER_SYSTEM_PROMPT, get_data_cleaner_prompt


class DataCleanerAgent(BaseAgent):
    """Agent responsible for data cleaning and quality assurance"""

    def __init__(self, logger, tools):
        super().__init__(
            name="Data Cleaner (The Auditor)",
            system_prompt=DATA_CLEANER_SYSTEM_PROMPT,
            logger=logger,
            tools=tools
        )

    def execute(self, df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
        """
        Executes the data cleaning process
        Returns: (cleaned_dataframe, summary_text)
        """
        self.log_action("Starting Data Audit", f"Received dataset with shape {df.shape}")

        # Step 1: Get metadata
        metadata = self.tools.inspect_metadata(df)

        # Step 2: Get LLM decision
        user_prompt = get_data_cleaner_prompt(metadata)
        llm_response = self.call_llm(user_prompt)

        if "error" in llm_response:
            self.log_action("ERROR", llm_response["error"])
            return df, "Error in LLM processing"

        self.log_action("Analysis Complete", llm_response.get("reasoning", "No reasoning provided"))

        # Step 3: Execute actions
        cleaned_df = df.copy()

        for action in llm_response.get("actions", []):
            tool_name = action.get("tool")
            params = action.get("params", {})
            reason = action.get("reason", "")

            self.log_action(f"Executing: {tool_name}", f"Reason: {reason}\nParams: {params}")

            try:
                if tool_name == "inspect_metadata":
                    # Already called
                    continue
                elif tool_name == "get_column_stats":
                    self.tools.get_column_stats(cleaned_df, params.get("col"))
                elif tool_name == "impute_missing":
                    cleaned_df = self.tools.impute_missing(
                        cleaned_df,
                        params.get("col"),
                        params.get("strategy")
                    )
                elif tool_name == "drop_column":
                    cleaned_df = self.tools.drop_column(cleaned_df, params.get("col"))
                elif tool_name == "convert_dtype":
                    cleaned_df = self.tools.convert_dtype(
                        cleaned_df,
                        params.get("col"),
                        params.get("dtype")
                    )
            except Exception as e:
                self.log_action("ERROR", f"Failed to execute {tool_name}: {str(e)}")

        # Step 4: Save cleaned data
        cleaned_df.to_csv("clean_data.csv", index=False)
        self.log_action("Data Saved", "Saved cleaned data to clean_data.csv")

        summary = llm_response.get("summary", "Cleaning complete")
        self.log_action("Summary", summary)

        return cleaned_df, summary