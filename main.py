import pandas as pd
import os
from dotenv import load_dotenv

from utils.logger import AutoMLLogger
from tools.cleaning_tools import CleaningTools
from tools.feature_tools import FeatureTools
from tools.model_tools import ModelTools

from agents.data_cleaner import DataCleanerAgent
from agents.feature_engineer import FeatureEngineerAgent
from agents.model_trainer import ModelTrainerAgent


def main():
    """Main execution pipeline"""

    # Load environment variables
    load_dotenv()

    # Check for OpenAI API key
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Please set OPENAI_API_KEY in your .env file")

    print("=" * 80)
    print("Multi-Agent AutoML Team")
    print("=" * 80)

    # Get dataset path from user
    dataset_path = input("\nEnter the path to your dataset (CSV): ").strip()

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    # Load dataset
    df = pd.read_csv(dataset_path)
    print(f"\nLoaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    # Get target column
    print("\nAvailable columns:")
    for i, col in enumerate(df.columns, 1):
        print(f"{i}. {col}")

    target_column = input("\nEnter the name of the target column: ").strip()

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset")

    print(f"\nTarget column: {target_column}")
    print(f"Task type: {'Classification' if df[target_column].nunique() < 20 else 'Regression'}")

    # Initialize logger
    logger = AutoMLLogger()

    # Initialize tools
    cleaning_tools = CleaningTools(logger)
    feature_tools = FeatureTools(logger)
    model_tools = ModelTools(logger)

    # Initialize agents
    data_cleaner = DataCleanerAgent(logger, cleaning_tools)
    feature_engineer = FeatureEngineerAgent(logger, feature_tools)
    model_trainer = ModelTrainerAgent(logger, model_tools)

    print("\n" + "=" * 80)
    print("Starting Multi-Agent Pipeline")
    print("=" * 80 + "\n")

    # AGENT 1: Data Cleaner
    print(">>> AGENT 1: Data Cleaner (The Auditor)")
    print("-" * 80)
    cleaned_df, cleaner_summary = data_cleaner.execute(df)
    print(f"\nCleaning complete. New shape: {cleaned_df.shape}")

    # AGENT 2: Feature Engineer
    print("\n>>> AGENT 2: Feature Engineer (The Architect)")
    print("-" * 80)
    engineered_df, engineer_summary = feature_engineer.execute(
        cleaned_df,
        cleaner_summary,
        target_column
    )
    print(f"\nFeature engineering complete. New shape: {engineered_df.shape}")

    # AGENT 3: Model Trainer
    print("\n>>> AGENT 3: Model Trainer (The Coder)")
    print("-" * 80)
    training_results = model_trainer.execute(engineer_summary, target_column)

    # Final summary
    print("\n" + "=" * 80)
    print("Pipeline Complete!")
    print("=" * 80)
    print(f"\nFinal Results:")
    print(f"- Iterations: {training_results['iterations']}")
    print(f"- Best Metrics: {training_results['best_metrics']}")
    print(f"\nFiles Generated:")
    print("- clean_data.csv")
    print("- engineered_data.csv")
    print("- final_report.md")
    print("- logs/automl_run_*.log")

    # Save final report
    logger.save_conversation("final_report.md")

    print("\n✓ Check final_report.md for detailed execution log")
    print("=" * 80)


if __name__ == "__main__":
    main()