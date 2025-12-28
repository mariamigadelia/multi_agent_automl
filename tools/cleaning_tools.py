import pandas as pd
import numpy as np
from typing import Dict, Any, List


class CleaningTools:
    """Tools for the Data Cleaner Agent"""

    def __init__(self, logger):
        self.logger = logger

    def inspect_metadata(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Returns comprehensive metadata about the dataset"""
        metadata = {
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "null_counts": df.isnull().sum().to_dict(),
            "null_percentages": (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
            "memory_usage": f"{df.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB"
        }

        self.logger.log_tool_call("Data Cleaner", "inspect_metadata", {},
                                  f"Shape: {metadata['shape']}, Columns: {len(metadata['columns'])}")

        return metadata

    def get_column_stats(self, df: pd.DataFrame, col: str) -> Dict[str, Any]:
        """Returns detailed statistics for a specific column"""
        stats = {
            "name": col,
            "dtype": str(df[col].dtype),
            "null_count": int(df[col].isnull().sum()),
            "unique_count": int(df[col].nunique()),
        }

        if pd.api.types.is_numeric_dtype(df[col]):
            stats.update({
                "mean": float(df[col].mean()) if not df[col].isnull().all() else None,
                "median": float(df[col].median()) if not df[col].isnull().all() else None,
                "std": float(df[col].std()) if not df[col].isnull().all() else None,
                "min": float(df[col].min()) if not df[col].isnull().all() else None,
                "max": float(df[col].max()) if not df[col].isnull().all() else None,
            })
        else:
            value_counts = df[col].value_counts().head(10).to_dict()
            stats["top_values"] = {str(k): int(v) for k, v in value_counts.items()}

        self.logger.log_tool_call("Data Cleaner", "get_column_stats", {"col": col},
                                  f"Unique: {stats['unique_count']}, Nulls: {stats['null_count']}")

        return stats

    def impute_missing(self, df: pd.DataFrame, col: str, strategy: str) -> pd.DataFrame:
        """Imputes missing values using specified strategy"""
        df_copy = df.copy()

        if strategy == "mean":
            df_copy[col].fillna(df_copy[col].mean(), inplace=True)
        elif strategy == "median":
            df_copy[col].fillna(df_copy[col].median(), inplace=True)
        elif strategy == "mode":
            df_copy[col].fillna(df_copy[col].mode()[0], inplace=True)
        elif strategy == "drop":
            df_copy.dropna(subset=[col], inplace=True)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        self.logger.log_tool_call("Data Cleaner", "impute_missing",
                                  {"col": col, "strategy": strategy},
                                  f"Imputed {df[col].isnull().sum()} values")

        return df_copy

    def drop_column(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        """Drops a column from the dataset"""
        df_copy = df.copy()
        df_copy.drop(columns=[col], inplace=True)

        self.logger.log_tool_call("Data Cleaner", "drop_column", {"col": col},
                                  f"Dropped column '{col}'")

        return df_copy

    def convert_dtype(self, df: pd.DataFrame, col: str, dtype: str) -> pd.DataFrame:
        """Converts column to specified data type"""
        df_copy = df.copy()

        try:
            if dtype == "numeric":
                df_copy[col] = pd.to_numeric(df_copy[col], errors='coerce')
            elif dtype == "category":
                df_copy[col] = df_copy[col].astype('category')
            elif dtype == "datetime":
                df_copy[col] = pd.to_datetime(df_copy[col], errors='coerce')
            else:
                df_copy[col] = df_copy[col].astype(dtype)

            self.logger.log_tool_call("Data Cleaner", "convert_dtype",
                                      {"col": col, "dtype": dtype},
                                      f"Converted '{col}' to {dtype}")
        except Exception as e:
            self.logger.logger.error(f"Failed to convert {col} to {dtype}: {str(e)}")

        return df_copy