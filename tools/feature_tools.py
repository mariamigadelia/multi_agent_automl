import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from typing import Dict, Any


class FeatureTools:
    """Tools for the Feature Engineer Agent"""

    def __init__(self, logger):
        self.logger = logger
        self.encoders = {}

    def create_interaction(self, df: pd.DataFrame, col1: str, col2: str,
                           operation: str, new_col_name: str = None) -> pd.DataFrame:
        """Creates interaction features between two columns"""
        df_copy = df.copy()

        if new_col_name is None:
            new_col_name = f"{col1}_{operation}_{col2}"

        try:
            if operation == "multiply":
                df_copy[new_col_name] = df_copy[col1] * df_copy[col2]
            elif operation == "divide":
                df_copy[new_col_name] = df_copy[col1] / (df_copy[col2] + 1e-10)  # Avoid division by zero
            elif operation == "add":
                df_copy[new_col_name] = df_copy[col1] + df_copy[col2]
            elif operation == "subtract":
                df_copy[new_col_name] = df_copy[col1] - df_copy[col2]
            else:
                raise ValueError(f"Unknown operation: {operation}")

            self.logger.log_tool_call("Feature Engineer", "create_interaction",
                                      {"col1": col1, "col2": col2, "operation": operation},
                                      f"Created feature '{new_col_name}'")
        except Exception as e:
            self.logger.logger.error(f"Failed to create interaction: {str(e)}")

        return df_copy

    def encode_categorical(self, df: pd.DataFrame, col: str, method: str) -> pd.DataFrame:
        """Encodes categorical variables"""
        df_copy = df.copy()

        try:
            if method == "label":
                le = LabelEncoder()
                df_copy[f"{col}_encoded"] = le.fit_transform(df_copy[col].astype(str))
                self.encoders[col] = le

            elif method == "onehot":
                dummies = pd.get_dummies(df_copy[col], prefix=col)
                df_copy = pd.concat([df_copy, dummies], axis=1)
                df_copy.drop(columns=[col], inplace=True)

            self.logger.log_tool_call("Feature Engineer", "encode_categorical",
                                      {"col": col, "method": method},
                                      f"Encoded '{col}' using {method}")
        except Exception as e:
            self.logger.logger.error(f"Failed to encode {col}: {str(e)}")

        return df_copy

    def create_polynomial(self, df: pd.DataFrame, col: str, degree: int) -> pd.DataFrame:
        """Creates polynomial features"""
        df_copy = df.copy()

        try:
            for d in range(2, degree + 1):
                df_copy[f"{col}_pow{d}"] = df_copy[col] ** d

            self.logger.log_tool_call("Feature Engineer", "create_polynomial",
                                      {"col": col, "degree": degree},
                                      f"Created polynomial features for '{col}'")
        except Exception as e:
            self.logger.logger.error(f"Failed to create polynomial features: {str(e)}")

        return df_copy

    def create_binning(self, df: pd.DataFrame, col: str, n_bins: int) -> pd.DataFrame:
        """Creates binned features"""
        df_copy = df.copy()

        try:
            df_copy[f"{col}_binned"] = pd.cut(df_copy[col], bins=n_bins, labels=False)

            self.logger.log_tool_call("Feature Engineer", "create_binning",
                                      {"col": col, "n_bins": n_bins},
                                      f"Created binned feature for '{col}'")
        except Exception as e:
            self.logger.logger.error(f"Failed to create binning: {str(e)}")

        return df_copy

    def correlation_analysis(self, df: pd.DataFrame, target: str) -> Dict[str, float]:
        """Analyzes correlation of features with target"""
        try:
            # Select only numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

            if target not in numeric_cols:
                return {"error": "Target must be numeric for correlation analysis"}

            correlations = df[numeric_cols].corrwith(df[target]).abs().sort_values(ascending=False)
            correlations = correlations.drop(target)  # Remove target's self-correlation

            result = correlations.to_dict()

            self.logger.log_tool_call("Feature Engineer", "correlation_analysis",
                                      {"target": target},
                                      f"Analyzed {len(result)} features")

            return result
        except Exception as e:
            self.logger.logger.error(f"Failed correlation analysis: {str(e)}")
            return {"error": str(e)}

    def select_top_features(self, df: pd.DataFrame, target: str, k: int) -> pd.DataFrame:
        """Selects top k most predictive features"""
        df_copy = df.copy()

        try:
            # Separate features and target
            X = df_copy.drop(columns=[target])
            y = df_copy[target]

            # Select only numeric features
            numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
            X_numeric = X[numeric_features]

            # Determine if classification or regression
            if y.dtype == 'object' or y.nunique() < 20:
                selector = SelectKBest(f_classif, k=min(k, len(numeric_features)))
            else:
                selector = SelectKBest(f_regression, k=min(k, len(numeric_features)))

            selector.fit(X_numeric, y)

            # Get selected feature names
            selected_features = X_numeric.columns[selector.get_support()].tolist()

            # Keep selected features plus target
            df_copy = df_copy[selected_features + [target]]

            self.logger.log_tool_call("Feature Engineer", "select_top_features",
                                      {"k": k},
                                      f"Selected {len(selected_features)} features")

        except Exception as e:
            self.logger.logger.error(f"Failed feature selection: {str(e)}")

        return df_copy