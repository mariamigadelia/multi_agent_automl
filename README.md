# Multi-Agent AutoML Team

An autonomous AI Data Science Team that collaborates to process datasets, engineer features, and train models.

## System Architecture

The system consists of three specialized agents:

1. **Data Cleaner (The Auditor)**: Handles data quality, missing values, and type conversions
2. **Feature Engineer (The Architect)**: Creates new features and selects the most predictive ones
3. **Model Trainer (The Coder)**: Generates and executes Python code to train XGBoost models

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd multi_agent_automl

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt