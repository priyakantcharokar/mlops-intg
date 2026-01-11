# Wine Quality Prediction using ElasticNet Regression

A machine learning project that predicts red wine quality using ElasticNet regression. This project demonstrates MLOps practices with a complete workflow from data loading to model evaluation.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Command-Line Arguments](#command-line-arguments)
- [Output Metrics](#output-metrics)
- [Dataset](#dataset)
- [Dependencies](#dependencies)

## 🎯 Overview

This project uses ElasticNet regression to predict wine quality scores (ranging from 3 to 9) based on various physicochemical properties of red wine. The model is trained on a dataset of red wine samples and evaluated using standard regression metrics.

## ✨ Features

- **ElasticNet Regression**: Combines L1 (Lasso) and L2 (Ridge) regularization for robust predictions
- **Configurable Hyperparameters**: Adjustable alpha and l1_ratio parameters via command-line
- **Comprehensive Evaluation**: Calculates RMSE, MAE, and R² score
- **Reproducible Results**: Fixed random seeds for consistent outputs
- **Clean Code Structure**: Well-documented codebase suitable for beginners

## 📦 Prerequisites

- Python 3.13 or higher
- pip or uv package manager

## 🚀 Installation

### Option 1: Using pip

1. Clone the repository:
```bash
git clone https://github.com/priyakantcharokar/mlops-intg.git
cd mlops-intg
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Option 2: Using uv (Recommended)

1. Clone the repository:
```bash
git clone https://github.com/priyakantcharokar/mlops-intg.git
cd mlops-intg
```

2. Install dependencies using uv:
```bash
uv pip install -r requirements.txt
```

## 📁 Project Structure

```
mlops-intg/
├── data/
│   └── red-wine-quality.csv    # Wine quality dataset
├── main.py                      # Main training script
├── requirements.txt             # Python dependencies
├── pyproject.toml               # Project configuration
├── uv.lock                      # Dependency lock file
└── README.md                    # Project documentation
```

## 💻 Usage

### Basic Usage

Run the script with default parameters:
```bash
python main.py
```

### Custom Parameters

Specify custom hyperparameters:
```bash
python main.py --alpha 0.1 --l1_ratio 0.7
```

### Examples

**Example 1: Default parameters**
```bash
python main.py
```
This will use alpha=0.5 and l1_ratio=0.5

**Example 2: High regularization**
```bash
python main.py --alpha 1.0 --l1_ratio 0.8
```
This increases regularization strength

**Example 3: Low regularization**
```bash
python main.py --alpha 0.1 --l1_ratio 0.3
```
This decreases regularization strength

## ⚙️ Command-Line Arguments

| Argument | Type | Required | Default | Description |
|----------|------|----------|---------|-------------|
| `--alpha` | float | No | 0.5 | Regularization strength. Higher values increase regularization |
| `--l1_ratio` | float | No | 0.5 | Mixing parameter between L1 and L2 regularization (0-1). 1.0 = pure Lasso, 0.0 = pure Ridge |

## 📊 Output Metrics

The script outputs three evaluation metrics:

- **RMSE (Root Mean Squared Error)**: Measures the average magnitude of errors. Lower is better.
- **MAE (Mean Absolute Error)**: Measures the average absolute difference between predicted and actual values. Lower is better.
- **R² (R-squared Score)**: Measures how well the model explains the variance in the data. Closer to 1.0 is better (range: -∞ to 1.0).

### Example Output

```
Elasticnet model (alpha=0.500000, l1_ratio=0.500000):
  RMSE: 0.623456
  MAE: 0.512345
  R2: 0.345678
```

## 📈 Dataset

The project uses the **Red Wine Quality** dataset, which contains:
- **Target Variable**: `quality` (score from 3 to 9)
- **Features**: Various physicochemical properties including:
  - Fixed acidity
  - Volatile acidity
  - Citric acid
  - Residual sugar
  - Chlorides
  - Free sulfur dioxide
  - Total sulfur dioxide
  - Density
  - pH
  - Sulphates
  - Alcohol

The dataset is automatically split into:
- **Training set**: 75% of the data
- **Test set**: 25% of the data

## 📚 Dependencies

- **pandas** (~=2.3.3): Data manipulation and analysis
- **numpy** (~=2.3.5): Numerical computing
- **scikit-learn** (~=1.7.2): Machine learning library

## 🔧 Model Details

### ElasticNet Regression

ElasticNet is a linear regression model that combines:
- **L1 Regularization (Lasso)**: Encourages sparsity (feature selection)
- **L2 Regularization (Ridge)**: Prevents overfitting by penalizing large coefficients

The combination is controlled by:
- **alpha**: Overall regularization strength
- **l1_ratio**: Balance between L1 and L2 (0 = pure Ridge, 1 = pure Lasso)

## 🎓 Learning Resources

This project is designed for beginners to understand:
- Machine learning regression
- Model evaluation metrics
- Hyperparameter tuning
- Data preprocessing
- Train-test splitting

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is open source and available for educational purposes.

## 👤 Author

**Priyakant Charokar**

- GitHub: [@priyakantcharokar](https://github.com/priyakantcharokar)

## 🙏 Acknowledgments

- Dataset: Red Wine Quality dataset
- Libraries: pandas, numpy, scikit-learn

---

**Note**: This project is part of an MLOps learning journey. For questions or issues, please open an issue on GitHub.

