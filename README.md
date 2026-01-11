# Housing Price Predictor

A machine learning project that predicts median house values using the California housing dataset. The model uses polynomial feature engineering and gradient boosting to achieve high prediction accuracy.

## Features

- **Data Cleaning**: Removes null values and irrelevant features
- **Feature Engineering**: Uses polynomial features to capture non-linear relationships
- **Advanced Model**: Implements HistGradientBoostingRegressor for robust predictions
- **Performance Tracking**: Monitors R² score improvements across different model iterations

## Model Performance

| Model | R² Score |
|-------|----------|
| Baseline Linear Regression | 0.645 |
| With Polynomial Features | 0.704 |
| HistGradientBoosting | 0.837 |
| After Hyperparameter Tuning | 0.843 |

## Requirements

```bash
pip install pandas scikit-learn
```

## Usage

```bash
python main.py
```

## Dataset

The project uses `housing.csv` containing California housing data with features including:
- Longitude and Latitude
- Housing median age
- Total rooms and bedrooms
- Population
- Households
- Median income
- Median house value (target variable)

## Model Details

- **Algorithm**: HistGradientBoostingRegressor
- **Hyperparameters**: 
  - max_iter: 300
  - learning_rate: 0.1
- **Train/Test Split**: 80/20
- **Random State**: 400
