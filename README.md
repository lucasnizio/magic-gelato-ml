# 🍦 Magic Gelato - Ice Cream Sales Prediction with Azure Machine Learning

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-orange.svg)
![Azure ML](https://img.shields.io/badge/Azure%20ML-Cloud-0078D4.svg)
![Status](https://img.shields.io/badge/Status-Completed-success.svg)

## 📌 Project Overview

This project implements a **Machine Learning** solution deployed on **Azure Machine Learning** to predict daily ice cream sales based on temperature. The model helps ice cream shop owners optimize production planning, reducing waste and maximizing profits.

### 🎯 Business Problem

Ice cream shops face a common challenge: predicting how much ice cream to produce each day. Producing too much leads to waste and financial losses, while producing too little means lost sales and unhappy customers. Temperature is a key factor that influences ice cream consumption.

### 💡 Solution

A **Linear Regression** model that takes temperature as input and predicts the expected number of ice cream units to be sold, enabling data-driven production decisions.

---

## 📊 Model Performance

| Metric | Value | Description |
|--------|-------|-------------|
| **R² Score** | 0.9214 | Model explains 92.14% of sales variance |
| **RMSE** | 21.04 | Average prediction error in units |
| **MAE** | 16.11 | Mean absolute error in units |
| **Algorithm** | Linear Regression | Simple yet effective |

### 🧮 Prediction Formula

```
Sales = 9.89 × Temperature + 53.03
```

**Interpretation**: For every 1°C increase in temperature, approximately **10 more ice creams** are sold.

---

## 📈 Model Results

### Linear Regression Model & Predictions

![Model Results](outputs/model_results.png)

The left chart shows the **Linear Regression model** with training data (blue), testing data (green), and the prediction line (red). The right chart shows **Actual vs Predicted** values, with points close to the diagonal line indicating accurate predictions.

### Complete Data Analysis

![Complete Analysis](outputs/complete_analysis.png)

- **Temperature vs Sales**: Strong positive correlation visible
- **Temperature Distribution**: Range from 15°C to 40°C, mean 27.3°C
- **Sales Distribution**: Range from ~150 to ~500 units, mean 323 units
- **Residual Analysis**: Residuals centered around zero, indicating good model fit

---

## ☁️ Azure Machine Learning Integration

### Data Asset

The training data was uploaded to Azure ML as a versioned data asset for reproducibility and governance.

![Azure ML Data Asset](screenshots/azure_ml_data.png)

**Data Asset Details:**
- **Name**: `ice-cream-sales-data`
- **Type**: URI File
- **Storage**: Azure Blob Storage
- **Description**: Ice cream sales data with temperature for ML training

### Registered Model

The trained model was registered in Azure ML Model Registry with full metadata and tags.

![Azure ML Model](screenshots/azure_ml_model.png)

**Model Details:**
- **Name**: `magic-gelato-ice-cream-predictor`
- **Framework**: scikit-learn
- **Algorithm**: LinearRegression
- **R² Score**: 0.9214
- **RMSE**: 21.0385
- **Coefficient**: 9.8924
- **Intercept**: 53.0285

---

## 🔮 Sample Predictions

| Temperature | Predicted Sales | Visualization |
|-------------|-----------------|---------------|
| 15°C | 201 units | ████████ |
| 20°C | 250 units | ██████████ |
| 25°C | 300 units | ████████████ |
| 30°C | 349 units | █████████████ |
| 35°C | 399 units | ███████████████ |
| 40°C | 448 units | █████████████████ |

### 📈 Business Insight

When temperature rises from **20°C to 35°C**, sales increase by approximately **59%**!

---

## 🚀 How to Run

### Prerequisites

- Python 3.9+
- Azure account with active subscription
- Azure ML Workspace configured

### Installation

```bash
# Clone repository
git clone https://github.com/lucasnizio/magic-gelato-ml.git
cd magic-gelato-ml

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Pipeline

```bash
python src/run_on_azure_cloud.py
```

The script will:
1. 🔐 Open browser for Azure authentication
2. 📊 Generate synthetic sales data
3. ☁️ Upload data to Azure ML
4. 🤖 Train the Linear Regression model
5. 📈 Create visualizations
6. 💾 Save model locally
7. ☁️ Register model in Azure ML

---

## 📁 Project Structure

```
magic-gelato-ml/
│
├── 📂 data/
│   └── ice_cream_sales.csv          # Training dataset
│
├── 📂 inputs/
│   └── project_description.txt       # Project documentation
│
├── 📂 models/
│   ├── ice_cream_model.pkl          # Trained model
│   └── model_info.json              # Model metadata
│
├── 📂 outputs/
│   ├── model_results.png            # Model visualization
│   └── complete_analysis.png        # Data analysis plots
│
├── 📂 screenshots/
│   ├── azure_ml_data.png            # Azure ML Data Asset
│   └── azure_ml_model.png           # Azure ML Model Registry
│
├── 📂 src/
│   └── run_on_azure_cloud.py        # Main pipeline script
│
├── .gitignore                        # Git ignore rules
├── config.json                       # Azure ML config (not in repo)
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|------------|---------|
| ![Python](https://img.shields.io/badge/Python-3.9-blue) | Programming Language |
| ![Azure ML](https://img.shields.io/badge/Azure%20ML-Cloud-0078D4) | Cloud ML Platform |
| ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) | Machine Learning |
