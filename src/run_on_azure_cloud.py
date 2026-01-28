"""
Azure ML Cloud Training Script for Magic Gelato Project
Uses Azure ML native logging (no MLflow dependency issues)
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import joblib
from datetime import datetime

from azure.ai.ml import MLClient
from azure.ai.ml.entities import Data, Model
from azure.ai.ml.constants import AssetTypes
from azure.identity import InteractiveBrowserCredential


# ============================================================
# YOUR TENANT ID (from Azure)
# ============================================================
TENANT_ID = "8be8f9d5-0f3d-491e-b680-48e8662e2493"


def print_header(title: str):
    """Print a formatted header."""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def connect_to_azure_ml():
    """
    Connect to Azure ML Workspace.
    """
    print_header("🔗 CONNECTING TO AZURE ML")
    
    print(f"🔑 Opening browser for Azure login...")
    print(f"   Tenant ID: {TENANT_ID}")
    print(f"   (Sign in with the account that has access to your Azure ML workspace)\n")
    
    credential = InteractiveBrowserCredential(tenant_id=TENANT_ID)
    ml_client = MLClient.from_config(credential=credential)
    
    print("✅ Connected to Azure ML!")
    
    ws = ml_client.workspaces.get(ml_client.workspace_name)
    
    print(f"\n📋 Workspace Details:")
    print(f"   Name: {ws.name}")
    print(f"   Location: {ws.location}")
    print(f"   Resource Group: {ml_client.resource_group_name}")
    
    return ml_client, credential


def generate_data():
    """
    Generate synthetic ice cream sales data.
    """
    print_header("📊 GENERATING DATA")
    
    print("🔄 Generating synthetic ice cream sales data...")
    
    np.random.seed(42)
    n_samples = 365
    
    temperatures = np.random.uniform(15, 40, n_samples)
    noise = np.random.normal(0, 20, n_samples)
    sales = 10 * temperatures + 50 + noise
    sales = np.maximum(sales, 0).astype(int)
    
    df = pd.DataFrame({
        'temperature': np.round(temperatures, 1),
        'sales': sales
    })
    
    # Save locally
    os.makedirs('data', exist_ok=True)
    local_path = 'data/ice_cream_sales.csv'
    df.to_csv(local_path, index=False)
    
    print(f"✅ Data generated and saved!")
    print(f"   Path: {local_path}")
    print(f"   Samples: {len(df)}")
    print(f"   Temperature range: {df['temperature'].min():.1f}°C - {df['temperature'].max():.1f}°C")
    print(f"   Sales range: {df['sales'].min()} - {df['sales'].max()} units")
    
    return df, local_path


def upload_data_to_azure(ml_client, local_path):
    """
    Upload data to Azure ML as a Data Asset.
    """
    print_header("☁️ UPLOADING DATA TO AZURE ML")
    
    print("🔄 Uploading data to Azure ML...")
    
    # Try to get existing data asset or create new one
    version = datetime.now().strftime("%Y%m%d%H%M%S")
    
    try:
        data_asset = Data(
            name="ice-cream-sales-data",
            version=version,
            description="Ice cream sales data with temperature for ML training",
            path=local_path,
            type=AssetTypes.URI_FILE
        )
        data_asset = ml_client.data.create_or_update(data_asset)
        print(f"✅ Data uploaded to Azure ML!")
        print(f"   Name: {data_asset.name}")
        print(f"   Version: {data_asset.version}")
    except Exception as e:
        print(f"⚠️ Data upload note: {e}")
        print("   Continuing with local data...")
    
    return data_asset


def check_compute(ml_client):
    """
    Check available compute resources.
    """
    print_header("💻 CHECKING COMPUTE RESOURCES")
    
    computes = list(ml_client.compute.list())
    
    if computes:
        print("📋 Available compute resources:")
        for compute in computes:
            status = getattr(compute, 'state', 'Unknown')
            ctype = getattr(compute, 'type', 'Unknown')
            print(f"   • {compute.name} ({ctype}) - Status: {status}")
    else:
        print("ℹ️ No compute resources found")
    
    return computes


def train_model(df):
    """
    Train the Linear Regression model locally.
    """
    print_header("🚀 TRAINING MODEL")
    
    # DATA PREPARATION
    print("\n📊 Preparing data...")
    
    X = df[['temperature']]
    y = df['sales']
    
    test_size = 0.2
    random_state = 42
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"   Training samples: {len(X_train)}")
    print(f"   Testing samples: {len(X_test)}")
    
    # MODEL TRAINING
    print("\n🔧 Training Linear Regression model...")
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    coefficient = model.coef_[0]
    intercept = model.intercept_
    
    print(f"   ✅ Model trained!")
    print(f"   Coefficient: {coefficient:.4f}")
    print(f"   Intercept: {intercept:.4f}")
    print(f"   Formula: Sales = {coefficient:.2f} × Temperature + {intercept:.2f}")
    
    # MODEL EVALUATION
    print("\n📈 Evaluating model...")
    
    y_pred = model.predict(X_test)
    
    metrics = {
        'mse': mean_squared_error(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'mae': mean_absolute_error(y_test, y_pred),
        'r2_score': r2_score(y_test, y_pred)
    }
    
    print(f"\n   📊 Metrics:")
    print(f"   ├── MSE:  {metrics['mse']:.4f}")
    print(f"   ├── RMSE: {metrics['rmse']:.4f}")
    print(f"   ├── MAE:  {metrics['mae']:.4f}")
    print(f"   └── R²:   {metrics['r2_score']:.4f}")
    
    if metrics['r2_score'] >= 0.9:
        print(f"\n   💡 Excellent model! (R² = {metrics['r2_score']:.4f} ≥ 0.9)")
    elif metrics['r2_score'] >= 0.7:
        print(f"\n   💡 Good model! (R² = {metrics['r2_score']:.4f} ≥ 0.7)")
    
    # Store additional info
    model_info = {
        'algorithm': 'LinearRegression',
        'coefficient': float(coefficient),
        'intercept': float(intercept),
        'test_size': test_size,
        'random_state': random_state,
        'n_samples': len(df),
        'n_train': len(X_train),
        'n_test': len(X_test),
        'metrics': metrics,
        'training_date': datetime.now().isoformat()
    }
    
    return model, metrics, model_info, (X_train, X_test, y_train, y_test, y_pred)


def create_visualizations(df, model, data_splits):
    """
    Create and save visualizations.
    """
    print_header("📊 CREATING VISUALIZATIONS")
    
    X_train, X_test, y_train, y_test, y_pred = data_splits
    
    os.makedirs('outputs', exist_ok=True)
    
    # Figure 1: Model Results
    print("\n🎨 Creating model results plot...")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('🍦 Magic Gelato - Ice Cream Sales Prediction Model', fontsize=14, fontweight='bold')
    
    # Plot 1: Regression Line
    axes[0].scatter(X_train, y_train, alpha=0.4, label='Training Data', color='blue', s=30)
    axes[0].scatter(X_test, y_test, alpha=0.6, label='Testing Data', color='green', s=40)
    
    X_line = np.linspace(df['temperature'].min(), df['temperature'].max(), 100)
    y_line = model.predict(X_line.reshape(-1, 1))
    axes[0].plot(X_line, y_line, color='red', linewidth=2, label='Prediction Line')
    
    axes[0].set_xlabel('Temperature (°C)', fontsize=11)
    axes[0].set_ylabel('Sales (units)', fontsize=11)
    axes[0].set_title('Linear Regression Model', fontsize=12)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Actual vs Predicted
    r2 = r2_score(y_test, y_pred)
    axes[1].scatter(y_test, y_pred, alpha=0.6, color='purple', s=50, edgecolor='white')
    min_val, max_val = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    axes[1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    axes[1].set_xlabel('Actual Sales', fontsize=11)
    axes[1].set_ylabel('Predicted Sales', fontsize=11)
    axes[1].set_title(f'Actual vs Predicted (R² = {r2:.4f})', fontsize=12)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig1_path = 'outputs/model_results.png'
    plt.savefig(fig1_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Saved: {fig1_path}")
    
    # Figure 2: Complete Analysis
    print("🎨 Creating complete analysis plot...")
    
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
    fig2.suptitle('🍦 Magic Gelato - Complete Data Analysis', fontsize=14, fontweight='bold')
    
    # Scatter with regression
    axes2[0, 0].scatter(df['temperature'], df['sales'], alpha=0.5, color='coral', s=30)
    axes2[0, 0].plot(X_line, y_line, color='red', linewidth=2)
    axes2[0, 0].set_xlabel('Temperature (°C)')
    axes2[0, 0].set_ylabel('Sales (units)')
    axes2[0, 0].set_title('Temperature vs Sales with Regression Line')
    axes2[0, 0].grid(True, alpha=0.3)
    
    # Temperature histogram
    axes2[0, 1].hist(df['temperature'], bins=20, color='skyblue', edgecolor='navy', alpha=0.7)
    axes2[0, 1].axvline(df['temperature'].mean(), color='red', linestyle='--', linewidth=2, 
                        label=f'Mean: {df["temperature"].mean():.1f}°C')
    axes2[0, 1].set_xlabel('Temperature (°C)')
    axes2[0, 1].set_ylabel('Frequency')
    axes2[0, 1].set_title('Temperature Distribution')
    axes2[0, 1].legend()
    
    # Sales histogram
    axes2[1, 0].hist(df['sales'], bins=20, color='lightgreen', edgecolor='darkgreen', alpha=0.7)
    axes2[1, 0].axvline(df['sales'].mean(), color='red', linestyle='--', linewidth=2,
                        label=f'Mean: {df["sales"].mean():.0f} units')
    axes2[1, 0].set_xlabel('Sales (units)')
    axes2[1, 0].set_ylabel('Frequency')
    axes2[1, 0].set_title('Sales Distribution')
    axes2[1, 0].legend()
    
    # Residuals
    residuals = y_test - y_pred
    axes2[1, 1].scatter(y_pred, residuals, alpha=0.6, color='purple', s=40)
    axes2[1, 1].axhline(y=0, color='red', linestyle='--', linewidth=2)
    axes2[1, 1].set_xlabel('Predicted Sales')
    axes2[1, 1].set_ylabel('Residuals')
    axes2[1, 1].set_title('Residual Analysis')
    axes2[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig2_path = 'outputs/complete_analysis.png'
    plt.savefig(fig2_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Saved: {fig2_path}")
    
    return fig1_path, fig2_path


def save_model_locally(model, model_info):
    """
    Save the model and info locally.
    """
    print_header("💾 SAVING MODEL LOCALLY")
    
    os.makedirs('models', exist_ok=True)
    
    # Save model
    model_path = 'models/ice_cream_model.pkl'
    joblib.dump(model, model_path)
    print(f"   ✅ Model saved: {model_path}")
    
    # Save model info
    info_path = 'models/model_info.json'
    with open(info_path, 'w') as f:
        json.dump(model_info, f, indent=4)
    print(f"   ✅ Model info saved: {info_path}")
    
    return model_path, info_path


def register_model_in_azure(ml_client, model_path, model_info):
    """
    Register the model in Azure ML Model Registry.
    """
    print_header("☁️ REGISTERING MODEL IN AZURE ML")
    
    print("🔄 Registering model in Azure ML...")
    
    version = datetime.now().strftime("%Y%m%d%H%M%S")
    
    try:
        model = Model(
            path=model_path,
            name="magic-gelato-ice-cream-predictor",
            version=version,
            description=f"Linear Regression model for ice cream sales prediction. R² = {model_info['metrics']['r2_score']:.4f}",
            type=AssetTypes.CUSTOM_MODEL,
            tags={
                "project": "magic-gelato",
                "algorithm": "LinearRegression",
                "r2_score": str(round(model_info['metrics']['r2_score'], 4)),
                "rmse": str(round(model_info['metrics']['rmse'], 4)),
                "framework": "scikit-learn"
            },
            properties={
                "coefficient": str(model_info['coefficient']),
                "intercept": str(model_info['intercept'])
            }
        )
        
        registered_model = ml_client.models.create_or_update(model)
        
        print(f"   ✅ Model registered in Azure ML!")
        print(f"   Name: {registered_model.name}")
        print(f"   Version: {registered_model.version}")
        
        return registered_model
        
    except Exception as e:
        print(f"   ⚠️ Model registration note: {e}")
        print("   Model is still saved locally in models/ folder")
        return None


def test_predictions(model):
    """
    Test the model with sample predictions.
    """
    print_header("🔮 TESTING PREDICTIONS")
    
    test_temps = [15, 20, 25, 30, 35, 40]
    
    print("\n  🌡️ Temperature  →  🍦 Predicted Sales")
    print("  " + "-" * 45)
    
    for temp in test_temps:
        pred = model.predict([[temp]])[0]
        bars = "█" * int(pred / 25)
        print(f"      {temp:5.1f}°C      →      {int(pred):4d} units  {bars}")
    
    print("  " + "-" * 45)
    
    print("\n  💡 Business Insight:")
    pred_20 = model.predict([[20]])[0]
    pred_35 = model.predict([[35]])[0]
    increase = ((pred_35 - pred_20) / pred_20) * 100
    print(f"     When temperature rises from 20°C to 35°C,")
    print(f"     sales increase by approximately {increase:.1f}%")


def print_summary(df, model_info, registered_model):
    """
    Print final summary.
    """
    print_header("✅ PIPELINE COMPLETED SUCCESSFULLY!")
    
    r2 = model_info['metrics']['r2_score']
    
    print(f"""
   📋 Training Summary:
   ├── Dataset: {len(df)} samples
   ├── Algorithm: Linear Regression
   ├── R² Score: {r2:.4f} {'✨ Excellent!' if r2 >= 0.9 else '👍 Good!' if r2 >= 0.7 else ''}
   ├── RMSE: {model_info['metrics']['rmse']:.2f} units
   └── Formula: Sales = {model_info['coefficient']:.2f} × Temp + {model_info['intercept']:.2f}

   📁 Local Files Created:
   ├── data/ice_cream_sales.csv
   ├── models/ice_cream_model.pkl
   ├── models/model_info.json
   ├── outputs/model_results.png
   └── outputs/complete_analysis.png

   ☁️ Azure ML Resources:
   ├── Data Asset: ice-cream-sales-data
   └── Model: magic-gelato-ice-cream-predictor

   🌐 View in Azure ML Studio:
   └── https://ml.azure.com
    """)


def main():
    """
    Main function to run the complete Azure ML pipeline.
    """
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 68 + "║")
    print("║" + "  🍦 MAGIC GELATO - Azure ML Cloud Training Pipeline".center(68) + "║")
    print("║" + "      Training Ice Cream Sales Prediction Model".center(68) + "║")
    print("║" + " " * 68 + "║")
    print("╚" + "═" * 68 + "╝")
    
    try:
        # Step 1: Connect to Azure ML
        ml_client, credential = connect_to_azure_ml()
        
        # Step 2: Generate data locally
        df, local_data_path = generate_data()
        
        # Step 3: Upload data to Azure ML
        upload_data_to_azure(ml_client, local_data_path)
        
        # Step 4: Check compute resources
        check_compute(ml_client)
        
        # Step 5: Train model locally
        model, metrics, model_info, data_splits = train_model(df)
        
        # Step 6: Create visualizations
        fig1_path, fig2_path = create_visualizations(df, model, data_splits)
        
        # Step 7: Save model locally
        model_path, info_path = save_model_locally(model, model_info)
        
        # Step 8: Register model in Azure ML
        registered_model = register_model_in_azure(ml_client, model_path, model_info)
        
        # Step 9: Test predictions
        test_predictions(model)
        
        # Step 10: Print summary
        print_summary(df, model_info, registered_model)
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        
        print("\n💡 Troubleshooting tips:")
        print("   1. Make sure you're signed in with the correct Azure account")
        print("   2. Check your internet connection")
        print("   3. Verify your Azure subscription is active")


if __name__ == "__main__":
    main()