import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os 
from data_preprocessing import load_data # ensure to import the load_data function

def basic_eda(df):
    """Compute basic statistics"""
    return df.describe()

def missing_values(df):
    """check for missing values in the dataframe"""
    return df.isnull().sum()

def plot_price_distribution(df, save_path):
    """Plot the distribution of the target variable 'price'"""
    plt.figure(figsize=(10, 6))
    sns.histplot(df['price'], bins=30, kde=True)
    plt.title('Price Distribution')
    plt.xlabel('Price')
    plt.ylabel('Frequency')
    plt.savefig(os.path.join(save_path, 'price_distribution.png'))
    plt.close()


def plot_log_price_distribution(df, save_path):
    """Plot the distribution of the log-transformed target variable 'price'"""
    plt.figure(figsize=(10, 6))
    sns.histplot(np.log1p(df['price']), bins=30, kde=True)
    plt.title('Log-Transformed Price Distribution')
    plt.xlabel('Log(Price + 1)')
    plt.ylabel('Frequency')
    plt.savefig(os.path.join(save_path, 'log_price_distribution.png'))
    plt.close()

def plot_correlation_matrix(df, save_path):
    """Plot the correlation matrix of numerical features"""
    plt.figure(figsize=(12, 10))
    corr = df.select_dtypes(include=np.number).corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', square=True)
    plt.title('Correlation Matrix')
    plt.savefig(os.path.join(save_path, 'correlation_matrix.png'))
    plt.close()

def plot_boxplot_by_state(df, save_path):
    """Plot boxplots of price by state"""
    plt.figure(figsize=(12, 8))
    sns.boxplot(x='state', y='price', data=df)
    plt.title('Boxplot of Price by State')
    plt.xlabel('State')
    plt.ylabel('Price')
    plt.savefig(os.path.join(save_path, 'boxplot_price_by_state.png'))
    plt.close()

if __name__ == "__main__":
    # Example usage
    data_path = 'C:\\Users\\MASTER\\Desktop\\Machine_learning\\data\\nigeria_houses_data.csv' # Update with your data path
    save_path = './artifacts/eda_results'  # Directory to save EDA plots
    os.makedirs(save_path, exist_ok=True)

    df = load_data(data_path)

    # Basic EDA
    stats = basic_eda(df)
    print("Basic Statistics:\n", stats)

    missing = missing_values(df)
    print("Missing Values:\n", missing)

    # Plots
    plot_price_distribution(df, save_path)
    plot_log_price_distribution(df, save_path)
    plot_correlation_matrix(df, save_path)
    plot_boxplot_by_state(df, save_path)

    # print message indicating completion
    print(f"EDA plots saved in directory: {save_path}")