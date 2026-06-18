import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set visualization style
sns.set(style="whitegrid")

# ==========================================
# STEP 1: Data Loading & Inspection
# ==========================================
print("--- Step 1: Loading Data ---")
# Loading dataset directly from GitHub
url = "https://raw.githubusercontent.com/devHarsha-123/Exploratory-Data-Analysis-Supermarket-Sales/main/supermarket_sales.csv"
df = pd.read_csv(url)

# Basic Inspection
print(f"Dataset Shape: {df.shape}")
print(df.head())
print(df.info())

# ==========================================
# STEP 2: Data Cleaning & Feature Engineering
# ==========================================
print("\n--- Step 2: Cleaning & Engineering ---")

# Check for missing values
print("Missing values:\n", df.isnull().sum())

# Convert Date and Time columns to datetime objects
df['Date'] = pd.to_datetime(df['Date'])
df['Time'] = pd.to_datetime(df['Time'])

# Extract specific features for analysis
df['Day'] = df['Date'].dt.day_name()
df['Month'] = df['Date'].dt.month_name()
df['Hour'] = df['Time'].dt.hour

# Create a Time of Day feature (Morning, Afternoon, Evening)
def get_time_of_day(hour):
    if hour < 12:
        return 'Morning'
    elif 12 <= hour < 17:
        return 'Afternoon'
    else:
        return 'Evening'

df['TimeOfDay'] = df['Hour'].apply(get_time_of_day)

# ==========================================
# STEP 3: Exploratory Data Analysis (EDA)
# ==========================================
print("\n--- Step 3: Exploratory Data Analysis ---")

# Visualization 1: Sales by Product Line
plt.figure(figsize=(10, 6))
sns.barplot(x='Product line', y='Total', data=df, estimator=sum, ci=None, palette="viridis")
plt.title('Total Sales by Product Line')
plt.xticks(rotation=45)
plt.ylabel('Total Sales')
plt.show()

# Visualization 2: Payment Method Distribution
plt.figure(figsize=(6, 6))
df['Payment'].value_counts().plot.pie(autopct='%1.1f%%', colors=['skyblue', 'orange', 'lightgreen'])
plt.title('Payment Method Distribution')
plt.ylabel('')
plt.show()

# Visualization 3: Rating Distribution by Customer Type
plt.figure(figsize=(8, 6))
sns.boxplot(x='Customer type', y='Rating', data=df, palette="pastel")
plt.title('Customer Ratings by Member Type')
plt.show()

# ==========================================
# STEP 4: Customer Segmentation (K-Means)
# ==========================================
print("\n--- Step 4: Customer Segmentation ---")

# We will cluster based on purchasing power: Unit Price, Quantity, and Total Spend
# Selecting features for clustering
features = df[['Unit price', 'Quantity', 'Total', 'gross income']]

# Standardizing the data (Important for K-Means)
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# Finding the optimal number of clusters using the Elbow Method
inertia = []
range_val = range(1, 11)
for i in range_val:
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(scaled_features)
    inertia.append(kmeans.inertia_)

# Plotting the Elbow Graph
plt.figure(figsize=(8, 5))
plt.plot(range_val, inertia, marker='o')
plt.title('The Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('Inertia')
plt.show()

# Based on the elbow, let's choose 3 clusters
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(scaled_features)

# Add cluster labels to original dataframe
df['Cluster'] = clusters

# Visualization 5: Visualizing Clusters (Total vs Quantity)
plt.figure(figsize=(10, 6))
sns.scatterplot(x='Quantity', y='Total', hue='Cluster', data=df, palette='deep', s=100)
plt.title('Customer Segments based on Quantity and Total Spend')
plt.show()

# ==========================================
# STEP 5: Interpretation & Conclusions
# ==========================================
print("\n--- Step 5: Cluster Analysis ---")

# Analyze the mean values of each cluster
cluster_analysis = df.groupby('Cluster')[['Unit price', 'Quantity', 'Total', 'Rating']].mean()
print(cluster_analysis)

# Assign labels based on analysis
cluster_labels = {
    0: 'Standard Shoppers',
    1: 'High Value Shoppers',
    2: 'Bulk Buyers'
}
df['Segment Label'] = df['Cluster'].map(cluster_labels)

print("\nSegment Counts:")
print(df['Segment Label'].value_counts())