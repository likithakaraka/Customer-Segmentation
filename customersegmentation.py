import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
#load dataset
data = pd.read_csv('customer_segmentation.csv')
#select relevant features
features = ['Income', 'MntWines', 'MntFruits', 'MntMeatProducts', 
            'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']
X = data[features]
#handle missing values
imputer = SimpleImputer(strategy='mean')
X_imputed = imputer.fit_transform(X)
#normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)
#apply KMeans clustering
kmeans = KMeans(n_clusters=5, random_state=42)
data['Cluster'] = kmeans.fit_predict(X_scaled)
#visualize
plt.scatter(data['Income'], data['MntWines'], c=data['Cluster'], cmap='viridis')
plt.xlabel('Income')
plt.ylabel('Spending on Wine')
plt.title('Customer Segmentation')
plt.show()
