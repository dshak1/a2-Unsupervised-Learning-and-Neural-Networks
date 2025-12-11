
# 0. Adjust parameters
NUM_CLUSTERS = 2       # Number of clusters for K-Means (Experiment with 2, 3, 4)
MAX_ITER = 5           # Maximum number of iterations for the algorithm (Experiment with 5, 10, 20)
FEATURE_X_INDEX = 2    # Index of the feature for the x-axis (0 to 3 for Iris)
FEATURE_Y_INDEX = 3    # Index of the feature for the y-axis (0 to 3 for Iris)

# 1. Import any other required libraries (e.g., numpy, scikit-learn)
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
import pandas as pd



# 2. Load the Iris dataset using scikit-learn's load_iris() function
iris_data = load_iris()
X = iris_data.data
Y = iris_data.target

print("Feature names:", iris_data.feature_names)
print("Target names:", iris_data.target_names)
print("first 5 or so rows: ", Y[:5])

# If you want to see the data as a table (with columns), you can use pandas:
# try:
#     df = pd.DataFrame(iris_data.data, columns=iris_data.feature_names)
#     df['target'] = iris_data.target
#     print("\nFirst 10 rows as DataFrame:\n", df.head(10))

# except ImportError:
#     print("can't do it bro")
#     pass





# 3. Implement K-Means Clustering
    # 3.1. Import KMeans from scikit-learn
from sklearn.cluster import KMeans


    # 3.2. Create an instance of KMeans with the specified number of clusters and max_iter
    #NUM_CLUSTERS = 2       # Number of clusters for K-Means (Experiment with 2, 3, 4)
    # MAX_ITER = 5  
    # should we drop rows with NA values? or add this as a filter when getting more generalized realistic unsanitized data
    #i`nit controls the initialization technique, n_init is the # of initialization to perform the defailt is to runn the k means algorithm 10times
    # and` return the one with lowest SSE (Sum of Squared Errors).
km = KMeans(n_clusters = NUM_CLUSTERS, max_iter = MAX_ITER, random_state = 42)

# 3.3. Fit the KMeans model to the data X
km.fit(X)

# 3.4. Obtain the cluster labels
labels = km.labels_

#technically, the km clustering is done at this pont we can print n check
print("num clusters = ", NUM_CLUSTERS)
print("cluster assignments: ", np.unique(labels, return_counts=True))

# 4. Visualize the Results
# 4.1. Extract the features for visualization
x_feature = X[:, FEATURE_X_INDEX]  # Extract column for x-axis
y_feature = X[:, FEATURE_Y_INDEX]  # Extract column for y-axis 

# 4.2. Create a scatter plot of x_feature vs y_feature, colored by the cluster labels
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)

for cluster_id in range(NUM_CLUSTERS):
    mask = labels == cluster_id    
    plt.scatter(x_feature[mask], y_feature[mask], label=f"Cluster {cluster_id}", s=50, alpha=0.7)

# 4.3. Use different colors to represent different clusters (labels, title, legend)
plt.xlabel(iris_data.feature_names[FEATURE_X_INDEX])
plt.ylabel(iris_data.feature_names[FEATURE_Y_INDEX])
plt.title(f'K-Means Clustering (K={NUM_CLUSTERS})')
plt.legend()
plt.show()
