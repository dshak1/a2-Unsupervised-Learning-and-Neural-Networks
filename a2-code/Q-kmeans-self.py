NUM_CLUSTERS = 2       # Number of clusters for K-Means (Experiment with 2, 3, 4)
MAX_ITER = 5           # Maximum number of iterations for the algorithm (Experiment with 5, 10, 20)
FEATURE_X_INDEX = 2    # Index of the feature for the x-axis (0 to 3 for Iris)
FEATURE_Y_INDEX = 3    # Index of the feature for the y-axis (0 to 3 for Iris)

# 1. Import the REQUIRED libraries for K-Means clustering
# kmeans is from scikit-learn not tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris  # Iris dataset comes from sklearn
from sklearn.cluster import KMeans      # K-Means algorithm is here!


# 2. Load the Iris dataset using scikit-learn's load_iris() function
# CORRECTION: This is how you load Iris as it it's a tuple of (data, target)
iris_data = load_iris()
X = iris_data.data      
y = iris_data.target    # kmeans dont use dis

# iris data has 150 samples with 4 features each
print(f"Iris dataset shape: {X.shape}")
print(f"Feature names: {iris_data.feature_names}")
print(f"Target names: {iris_data.target_names}")


# 3. Implement K-Means Clustering

# 3.1. Import KMeans from scikit-learn (already done above)

# 3.2. Create an instance of KMeans with the specified number of clusters and max_iter
# CORRECTION: kmeans instantiation is simple all we gotta do is just pass n_clusters and max_iter
# no hidden layers, activations n no neural network components
kmeans = KMeans(n_clusters=NUM_CLUSTERS, max_iter=MAX_ITER, random_state=42)

# 3.3. Fit the KMeans model to the data X
#this assigns each data point to one of NUM_CLUSTERS clusters
kmeans.fit(X)

# 3.4. Obtain the cluster labels
# These are the predicted cluster assignments (0 to NUM_CLUSTERS-1)
labels = kmeans.labels_

print(f"\nK-Means clustering complete!")
print(f"Number of clusters: {NUM_CLUSTERS}")
print(f"Cluster assignments: {np.unique(labels, return_counts=True)}")


# 4. Visualize the Results

# 4.1. Extract the features for visualization
# Get the two features we want to plot (based on FEATURE_X_INDEX and FEATURE_Y_INDEX)
x_feature = X[:, FEATURE_X_INDEX]  # Feature for x-axis
y_feature = X[:, FEATURE_Y_INDEX]  # Feature for y-axis

# Create the visualization
plt.figure(figsize=(12, 5))

# 4.2. Create a scatter plot of x_feature vs y_feature, colored by the cluster labels
# CORRECTION: This is a scatter plot showing clusters, not training history!
plt.subplot(1, 2, 1)
# Plot each cluster with a different color
for cluster_id in range(NUM_CLUSTERS):
    # Find all points belonging to this cluster
    mask = labels == cluster_id
    plt.scatter(x_feature[mask], y_feature[mask], label=f'Cluster {cluster_id}', s=50, alpha=0.7)

# Also plot the actual species (ground truth) for comparison
plt.subplot(1, 2, 2)
for species_id in range(3):  # Iris has 3 actual species
    mask = y == species_id
    plt.scatter(x_feature[mask], y_feature[mask], label=f'{iris_data.target_names[species_id]}', s=50, alpha=0.7)

# 4.3. Add labels, title, and legend
for ax_id in [1, 2]:
    plt.subplot(1, 2, ax_id)
    plt.xlabel(iris_data.feature_names[FEATURE_X_INDEX])
    plt.ylabel(iris_data.feature_names[FEATURE_Y_INDEX])
    plt.legend(loc='upper right')



plt.subplot(1, 2, 1)
plt.title(f'K-Means Clustering (K={NUM_CLUSTERS})')

plt.subplot(1, 2, 2)
plt.title('Actual Species (Ground Truth)')




plt.tight_layout()
plt.show()



# cluster centres
print(f"\nCluster centers (4 features each):")
print(kmeans.cluster_centers_)

