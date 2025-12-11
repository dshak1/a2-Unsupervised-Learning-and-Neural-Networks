"""
K-Means Clustering Experiments on Iris Dataset

This script helps you run multiple experiments to understand how K-Means clustering
is affected by different hyperparameters.

LEARNING OBJECTIVE:
===================
By running this script, you'll learn:
1. How the number of clusters (K) affects clustering results
2. How iteration count affects convergence
3. Which feature combinations show best clustering
4. How unsupervised clustering compares to ground truth labels

USAGE:
======
Simply change the NUM_CLUSTERS, MAX_ITER, and FEATURE indices below and run the script.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans

# Load the Iris dataset
iris_data = load_iris()
X = iris_data.data      # 4 features (sepal length, width, petal length, width)
y = iris_data.target    # 3 species (setosa, versicolor, virginica)

print("="*70)
print("IRIS DATASET INFORMATION")
print("="*70)
print(f"Dataset shape: {X.shape}")
print(f"Features: {iris_data.feature_names}")
print(f"Species: {iris_data.target_names}")
print(f"Classes: {np.unique(y, return_counts=True)}")
print("="*70)
print("\n")


def run_kmeans_experiment(num_clusters, max_iter, feature_x_idx, feature_y_idx):
    """
    Run a single K-Means clustering experiment and visualize results.
    
    Args:
        num_clusters: Number of clusters to create
        max_iter: Maximum iterations for K-Means algorithm
        feature_x_idx: Index of feature for x-axis (0-3)
        feature_y_idx: Index of feature for y-axis (0-3)
    """
    print(f"\n{'='*70}")
    print(f"EXPERIMENT: K={num_clusters}, MAX_ITER={max_iter}")
    print(f"Features: {iris_data.feature_names[feature_x_idx]} vs {iris_data.feature_names[feature_y_idx]}")
    print('='*70)
    
    # Create and fit K-Means model
    kmeans = KMeans(n_clusters=num_clusters, max_iter=max_iter, random_state=42)
    kmeans.fit(X)
    labels = kmeans.labels_
    
    # Get cluster assignments
    unique_labels, counts = np.unique(labels, return_counts=True)
    print(f"Cluster assignments:")
    for label, count in zip(unique_labels, counts):
        print(f"  Cluster {label}: {count} points")
    
    # Extract features for visualization
    x_feature = X[:, feature_x_idx]
    y_feature = X[:, feature_y_idx]
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: K-Means Clustering Results
    ax1 = axes[0]
    colors = plt.cm.get_cmap('viridis', num_clusters)
    for cluster_id in range(num_clusters):
        mask = labels == cluster_id
        ax1.scatter(x_feature[mask], y_feature[mask], 
                   label=f'Cluster {cluster_id}', s=60, alpha=0.7,
                   color=colors(cluster_id))
    
    # Plot cluster centers
    ax1.scatter(kmeans.cluster_centers_[:, feature_x_idx], 
               kmeans.cluster_centers_[:, feature_y_idx],
               marker='x', s=200, c='red', linewidths=3, label='Centroids')
    
    ax1.set_xlabel(iris_data.feature_names[feature_x_idx], fontsize=11)
    ax1.set_ylabel(iris_data.feature_names[feature_y_idx], fontsize=11)
    ax1.set_title(f'K-Means Clustering (K={num_clusters})', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Actual Species (Ground Truth)
    ax2 = axes[1]
    species_colors = ['red', 'green', 'blue']
    for species_id in range(3):
        mask = y == species_id
        ax2.scatter(x_feature[mask], y_feature[mask], 
                   label=f'{iris_data.target_names[species_id]}', 
                   s=60, alpha=0.7, color=species_colors[species_id])
    
    ax2.set_xlabel(iris_data.feature_names[feature_x_idx], fontsize=11)
    ax2.set_ylabel(iris_data.feature_names[feature_y_idx], fontsize=11)
    ax2.set_title('Actual Species (Ground Truth)', fontsize=12, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'kmeans_k{num_clusters}_iter{max_iter}_f{feature_x_idx}{feature_y_idx}.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Calculate inertia (within-cluster sum of squares) - lower is better
    inertia = kmeans.inertia_
    print(f"Inertia (within-cluster sum of squares): {inertia:.2f}")
    print(f"(Lower inertia = better clustering)")
    
    return kmeans, labels, inertia


# =============================================================================
# RUN EXPERIMENTS
# =============================================================================

# EXPERIMENT 1: Vary number of clusters (K=2, 3, 4)
print("\n" + "="*70)
print("EXPERIMENT SERIES 1: Varying Number of Clusters (K)")
print("="*70)
print("Feature: Petal Length (2) vs Petal Width (3)")
print("\nWhy these features? Petal dimensions show the clearest separation between species!")

for k in [2, 3, 4]:
    _ = run_kmeans_experiment(num_clusters=k, max_iter=10, feature_x_idx=2, feature_y_idx=3)
    print("\n")

# EXPERIMENT 2: Vary iterations
print("\n" + "="*70)
print("EXPERIMENT SERIES 2: Varying Maximum Iterations")
print("="*70)
print("K=3, Features: Petal Length vs Petal Width")
print("\nMore iterations = more precise cluster centers, but diminishing returns...")

for max_iter in [5, 10, 20]:
    _ = run_kmeans_experiment(num_clusters=3, max_iter=max_iter, feature_x_idx=2, feature_y_idx=3)
    print("\n")

# EXPERIMENT 3: Different feature combinations
print("\n" + "="*70)
print("EXPERIMENT SERIES 3: Different Feature Combinations")
print("="*70)
print("K=3, MAX_ITER=10")

feature_pairs = [
    (0, 1, "Sepal Length", "Sepal Width"),
    (0, 2, "Sepal Length", "Petal Length"),
    (0, 3, "Sepal Length", "Petal Width"),
    (1, 2, "Sepal Width", "Petal Length"),
    (1, 3, "Sepal Width", "Petal Width"),
    (2, 3, "Petal Length", "Petal Width"),
]

for fx, fy, fx_name, fy_name in feature_pairs:
    print(f"\nFeatures: {fx_name} vs {fy_name}")
    _ = run_kmeans_experiment(num_clusters=3, max_iter=10, feature_x_idx=fx, feature_y_idx=fy)

print("\n" + "="*70)
print("ALL EXPERIMENTS COMPLETE!")
print("="*70)
print("\nKEY TAKEAWAYS:")
print("1. K=3 matches the actual number of species in Iris dataset")
print("2. Petal dimensions (features 2 & 3) show best clustering")
print("3. More iterations improve precision but have diminishing returns")
print("4. Different K values create different groupings - choose based on domain knowledge!")
print("5. Compare clustering results to ground truth to evaluate quality")
print("\nGenerated plots saved with filenames: kmeans_k*_iter*_f*.png")
print("="*70)


