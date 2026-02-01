import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
import os
import plotly.graph_objects as go
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import seaborn as sns

# Load the iris dataset
iris = datasets.load_iris()
iris_df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Optionally limit number of threads for reproducibility
os.environ["OMP_NUM_THREADS"] = "1"

# Prepare the data (all features)
x = iris_df.values
y_true = iris.target

# ----------- Elbow Method Plot -----------
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', max_iter=300, n_init=10, random_state=0)
    kmeans.fit(x)
    wcss.append(kmeans.inertia_)

fig1 = go.Figure(data=go.Scatter(x=list(range(1, 11)), y=wcss, mode='lines+markers'))
fig1.update_layout(
    title="The Elbow Method",
    xaxis_title="Number of clusters",
    yaxis_title="WCSS (Within Cluster Sum of Squares)",
    hovermode="x unified"
)
fig1.show()

# ----------- KMeans Clustering -----------
kmeans = KMeans(n_clusters=3, init='k-means++', max_iter=300, n_init=10, random_state=0)
y_kmeans = kmeans.fit_predict(x)

# Prepare DataFrame for cluster visualization
df = pd.DataFrame(x, columns=iris.feature_names)
df['Cluster'] = y_kmeans
df['Species'] = pd.Categorical.from_codes(y_kmeans, ["Iris-setosa", "Iris-versicolour", "Iris-virginica"])

fig2 = px.scatter(df, x=iris.feature_names[0], y=iris.feature_names[1], color='Species',
                  symbol='Cluster', title="KMeans Clustering of Iris Dataset")
fig2.add_trace(go.Scatter(x=kmeans.cluster_centers_[:, 0], y=kmeans.cluster_centers_[:, 1],
                          mode='markers', marker=dict(color='yellow', size=12, symbol='x'),
                          name='Centroids'))
fig2.update_layout(
    xaxis_title=iris.feature_names[0],
    yaxis_title=iris.feature_names[1],
    legend_title="Clusters"
)
fig2.show()

# ----------- Confusion Matrix as Heatmap Figure -----------
def get_cluster_labels(y_pred, y_true):
    result = np.zeros_like(y_pred)
    for i in range(3):
        mask = (y_pred == i)
        if np.sum(mask) == 0:
            continue
        result[mask] = np.bincount(y_true[mask]).argmax()
    return result

y_labels = get_cluster_labels(y_kmeans, y_true)
cm = confusion_matrix(y_true, y_labels)
labels = ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.xlabel('Predicted labels')
plt.ylabel('True labels')
plt.title('Confusion Matrix for KMeans on Iris')
plt.tight_layout()
plt.show()

# ----------- ROC Curve (AUC ROC) for Multi-class -----------

# Binarize the true labels for one-vs-rest ROC computation
y_true_bin = label_binarize(y_true, classes=[0,1,2])
# Use cluster labels after relabeling as y_pred in the same shape
y_pred_bin = label_binarize(y_labels, classes=[0,1,2])

fpr = dict()
tpr = dict()
roc_auc = dict()
n_classes = y_true_bin.shape[1]

plt.figure(figsize=(8, 6))
colors = ['blue', 'red', 'green']
for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_bin[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])
    plt.plot(fpr[i], tpr[i], color=colors[i], lw=2,
             label=f'ROC curve for class {labels[i]} (area = {roc_auc[i]:0.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([-0.02, 1.0])
plt.ylim([0.0, 1.02])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves for KMeans Clustering on Iris (One-vs-Rest)')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()


from sklearn.metrics import precision_score, accuracy_score

# Accuracy calculation: overall correct predictions / total samples
accuracy = accuracy_score(y_true, y_labels)

# Precision calculation: average precision per class (macro average)
precision = precision_score(y_true, y_labels, average='macro')

print(f"Accuracy: {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
