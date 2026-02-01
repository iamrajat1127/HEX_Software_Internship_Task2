# HEX_Software_Internship_Task2
KMeans clustering on the Iris dataset with Elbow method, cluster evaluation (confusion matrix, ROC, accuracy, precision) and rich EDA visualizations using Plotly, Seaborn and Matplotlib.


# 🌸 Iris Dataset Clustering, Evaluation & Visualization using KMeans

This project demonstrates a complete data science workflow on the Iris dataset using **unsupervised learning (KMeans Clustering)** combined with **evaluation metrics, ROC curves, and exploratory data analysis (EDA)**.

It includes:
- **Elbow Method** to choose the optimal number of clusters
- **KMeans clustering** with cluster visualization (interactive Plotly)
- **Cluster → true label mapping** for evaluation
- **Confusion Matrix**, **ROC Curves (One-vs-Rest)**, **Accuracy**, and **Precision**
- **EDA visualizations**: pairplot, boxplots, histograms, correlation heatmap

---

## 📌 Dataset Used
- Source: `sklearn.datasets.load_iris()` (built-in Iris dataset)
- Samples: **150**
- Features: **4 numeric**
- Classes: **3 species**

Features:
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

Classes:
- Iris-setosa
- Iris-versicolor
- Iris-virginica

---

## ⚙️ Tech Stack / Libraries
- Python
- pandas, numpy
- matplotlib, seaborn
- plotly (interactive charts)
- scikit-learn (KMeans, metrics)

---

## 🧠 Workflow

### 1️⃣ Elbow Method (WCSS vs K)
- Computes **WCSS** for clusters **K = 1 to 10**
- Helps select the best K (usually the "elbow" point)

### 2️⃣ KMeans Clustering (K=3)
- Trains KMeans with **3 clusters**
- Visualizes clusters using Plotly scatter plot
- Plots cluster **centroids**

### 3️⃣ Cluster Label Mapping
Because KMeans is unsupervised, predicted cluster IDs don’t match the real class labels.
So we map each cluster to the **most common true label** inside it (majority voting).

### 4️⃣ Confusion Matrix Heatmap
- Shows how closely clusters match the actual species
- Visualized as a heatmap using seaborn

### 5️⃣ ROC Curve (Multi-class One-vs-Rest)
- Converts multiclass labels into binary format using `label_binarize`
- Plots ROC curve and AUC for each class (One-vs-Rest)

### 6️⃣ Accuracy & Precision
- **Accuracy**: overall correct predictions / total samples  
- **Precision (macro)**: average precision across all classes

### 7️⃣ Exploratory Data Analysis (EDA)
- Pairplot (feature relationships)
- Boxplots by species
- Feature histograms
- Correlation heatmap

---

## ▶️ How to Run

### 1) Install requirements
```bash
pip install pandas numpy matplotlib seaborn plotly scikit-learn
