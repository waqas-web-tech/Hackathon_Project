import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, silhouette_score
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="ML Model Explorer",
    page_icon="🤖",
    layout="wide"
)

# Title and description
st.title("🤖 Machine Learning Model Explorer")
st.markdown("Upload your dataset and explore different ML algorithms!")

# Sidebar navigation
st.sidebar.title("Navigation")
learning_type = st.sidebar.selectbox("Select Learning Type", ["Supervised", "Unsupervised"])

# File upload
uploaded_file = st.sidebar.file_uploader("Upload CSV File", type=["csv"])

def load_data():
    """Load and display dataset"""
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            return df
        except Exception as e:
            st.error(f"Error loading file: {e}")
            return None
    else:
        st.info("Please upload a CSV file to get started")
        return None

def preprocess_data(df, target_col=None):
    """Handle missing values, encoding, and scaling"""
    df_clean = df.copy()
    
    # Handle missing values
    if df_clean.isnull().sum().sum() > 0:
        st.warning("Missing values detected. Filling with median/mode.")
        for col in df_clean.columns:
            if df_clean[col].dtype in ['int64', 'float64']:
                df_clean[col].fillna(df_clean[col].median(), inplace=True)
            else:
                df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
    
    # Encode categorical variables
    le = LabelEncoder()
    for col in df_clean.columns:
        if df_clean[col].dtype == 'object':
            df_clean[col] = le.fit_transform(df_clean[col].astype(str))
    
    # Separate features and target
    if target_col and target_col in df_clean.columns:
        X = df_clean.drop(columns=[target_col])
        y = df_clean[target_col]
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        return X_scaled, y, X.columns.tolist()
    else:
        # For unsupervised learning, scale all features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_clean)
        return X_scaled, None, df_clean.columns.tolist()

def plot_confusion_matrix(y_true, y_pred):
    """Plot confusion matrix for classification"""
    fig, ax = plt.subplots(figsize=(8, 6))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix')
    st.pyplot(fig)

def plot_clusters(X, labels, algorithm_name):
    """Plot clusters for unsupervised learning"""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    if X.shape[1] >= 2:
        scatter = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', alpha=0.7)
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
    else:
        # If only one feature, create a 1D plot
        scatter = ax.scatter(X[:, 0], np.zeros_like(X[:, 0]), c=labels, cmap='viridis', alpha=0.7)
        ax.set_xlabel('Feature 1')
        ax.set_yticks([])
    
    ax.set_title(f'{algorithm_name} Clustering')
    plt.colorbar(scatter, ax=ax)
    st.pyplot(fig)

# Main application logic
df = load_data()

if df is not None:
    # Display dataset info
    st.subheader("Dataset Preview")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Rows", df.shape[0])
    with col2:
        st.metric("Total Columns", df.shape[1])
    with col3:
        st.metric("Missing Values", df.isnull().sum().sum())
    
    st.dataframe(df.head())
    
    # Show column information
    st.subheader("Column Information")
    st.write("**Numeric Columns:**", df.select_dtypes(include=[np.number]).columns.tolist())
    st.write("**Categorical Columns:**", df.select_dtypes(include=['object']).columns.tolist())
    
    # Model selection based on learning type
    if learning_type == "Supervised":
        st.sidebar.subheader("Supervised Learning")
        
        # Target column selection
        target_col = st.sidebar.selectbox("Select Target Column", df.columns)
        
        # Model selection
        model_name = st.sidebar.selectbox(
            "Select Algorithm",
            ["Decision Tree", "Random Forest", "SVM"]
        )
        
        # Hyperparameters
        st.sidebar.subheader("Model Parameters")
        
        if model_name == "Decision Tree":
            max_depth = st.sidebar.slider("Max Depth", 1, 20, 5)
            model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
            
        elif model_name == "Random Forest":
            n_estimators = st.sidebar.slider("Number of Estimators", 10, 200, 100)
            max_depth = st.sidebar.slider("Max Depth", 1, 20, 10)
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=42
            )
            
        elif model_name == "SVM":
            C = st.sidebar.slider("C (Regularization)", 0.1, 10.0, 1.0)
            kernel = st.sidebar.selectbox("Kernel", ["linear", "rbf", "poly"])
            model = SVC(C=C, kernel=kernel, random_state=42)
        
        # Preprocess data and train model
        if st.sidebar.button("Train Model"):
            with st.spinner("Training model..."):
                try:
                    # Preprocess data
                    X, y, feature_names = preprocess_data(df, target_col)
                    
                    # Split data
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=0.2, random_state=42
                    )
                    
                    # Train model
                    model.fit(X_train, y_train)
                    
                    # Make predictions
                    y_pred = model.predict(X_test)
                    
                    # Display results
                    st.subheader(f"{model_name} Results")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        accuracy = accuracy_score(y_test, y_pred)
                        st.metric("Accuracy", f"{accuracy:.4f}")
                        
                    with col2:
                        st.metric("Test Samples", len(y_test))
                    
                    # Confusion Matrix
                    plot_confusion_matrix(y_test, y_pred)
                    
                    # Classification Report
                    st.subheader("Classification Report")
                    report = classification_report(y_test, y_pred, output_dict=True)
                    report_df = pd.DataFrame(report).transpose()
                    st.dataframe(report_df)
                    
                except Exception as e:
                    st.error(f"Error during training: {e}")
    
    else:  # Unsupervised Learning
        st.sidebar.subheader("Unsupervised Learning")
        
        # Model selection
        model_name = st.sidebar.selectbox(
            "Select Algorithm",
            ["KMeans", "Agglomerative Clustering", "DBSCAN"]
        )
        
        # Hyperparameters
        st.sidebar.subheader("Model Parameters")
        
        if model_name == "KMeans":
            n_clusters = st.sidebar.slider("Number of Clusters", 2, 10, 3)
            model = KMeans(n_clusters=n_clusters, random_state=42)
            
        elif model_name == "Agglomerative Clustering":
            n_clusters = st.sidebar.slider("Number of Clusters", 2, 10, 3)
            linkage = st.sidebar.selectbox("Linkage", ["ward", "complete", "average", "single"])
            model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
            
        elif model_name == "DBSCAN":
            eps = st.sidebar.slider("EPS", 0.1, 2.0, 0.5)
            min_samples = st.sidebar.slider("Min Samples", 1, 20, 5)
            model = DBSCAN(eps=eps, min_samples=min_samples)
        
        # Run clustering
        if st.sidebar.button("Run Clustering"):
            with st.spinner("Running clustering algorithm..."):
                try:
                    # Preprocess data
                    X, _, feature_names = preprocess_data(df)
                    
                    # Fit model
                    if model_name == "DBSCAN":
                        labels = model.fit_predict(X)
                    else:
                        model.fit(X)
                        labels = model.labels_
                    
                    # Display results
                    st.subheader(f"{model_name} Clustering Results")
                    
                    # Plot clusters
                    plot_clusters(X, labels, model_name)
                    
                    # Metrics
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        n_clusters = len(np.unique(labels[labels >= 0]))  # Exclude noise points for DBSCAN
                        st.metric("Number of Clusters", n_clusters)
                    
                    with col2:
                        if len(np.unique(labels)) > 1:  # Need at least 2 clusters for silhouette score
                            silhouette_avg = silhouette_score(X, labels)
                            st.metric("Silhouette Score", f"{silhouette_avg:.4f}")
                        else:
                            st.metric("Silhouette Score", "N/A")
                    
                    # Show cluster distribution
                    st.subheader("Cluster Distribution")
                    cluster_counts = pd.Series(labels).value_counts().sort_index()
                    st.bar_chart(cluster_counts)
                    
                except Exception as e:
                    st.error(f"Error during clustering: {e}")

else:
    # Show instructions when no file is uploaded
    st.markdown("""
    ## How to use this ML Model Explorer:
    
    1. **Upload your CSV file** using the sidebar
    2. **Select Learning Type**: Supervised (classification) or Unsupervised (clustering)
    3. **For Supervised Learning**:
       - Select the target column you want to predict
       - Choose a classification algorithm
       - Adjust hyperparameters
       - Click "Train Model"
    4. **For Unsupervised Learning**:
       - Choose a clustering algorithm
       - Adjust parameters
       - Click "Run Clustering"
    
    ## Supported Algorithms:
    
    **Supervised Learning:**
    - Decision Tree Classifier
    - Random Forest Classifier
    - Support Vector Machine (SVM)
    
    **Unsupervised Learning:**
    - KMeans Clustering
    - Agglomerative Clustering
    - DBSCAN
    """)

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit | Machine Learning Model Explorer by MUHAMMAD WAQAS KHAN")