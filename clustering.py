"""
Machine Learning Clustering Module:
Trains and serves K-Means clustering model for travel destinations.
Dynamically labels clusters based on centroid feature averages.
"""
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Any
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import config
import preprocessing

class DestinationClusterModel:
    def __init__(self, n_clusters: int = config.DEFAULT_N_CLUSTERS, random_state: int = config.RANDOM_STATE):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler: StandardScaler = None
        self.kmeans: KMeans = None
        self.cluster_labels_: Dict[int, str] = {}
        self.feature_names: List[str] = config.NUMERICAL_FEATURES

    def train_or_load(self, force_retrain: bool = False) -> Tuple[KMeans, StandardScaler, Dict[int, str]]:
        """Load trained models from disk, or train fresh if not found."""
        if not force_retrain and config.KMEANS_MODEL_PATH.exists() and config.SCALER_MODEL_PATH.exists():
            try:
                self.kmeans = joblib.load(config.KMEANS_MODEL_PATH)
                self.scaler = joblib.load(config.SCALER_MODEL_PATH)
                # Compute dynamic cluster interpretation labels
                df = preprocessing.load_destinations_data()
                self._generate_cluster_labels(df)
                return self.kmeans, self.scaler, self.cluster_labels_
            except Exception as e:
                print(f"Warning: Could not load saved models ({e}), retraining...")

        return self.train()

    def train(self) -> Tuple[KMeans, StandardScaler, Dict[int, str]]:
        """Train K-Means clustering on the destination dataset."""
        df = preprocessing.load_destinations_data()
        X = preprocessing.get_feature_matrix(df, self.feature_names)

        # Scale features using StandardScaler
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # Train K-Means
        # Adjust n_clusters if dataset length is smaller than default n_clusters
        effective_clusters = min(self.n_clusters, len(df))
        self.kmeans = KMeans(
            n_clusters=effective_clusters,
            random_state=self.random_state,
            n_init=10
        )
        self.kmeans.fit(X_scaled)

        # Save artifacts
        joblib.dump(self.kmeans, config.KMEANS_MODEL_PATH)
        joblib.dump(self.scaler, config.SCALER_MODEL_PATH)

        # Dynamic label generation based on centroid feature dominance
        self._generate_cluster_labels(df)

        return self.kmeans, self.scaler, self.cluster_labels_

    def _generate_cluster_labels(self, df: pd.DataFrame):
        """
        Derives meaningful human-readable labels for each cluster by analyzing
        the highest average interest features within that cluster.
        DOES NOT hardcode labels; derives from data.
        """
        X = preprocessing.get_feature_matrix(df, self.feature_names)
        X_scaled = self.scaler.transform(X)
        cluster_assignments = self.kmeans.predict(X_scaled)
        
        df_copy = df.copy()
        df_copy["cluster"] = cluster_assignments

        # Map interest score names for clean naming
        score_keys = [
            ("nature_score", "Nature"),
            ("adventure_score", "Adventure"),
            ("heritage_score", "Heritage & History"),
            ("beach_score", "Coastal & Beaches"),
            ("temple_score", "Temples & Spiritual"),
            ("shopping_score", "Bazaars & Shopping"),
            ("food_score", "Gastronomy & Food"),
            ("relaxation_score", "Tranquility & Relaxation"),
            ("wildlife_score", "Wildlife & Flora"),
            ("photography_score", "Scenic Photography")
        ]

        self.cluster_labels_ = {}
        for c in range(self.kmeans.n_clusters):
            cluster_subset = df_copy[df_copy["cluster"] == c]
            if len(cluster_subset) == 0:
                self.cluster_labels_[c] = f"Cluster {c} (General)"
                continue

            # Compute mean score for each interest in this cluster
            feature_means = []
            for col_name, label_name in score_keys:
                mean_val = cluster_subset[col_name].mean()
                feature_means.append((label_name, mean_val))

            # Sort by mean score descending
            feature_means.sort(key=lambda x: x[1], reverse=True)
            top_1 = feature_means[0][0]
            top_2 = feature_means[1][0]
            
            # Data-driven label from top 2 dominant traits
            self.cluster_labels_[c] = f"{top_1} & {top_2}"

    def predict_destination_cluster(self, feature_vector: np.ndarray) -> int:
        """Predict cluster index for an arbitrary feature vector."""
        if self.kmeans is None or self.scaler is None:
            self.train_or_load()
            
        scaled_vec = self.scaler.transform(feature_vector.reshape(1, -1))
        return int(self.kmeans.predict(scaled_vec)[0])

    def get_destinations_with_clusters(self) -> pd.DataFrame:
        """Returns dataframe of destinations enriched with cluster ID and label."""
        if self.kmeans is None or self.scaler is None:
            self.train_or_load()

        df = preprocessing.load_destinations_data()
        X = preprocessing.get_feature_matrix(df, self.feature_names)
        X_scaled = self.scaler.transform(X)
        df["cluster_id"] = self.kmeans.predict(X_scaled)
        df["cluster_name"] = df["cluster_id"].map(self.cluster_labels_)
        return df

# Module level helper instance
cluster_model = DestinationClusterModel()

def get_cluster_model() -> DestinationClusterModel:
    """Singleton getter that ensures model is ready."""
    if cluster_model.kmeans is None:
        cluster_model.train_or_load()
    return cluster_model
