import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class FinancialAnomalyDetector:
    def __init__(self, contamination=0.05):
        self.contamination = contamination
        self.scaler = StandardScaler()
        self.iso_forest = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100
        )
        self.pca = PCA(n_components=2)  
    def generate_transaction_data(self, n_samples=1000, n_anomalies=50):
        np.random.seed(42)
        normal_amounts = np.random.gamma(2, 100, n_samples - n_anomalies)
        normal_frequency = np.random.poisson(5, n_samples - n_anomalies)
        normal_hour = np.random.normal(14, 4, n_samples - n_anomalies)
        normal_merchant_count = np.random.poisson(3, n_samples - n_anomalies)
        anomaly_amounts = np.random.uniform(1000, 5000, n_anomalies)
        anomaly_frequency = np.random.poisson(20, n_anomalies)
        anomaly_hour = np.random.uniform(0, 4, n_anomalies)
        anomaly_merchant_count = np.random.poisson(15, n_anomalies)
        amounts = np.concatenate([normal_amounts, anomaly_amounts])
        frequency = np.concatenate([normal_frequency, anomaly_frequency])
        hour = np.concatenate([normal_hour, anomaly_hour])
        merchant_count = np.concatenate([normal_merchant_count, anomaly_merchant_count])
        labels = np.concatenate([
            np.ones(n_samples - n_anomalies),
            -np.ones(n_anomalies)
        ])
        start_date = datetime.now() - timedelta(days=30)
        dates = [start_date + timedelta(hours=i*24/n_samples) for i in range(n_samples)]
        df = pd.DataFrame({
            'transaction_id': [f'TXN{i:06d}' for i in range(n_samples)],
            'date': dates,
            'amount': amounts,
            'transaction_frequency': frequency,
            'hour_of_day': np.clip(hour, 0, 23),
            'unique_merchants': merchant_count,
            'true_label': labels
        })
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        return df
    def add_statistical_features(self, df):
        """Add statistical features for better detection"""
        df = df.copy()
        df['amount_zscore'] = (df['amount'] - df['amount'].mean()) / df['amount'].std()
        df['amount_percentile'] = df['amount'].rank(pct=True)
        df['freq_zscore'] = (df['transaction_frequency'] - df['transaction_frequency'].mean()) / df['transaction_frequency'].std()
        df['is_night'] = (df['hour_of_day'] < 6) | (df['hour_of_day'] > 22)
        df['is_business_hours'] = (df['hour_of_day'] >= 9) & (df['hour_of_day'] <= 17)
        return df
    def train(self, df):
        features = ['amount', 'transaction_frequency', 'hour_of_day', 
                   'unique_merchants', 'amount_zscore', 'freq_zscore']
        X = df[features].values
        X_scaled = self.scaler.fit_transform(X)
        self.iso_forest.fit(X_scaled)
        self.pca.fit(X_scaled)
        print("✓ Model trained successfully!")
        return self
    def predict(self, df):
        features = ['amount', 'transaction_frequency', 'hour_of_day', 
                   'unique_merchants', 'amount_zscore', 'freq_zscore']
        X = df[features].values
        X_scaled = self.scaler.transform(X)
        predictions = self.iso_forest.predict(X_scaled)
        scores = self.iso_forest.score_samples(X_scaled)
        df_result = df.copy()
        df_result['prediction'] = predictions
        df_result['anomaly_score'] = scores
        df_result['is_anomaly'] = predictions == -1
        return df_result
    def evaluate_performance(self, df_result):
        # DETECTING PERFORMANCE
        if 'true_label' not in df_result.columns:
            print("No ground truth labels available for evaluation")
            return
        true_anomalies = df_result['true_label'] == -1
        detected_anomalies = df_result['prediction'] == -1
        tp = ((true_anomalies) & (detected_anomalies)).sum()
        fp = ((~true_anomalies) & (detected_anomalies)).sum()
        tn = ((~true_anomalies) & (~detected_anomalies)).sum()
        fn = ((true_anomalies) & (~detected_anomalies)).sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (tp + tn) / len(df_result)
        print("\n" + "="*50)
        print("ANOMALY DETECTION PERFORMANCE")
        print("="*50)
        print(f"Accuracy:  {accuracy:.2%}")
        print(f"Precision: {precision:.2%}")
        print(f"Recall:    {recall:.2%}")
        print(f"F1-Score:  {f1:.2%}")
        print(f"\nTrue Positives:  {tp}")
        print(f"False Positives: {fp}")
        print(f"True Negatives:  {tn}")
        print(f"False Negatives: {fn}")
        print("="*50)
    def visualize_results(self, df_result):
        """Create comprehensive visualizations"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        # 1. PCA Visualization
        features = ['amount', 'transaction_frequency', 'hour_of_day', 
                   'unique_merchants', 'amount_zscore', 'freq_zscore']
        X = df_result[features].values
        X_scaled = self.scaler.transform(X)
        X_pca = self.pca.transform(X_scaled)
        anomalies = df_result['is_anomaly']
        axes[0, 0].scatter(X_pca[~anomalies, 0], X_pca[~anomalies, 1], 
                          c='blue', alpha=0.5, label='Normal', s=30)
        axes[0, 0].scatter(X_pca[anomalies, 0], X_pca[anomalies, 1], 
                          c='red', alpha=0.7, label='Anomaly', s=50, marker='x')
        axes[0, 0].set_xlabel('First Principal Component')
        axes[0, 0].set_ylabel('Second Principal Component')
        axes[0, 0].set_title('PCA Visualization of Transactions')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        # 2. Transaction Amount Distribution
        axes[0, 1].hist(df_result[~anomalies]['amount'], bins=50, 
                       alpha=0.6, label='Normal', color='blue')
        axes[0, 1].hist(df_result[anomalies]['amount'], bins=20, 
                       alpha=0.6, label='Anomaly', color='red')
        axes[0, 1].set_xlabel('Transaction Amount ($)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Transaction Amount Distribution')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        # 3. Anomaly Score Distribution
        axes[1, 0].hist(df_result['anomaly_score'], bins=50, color='purple', alpha=0.7)
        axes[1, 0].axvline(df_result[anomalies]['anomaly_score'].max(), 
                          color='red', linestyle='--', label='Anomaly Threshold')
        axes[1, 0].set_xlabel('Anomaly Score')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Anomaly Score Distribution')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        # 4. Time Series of Anomalies
        df_sorted = df_result.sort_values('date')
        axes[1, 1].plot(df_sorted['date'], df_sorted['amount'], 
                       alpha=0.5, color='gray', linewidth=0.5)
        anomaly_points = df_sorted[df_sorted['is_anomaly']]
        axes[1, 1].scatter(anomaly_points['date'], anomaly_points['amount'], 
                          color='red', s=100, marker='x', label='Detected Anomalies')
        axes[1, 1].set_xlabel('Date')
        axes[1, 1].set_ylabel('Transaction Amount ($)')
        axes[1, 1].set_title('Anomalies Over Time')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].tick_params(axis='x', rotation=45)
        plt.tight_layout()
        plt.savefig('anomaly_detection_results.png', dpi=300, bbox_inches='tight')
        print("\n✓ Visualization saved as 'anomaly_detection_results.png'")
        plt.show()
    def generate_report(self, df_result):
        # GENERATING REPORT
        anomalies = df_result[df_result['is_anomaly']].copy()
        anomalies = anomalies.sort_values('anomaly_score')
        print("\n" + "="*80)
        print("TOP 10 MOST SUSPICIOUS TRANSACTIONS")
        print("="*80)
        report_cols = ['transaction_id', 'date', 'amount', 'transaction_frequency', 
                      'hour_of_day', 'unique_merchants', 'anomaly_score']
        print(anomalies[report_cols].head(10).to_string(index=False))
        print("="*80)
        anomalies[report_cols].to_csv('anomaly_report.csv', index=False)
        print("\n✓ Full anomaly report saved as 'anomaly_report.csv'")


def main():
    # MAIN EXECUTION FUNCTION
    print("\n" + "="*80)
    print(" AUTOMATED ANOMALY DETECTION ENGINE FOR FINANCIAL TRANSACTIONS")
    print("="*80 + "\n")
    detector = FinancialAnomalyDetector(contamination=0.05)
    print("Generating synthetic transaction data...")
    df = detector.generate_transaction_data(n_samples=1000, n_anomalies=50)
    print(f"✓ Generated {len(df)} transactions")
    print("\n Engineering features...")
    df = detector.add_statistical_features(df)
    print(" Features engineered")
    print("\n Training anomaly detection model...")
    detector.train(df)
    print("\n Detecting anomalies...")
    df_result = detector.predict(df)
    n_anomalies = df_result['is_anomaly'].sum()
    print(f" Detected {n_anomalies} anomalous transactions ({n_anomalies/len(df):.1%})")
    detector.evaluate_performance(df_result)
    print("\n Generating visualizations...")
    detector.visualize_results(df_result)
    detector.generate_report(df_result)
    print("\n Anomaly detection complete!\n")
if __name__ == "__main__":
    main()