"""
Data Loader for Phishing Detection Datasets
Handles SMS Smishing Collection (SSC), Phishing Email Curated (PEC), 
and Webpage Phishing Detection (WPD) datasets
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Optional, List
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os
import re


class DataLoader:
    """
    Base data loader class for phishing detection datasets
    """
    
    def __init__(self, data_path: str = None):
        """
        Initialize data loader
        Args:
        
            data_path: Path to the dataset file
        """
        self.data_path = data_path
        self.data = None
        self.labels = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def load(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load and return features and labels"""
        raise NotImplementedError
        
    def get_train_test_split(self, test_size: float = 0.2, 
                             random_state: int = 42) -> Tuple:
        """
        Split data into train and test sets
        
        Args:
            test_size: Proportion of test data
            random_state: Random seed
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        if self.data is None or self.labels is None:
            self.load()
            
        return train_test_split(
            self.data, self.labels,
            test_size=test_size,
            random_state=random_state,
            stratify=self.labels
        )


class SMSDataLoader(DataLoader):
    """
    Data loader for SMS Smishing Collection (SSC) Dataset
    """
    
    def __init__(self, data_path: str = None):
        super().__init__(data_path)
        self.text_column = 'Message'
        self.label_column = 'Label'
        
    def load(self) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Load SMS dataset
        
        Returns:
            Tuple of (DataFrame with messages, labels array)
        """
        if self.data_path and os.path.exists(self.data_path):
            self.data = pd.read_csv(self.data_path)
        else:
            # Create synthetic dataset for demonstration
            self.data = self._create_synthetic_data()
        
        # Extract labels
        if self.label_column in self.data.columns:
            self.labels = self.label_encoder.fit_transform(self.data[self.label_column])
        else:
            # Binary: 0=ham, 1=spam
            self.labels = np.zeros(len(self.data))
            
        return self.data, self.labels
    
    def _create_synthetic_data(self, n_samples: int = 1000) -> pd.DataFrame:
        """Create synthetic SMS data for demonstration"""
        
        # Sample phishing SMS messages
        phishing_templates = [
            "URGENT: Your bank account has been locked. Click here to verify: {url}",
            "Congratulations! You've won ${amount}. Claim now: {url}",
            "Your package delivery failed. Update info: {url}",
            "Account suspended. Verify immediately: {url}",
            "Security alert: Unusual login detected. Confirm: {url}",
            "You have a pending refund of ${amount}. Click: {url}",
            "Final warning: Your service will be terminated. Act now: {url}",
            "Free gift card! Claim yours: {url}",
        ]
        
        # Sample legitimate SMS messages
        legitimate_templates = [
            "Hey, are you coming to the party tonight?",
            "Your OTP is {code}. Do not share this with anyone.",
            "Meeting rescheduled to 3 PM tomorrow.",
            "Thanks for your order. Delivery expected by Friday.",
            "Your appointment is confirmed for Monday at 10 AM.",
            "Happy birthday! Hope you have a great day!",
            "Don't forget to pick up groceries on your way home.",
            "The project deadline has been extended to next week.",
        ]
        
        messages = []
        labels = []
        
        for _ in range(n_samples // 2):
            # Phishing message
            template = np.random.choice(phishing_templates)
            msg = template.format(
                url=f"http://suspicious-{np.random.randint(1000, 9999)}.com",
                amount=np.random.randint(100, 10000),
                code=np.random.randint(100000, 999999)
            )
            messages.append(msg)
            labels.append('spam')
            
            # Legitimate message
            template = np.random.choice(legitimate_templates)
            msg = template.format(code=np.random.randint(100000, 999999))
            messages.append(msg)
            labels.append('ham')
        
        return pd.DataFrame({
            'Message': messages,
            'Label': labels
        })
    
    def extract_features(self) -> np.ndarray:
        """
        Extract features from SMS messages
        
        Returns:
            Feature matrix
        """
        from utils import TextFeatureExtractor, URLFeatureExtractor
        
        if self.data is None:
            self.load()
        
        features_list = []
        
        for _, row in self.data.iterrows():
            message = str(row.get(self.text_column, ''))
            
            # Extract text features
            text_features = TextFeatureExtractor.extract_text_features(message)
            
            # Extract URLs from message and get URL features
            urls = re.findall(r'https?://\S+|www\.\S+', message)
            if urls:
                url_features = URLFeatureExtractor.extract_url_features(urls[0])
            else:
                url_features = URLFeatureExtractor._get_default_features()
            
            # Combine features
            all_features = list(text_features.values()) + list(url_features.values())
            features_list.append(all_features)
        
        return np.array(features_list, dtype=np.float32)


class EmailDataLoader(DataLoader):
    """
    Data loader for Phishing Email Curated (PEC) Dataset
    """
    
    def __init__(self, data_path: str = None):
        super().__init__(data_path)
        self.body_column = 'body'
        self.subject_column = 'subject'
        self.label_column = 'label'
        
    def load(self) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Load Email dataset
        
        Returns:
            Tuple of (DataFrame with emails, labels array)
        """
        if self.data_path and os.path.exists(self.data_path):
            self.data = pd.read_csv(self.data_path)
        else:
            # Create synthetic dataset
            self.data = self._create_synthetic_data()
        
        # Extract labels
        if self.label_column in self.data.columns:
            self.labels = self.label_encoder.fit_transform(self.data[self.label_column])
        else:
            self.labels = np.zeros(len(self.data))
            
        return self.data, self.labels
    
    def _create_synthetic_data(self, n_samples: int = 1000) -> pd.DataFrame:
        """Create synthetic email data for demonstration"""
        
        phishing_subjects = [
            "URGENT: Account Verification Required",
            "Your Account Has Been Suspended",
            "Action Required: Confirm Your Identity",
            "Security Alert: Unusual Activity Detected",
            "Important: Update Your Payment Information",
        ]
        
        phishing_bodies = [
            "Dear Customer, We have detected unusual activity on your account. "
            "Please verify your identity immediately by clicking the link below: {url}",
            "Your account has been temporarily suspended. To restore access, "
            "please update your information here: {url}",
            "We noticed a login from an unrecognized device. If this wasn't you, "
            "secure your account now: {url}",
        ]
        
        legitimate_subjects = [
            "Weekly Newsletter",
            "Your Order Confirmation",
            "Meeting Reminder",
            "Project Update",
            "Monthly Report",
        ]
        
        legitimate_bodies = [
            "Hi, Here's your weekly newsletter with the latest updates and news.",
            "Thank you for your order. Your order number is #{order_num}.",
            "This is a reminder about our meeting scheduled for tomorrow at 2 PM.",
            "Please find attached the project update for this week.",
            "The monthly report is now available for your review.",
        ]
        
        emails = []
        
        for _ in range(n_samples // 2):
            # Phishing email
            emails.append({
                'sender': f"security@fake-{np.random.randint(1000, 9999)}.com",
                'receiver': "user@example.com",
                'subject': np.random.choice(phishing_subjects),
                'body': np.random.choice(phishing_bodies).format(
                    url=f"http://phishing-{np.random.randint(1000, 9999)}.com"
                ),
                'label': 'phishing'
            })
            
            # Legitimate email
            emails.append({
                'sender': f"contact@legitimate-company.com",
                'receiver': "user@example.com",
                'subject': np.random.choice(legitimate_subjects),
                'body': np.random.choice(legitimate_bodies).format(
                    order_num=np.random.randint(100000, 999999)
                ),
                'label': 'legitimate'
            })
        
        return pd.DataFrame(emails)
    
    def extract_features(self) -> np.ndarray:
        """
        Extract features from emails
        
        Returns:
            Feature matrix
        """
        from utils import TextFeatureExtractor, HTMLFeatureExtractor, URLFeatureExtractor
        
        if self.data is None:
            self.load()
        
        features_list = []
        
        for _, row in self.data.iterrows():
            body = str(row.get(self.body_column, ''))
            subject = str(row.get(self.subject_column, ''))
            
            # Combine subject and body
            full_text = f"{subject} {body}"
            
            # Extract text features
            text_features = TextFeatureExtractor.extract_text_features(full_text)
            
            # Extract HTML features if present
            html_features = HTMLFeatureExtractor.extract_html_features(body)
            
            # Extract URLs and get URL features
            urls = re.findall(r'https?://\S+|www\.\S+', body)
            if urls:
                url_features = URLFeatureExtractor.extract_url_features(urls[0])
            else:
                url_features = URLFeatureExtractor._get_default_features()
            
            # Combine all features
            all_features = (list(text_features.values()) + 
                          list(html_features.values()) + 
                          list(url_features.values()))
            features_list.append(all_features)
        
        return np.array(features_list, dtype=np.float32)


class URLDataLoader(DataLoader):
    """
    Data loader for Webpage Phishing Detection (WPD) Dataset
    """
    
    def __init__(self, data_path: str = None):
        super().__init__(data_path)
        self.url_column = 'URL'
        self.label_column = 'Status'
        
    def load(self) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Load URL dataset
        
        Returns:
            Tuple of (DataFrame with URLs, labels array)
        """
        if self.data_path and os.path.exists(self.data_path):
            self.data = pd.read_csv(self.data_path)
        else:
            # Create synthetic dataset
            self.data = self._create_synthetic_data()
        
        # Extract labels
        if self.label_column in self.data.columns:
            # Convert to binary: legitimate=0, phishing=1
            labels = self.data[self.label_column].astype(str).str.lower()
            self.labels = (labels.isin(['phishing', '1', 'malicious'])).astype(int).values
        else:
            self.labels = np.zeros(len(self.data))
            
        return self.data, self.labels
    
    def _create_synthetic_data(self, n_samples: int = 1000) -> pd.DataFrame:
        """Create synthetic URL data for demonstration"""
        
        legitimate_domains = [
            "google.com", "facebook.com", "amazon.com", "microsoft.com",
            "apple.com", "netflix.com", "github.com", "stackoverflow.com"
        ]
        
        suspicious_patterns = [
            "login-verify", "account-update", "secure-bank",
            "paypal-confirm", "amazon-alert", "google-security"
        ]
        
        urls = []
        labels = []
        
        for _ in range(n_samples // 2):
            # Phishing URL
            pattern = np.random.choice(suspicious_patterns)
            tld = np.random.choice(['.tk', '.ml', '.xyz', '.click', '.info'])
            phishing_url = f"http://{pattern}-{np.random.randint(100, 999)}{tld}/verify?id={np.random.randint(10000, 99999)}"
            urls.append(phishing_url)
            labels.append('phishing')
            
            # Legitimate URL
            domain = np.random.choice(legitimate_domains)
            path = np.random.choice(['', '/products', '/about', '/contact', '/help'])
            legitimate_url = f"https://www.{domain}{path}"
            urls.append(legitimate_url)
            labels.append('legitimate')
        
        return pd.DataFrame({
            'URL': urls,
            'Status': labels
        })
    
    def extract_features(self) -> np.ndarray:
        """
        Extract features from URLs
        
        Returns:
            Feature matrix
        """
        from utils import URLFeatureExtractor
        
        if self.data is None:
            self.load()
        
        features_list = []
        
        for _, row in self.data.iterrows():
            url = str(row.get(self.url_column, ''))
            
            # Extract URL features
            url_features = URLFeatureExtractor.extract_url_features(url)
            features_list.append(list(url_features.values()))
        
        return np.array(features_list, dtype=np.float32)
    
    def load_with_features(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load dataset with pre-extracted features if available
        
        Returns:
            Tuple of (features, labels)
        """
        self.load()
        
        # Check if dataset already has features
        feature_columns = [col for col in self.data.columns 
                         if col not in ['URL', 'Status', 'url', 'status', 'label']]
        
        if len(feature_columns) > 5:  # Likely has features
            features = self.data[feature_columns].values.astype(np.float32)
            # Handle NaN values
            features = np.nan_to_num(features, nan=0.0)
            return features, self.labels
        else:
            return self.extract_features(), self.labels


class MultiSourceDataLoader:
    """
    Combined data loader for multi-source phishing detection
    Handles SMS, Email, and URL data together
    """
    
    def __init__(self, sms_path: str = None, email_path: str = None, 
                 url_path: str = None):
        """
        Initialize multi-source data loader
        
        Args:
            sms_path: Path to SMS dataset
            email_path: Path to Email dataset
            url_path: Path to URL dataset
        """
        self.sms_loader = SMSDataLoader(sms_path)
        self.email_loader = EmailDataLoader(email_path)
        self.url_loader = URLDataLoader(url_path)
        
    def load_all(self) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Load all datasets
        
        Returns:
            Dictionary with dataset names as keys and (features, labels) as values
        """
        results = {}
        
        # Load and extract features for each dataset
        print("Loading SMS dataset...")
        self.sms_loader.load()
        sms_features = self.sms_loader.extract_features()
        results['sms'] = (sms_features, self.sms_loader.labels)
        
        print("Loading Email dataset...")
        self.email_loader.load()
        email_features = self.email_loader.extract_features()
        results['email'] = (email_features, self.email_loader.labels)
        
        print("Loading URL dataset...")
        url_features, url_labels = self.url_loader.load_with_features()
        results['url'] = (url_features, url_labels)
        
        return results
    
    def get_combined_dataset(self, normalize: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get combined dataset from all sources
        Note: Features are aligned to have the same dimensions
        
        Returns:
            Tuple of (features, labels, source_indicators)
        """
        datasets = self.load_all()
        
        # Find maximum feature dimension
        max_features = max(d[0].shape[1] for d in datasets.values())
        
        all_features = []
        all_labels = []
        all_sources = []
        
        for source_id, (name, (features, labels)) in enumerate(datasets.items()):
            # Pad features to match max dimension
            if features.shape[1] < max_features:
                padding = np.zeros((features.shape[0], max_features - features.shape[1]))
                features = np.hstack([features, padding])
            
            all_features.append(features)
            all_labels.append(labels)
            all_sources.append(np.full(len(labels), source_id))
        
        combined_features = np.vstack(all_features)
        combined_labels = np.concatenate(all_labels)
        combined_sources = np.concatenate(all_sources)
        
        if normalize:
            scaler = StandardScaler()
            combined_features = scaler.fit_transform(combined_features)
        
        return combined_features, combined_labels, combined_sources


def load_dataset(dataset_type: str, data_path: str = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience function to load a specific dataset type
    
    Args:
        dataset_type: One of 'sms', 'email', 'url'
        data_path: Optional path to dataset file
        
    Returns:
        Tuple of (features, labels)
    """
    loaders = {
        'sms': SMSDataLoader,
        'email': EmailDataLoader,
        'url': URLDataLoader
    }
    
    if dataset_type not in loaders:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    loader = loaders[dataset_type](data_path)
    loader.load()
    
    if dataset_type == 'url':
        features, labels = loader.load_with_features()
    else:
        features = loader.extract_features()
        labels = loader.labels
    
    return features, labels


def prepare_data_for_training(features: np.ndarray, labels: np.ndarray,
                             test_size: float = 0.2,
                             random_state: int = 42,
                             normalize: bool = True) -> Tuple:
    """
    Prepare data for training
    
    Args:
        features: Feature matrix
        labels: Label array
        test_size: Proportion for test set
        random_state: Random seed
        normalize: Whether to normalize features
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test, scaler)
    """
    # Handle NaN and infinite values
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels
    )
    
    scaler = None
    if normalize:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, scaler
