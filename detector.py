#!/usr/bin/env python3
"""
Phishing Detector - Practical CLI Application
Detect phishing attempts in URLs, emails, and SMS messages.
"""

import argparse
import json
import os
import sys
import pickle
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import ModelConfig, BERTConfig, SPCAConfig, CSOAConfig, DataConfig, PathConfig
from utils import URLFeatureExtractor, TextFeatureExtractor, HTMLFeatureExtractor, JavaScriptFeatureExtractor
from utils import combine_features, normalize_features

import numpy as np

# Try importing torch components
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Running in feature-extraction only mode.")


class PhishingDetector:
    """Main phishing detection class for practical use."""
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the phishing detector.
        
        Args:
            model_path: Path to pre-trained model (optional)
        """
        self.url_extractor = URLFeatureExtractor()
        self.text_extractor = TextFeatureExtractor()
        self.html_extractor = HTMLFeatureExtractor()
        self.js_extractor = JavaScriptFeatureExtractor()
        
        self.model = None
        self.scaler = None
        self.feature_selector = None
        self.is_trained = False
        
        # Blacklist storage
        self.blacklist_path = os.path.join(os.path.dirname(__file__), 'blacklist.json')
        self.blacklist = self._load_blacklist()
        
        # Load model if path provided
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def _load_blacklist(self) -> Dict:
        """Load blacklist from file."""
        if os.path.exists(self.blacklist_path):
            try:
                with open(self.blacklist_path, 'r') as f:
                    return json.load(f)
            except:
                pass
        return {'urls': [], 'domains': [], 'emails': [], 'phone_numbers': []}
    
    def _save_blacklist(self):
        """Save blacklist to file."""
        with open(self.blacklist_path, 'w') as f:
            json.dump(self.blacklist, f, indent=2)
    
    def add_to_blacklist(self, item: str, item_type: str = 'urls'):
        """Add item to blacklist."""
        if item_type in self.blacklist and item not in self.blacklist[item_type]:
            self.blacklist[item_type].append(item)
            self._save_blacklist()
            return True
        return False
    
    def is_blacklisted(self, item: str) -> Tuple[bool, str]:
        """Check if item is in blacklist."""
        # Check exact match
        for category, items in self.blacklist.items():
            if item in items:
                return True, category
        
        # Check domain match for URLs
        if '://' in item or '.' in item:
            from urllib.parse import urlparse
            try:
                parsed = urlparse(item if '://' in item else f'http://{item}')
                domain = parsed.netloc or parsed.path.split('/')[0]
                if domain in self.blacklist.get('domains', []):
                    return True, 'domains'
            except:
                pass
        
        return False, ''
    
    def extract_features(self, content: str, content_type: str = 'url') -> np.ndarray:
        """
        Extract features from content.
        
        Args:
            content: The content to analyze (URL, email text, or SMS)
            content_type: Type of content ('url', 'email', 'sms')
            
        Returns:
            Feature vector as numpy array
        """
        features = []
        
        if content_type == 'url':
            # Extract URL features
            url_features = self.url_extractor.extract_url_features(content)
            features.extend(list(url_features.values()))
            
            # Try to fetch and analyze HTML if it's a full URL
            if content.startswith('http'):
                try:
                    import requests
                    response = requests.get(content, timeout=5, verify=False)
                    html_content = response.text
                    
                    # Extract HTML features
                    html_features = self.html_extractor.extract_html_features(html_content)
                    features.extend(list(html_features.values()))
                    
                    # Extract JavaScript features
                    js_features = self.js_extractor.extract_js_features(html_content)
                    features.extend(list(js_features.values()))
                except:
                    # Add zeros for HTML and JS features if fetch fails
                    features.extend([0] * 33)  # 18 HTML + 15 JS features
            else:
                features.extend([0] * 33)
                
        elif content_type in ['email', 'sms']:
            # Extract text features
            text_features = self.text_extractor.extract_text_features(content)
            features.extend(list(text_features.values()))
            
            # Extract any URLs from the text
            import re
            urls = re.findall(r'https?://[^\s<>"\']+|www\.[^\s<>"\']+', content)
            if urls:
                # Analyze first URL found
                url_features = self.url_extractor.extract_url_features(urls[0])
                features.extend(list(url_features.values()))
            else:
                features.extend([0] * 35)  # URL feature count
        
        return np.array(features, dtype=np.float32)
    
    def analyze_url(self, url: str) -> Dict:
        """
        Analyze a URL for phishing indicators.
        
        Args:
            url: URL to analyze
            
        Returns:
            Analysis results dictionary
        """
        result = {
            'url': url,
            'timestamp': datetime.now().isoformat(),
            'blacklisted': False,
            'risk_score': 0.0,
            'risk_level': 'unknown',
            'indicators': [],
            'recommendation': ''
        }
        
        # Check blacklist first
        is_bl, bl_type = self.is_blacklisted(url)
        if is_bl:
            result['blacklisted'] = True
            result['risk_score'] = 1.0
            result['risk_level'] = 'critical'
            result['indicators'].append(f'URL found in {bl_type} blacklist')
            result['recommendation'] = 'DO NOT visit this URL. It has been identified as malicious.'
            return result
        
        # Extract features
        features = self.url_extractor.extract_url_features(url)
        
        # Analyze indicators
        indicators = []
        risk_score = 0.0
        
        # Check for IP address
        if features.get('has_ip', 0):
            indicators.append('URL contains IP address instead of domain name')
            risk_score += 0.3
        
        # Check URL length
        if features.get('url_length', 0) > 75:
            indicators.append(f'Unusually long URL ({features.get("url_length", 0)} characters)')
            risk_score += 0.15
        
        # Check for suspicious characters
        if features.get('has_at_symbol', 0):
            indicators.append('URL contains @ symbol (potential redirect trick)')
            risk_score += 0.25
        
        if features.get('double_slash_redirect', 0):
            indicators.append('URL contains double slash redirect')
            risk_score += 0.2
        
        # Check for suspicious TLD
        suspicious_tlds = ['.tk', '.ml', '.ga', '.cf', '.gq', '.xyz', '.top', '.club', '.work']
        if any(url.lower().endswith(tld) for tld in suspicious_tlds):
            indicators.append('Suspicious top-level domain')
            risk_score += 0.2
        
        # Check for HTTPS
        if not url.startswith('https://'):
            indicators.append('URL does not use HTTPS encryption')
            risk_score += 0.1
        
        # Check subdomain count
        if features.get('subdomain_count', 0) > 3:
            indicators.append(f'Excessive subdomains ({features.get("subdomain_count", 0)})')
            risk_score += 0.15
        
        # Check for suspicious patterns
        suspicious_patterns = ['login', 'signin', 'verify', 'secure', 'account', 'update', 'confirm']
        url_lower = url.lower()
        found_patterns = [p for p in suspicious_patterns if p in url_lower]
        if found_patterns:
            indicators.append(f'Contains suspicious keywords: {", ".join(found_patterns)}')
            risk_score += 0.1 * len(found_patterns)
        
        # Check for brand impersonation
        brands = ['paypal', 'amazon', 'apple', 'microsoft', 'google', 'facebook', 'netflix', 'bank']
        for brand in brands:
            if brand in url_lower and brand not in url_lower.split('/')[2] if '://' in url else url_lower.split('/')[0]:
                indicators.append(f'Possible {brand.title()} impersonation')
                risk_score += 0.3
                break
        
        # Normalize risk score
        risk_score = min(risk_score, 1.0)
        
        # Determine risk level
        if risk_score < 0.2:
            risk_level = 'low'
            recommendation = 'URL appears relatively safe, but always exercise caution.'
        elif risk_score < 0.5:
            risk_level = 'medium'
            recommendation = 'URL shows some suspicious indicators. Verify the source before proceeding.'
        elif risk_score < 0.8:
            risk_level = 'high'
            recommendation = 'URL shows multiple phishing indicators. Strongly advise not to visit.'
        else:
            risk_level = 'critical'
            recommendation = 'URL is highly likely to be a phishing attempt. DO NOT visit.'
        
        result['risk_score'] = round(risk_score, 3)
        result['risk_level'] = risk_level
        result['indicators'] = indicators
        result['recommendation'] = recommendation
        result['features'] = {k: float(v) if isinstance(v, (int, float, np.number)) else v 
                            for k, v in features.items()}
        
        # Add to blacklist if critical
        if risk_level == 'critical':
            self.add_to_blacklist(url, 'urls')
        
        return result
    
    def analyze_email(self, email_content: str, sender: str = '', subject: str = '') -> Dict:
        """
        Analyze an email for phishing indicators.
        
        Args:
            email_content: Email body text
            sender: Sender email address
            subject: Email subject
            
        Returns:
            Analysis results dictionary
        """
        full_content = f"{subject}\n{email_content}"
        
        result = {
            'type': 'email',
            'timestamp': datetime.now().isoformat(),
            'sender': sender,
            'subject': subject,
            'risk_score': 0.0,
            'risk_level': 'unknown',
            'indicators': [],
            'urls_found': [],
            'recommendation': ''
        }
        
        # Check sender blacklist
        if sender:
            is_bl, _ = self.is_blacklisted(sender)
            if is_bl:
                result['risk_score'] = 1.0
                result['risk_level'] = 'critical'
                result['indicators'].append('Sender is blacklisted')
                result['recommendation'] = 'This email is from a known malicious sender. Delete immediately.'
                return result
        
        # Extract text features
        features = self.text_extractor.extract_text_features(full_content)
        
        indicators = []
        risk_score = 0.0
        
        # Check for urgency words
        if features.get('urgency_word_count', 0) > 2:
            indicators.append(f'High urgency language detected ({features.get("urgency_word_count", 0)} instances)')
            risk_score += 0.2
        
        # Check for phishing indicators
        if features.get('phishing_indicator_count', 0) > 0:
            indicators.append(f'Phishing keywords detected ({features.get("phishing_indicator_count", 0)} instances)')
            risk_score += 0.25
        
        # Check for suspicious sender patterns
        if sender:
            # Check for display name tricks
            if '<' in sender and '>' in sender:
                indicators.append('Sender uses display name (potential spoofing)')
                risk_score += 0.1
            
            # Check for suspicious domains
            suspicious_domains = ['gmail.com', 'yahoo.com', 'hotmail.com']
            legitimate_senders = ['support', 'noreply', 'admin', 'security']
            
            sender_lower = sender.lower()
            for legit in legitimate_senders:
                for susp in suspicious_domains:
                    if legit in sender_lower and susp in sender_lower:
                        indicators.append(f'Suspicious sender: legitimate-looking name with free email provider')
                        risk_score += 0.3
                        break
        
        # Extract and analyze URLs
        import re
        urls = re.findall(r'https?://[^\s<>"\']+|www\.[^\s<>"\']+', full_content)
        result['urls_found'] = urls
        
        for url in urls[:5]:  # Analyze first 5 URLs
            url_analysis = self.analyze_url(url)
            if url_analysis['risk_level'] in ['high', 'critical']:
                indicators.append(f'Contains suspicious URL: {url[:50]}...' if len(url) > 50 else f'Contains suspicious URL: {url}')
                risk_score += url_analysis['risk_score'] * 0.3
        
        # Check subject line
        subject_lower = subject.lower()
        suspicious_subjects = ['urgent', 'verify', 'suspended', 'confirm', 'alert', 'warning', 'action required']
        for susp in suspicious_subjects:
            if susp in subject_lower:
                indicators.append(f'Suspicious subject line keyword: "{susp}"')
                risk_score += 0.15
                break
        
        # Check for attachment mentions without actual attachments
        attachment_words = ['attachment', 'attached', 'enclosed', 'invoice', 'receipt']
        if any(word in full_content.lower() for word in attachment_words):
            indicators.append('Mentions attachments (verify before opening any)')
            risk_score += 0.1
        
        # Normalize risk score
        risk_score = min(risk_score, 1.0)
        
        # Determine risk level
        if risk_score < 0.2:
            risk_level = 'low'
            recommendation = 'Email appears relatively safe, but always verify sender identity.'
        elif risk_score < 0.5:
            risk_level = 'medium'
            recommendation = 'Email shows some suspicious indicators. Do not click links or provide information.'
        elif risk_score < 0.8:
            risk_level = 'high'
            recommendation = 'Email shows multiple phishing indicators. Report as phishing and delete.'
        else:
            risk_level = 'critical'
            recommendation = 'Email is highly likely to be a phishing attempt. Delete immediately.'
        
        result['risk_score'] = round(risk_score, 3)
        result['risk_level'] = risk_level
        result['indicators'] = indicators
        result['recommendation'] = recommendation
        
        # Add sender to blacklist if critical
        if risk_level == 'critical' and sender:
            self.add_to_blacklist(sender, 'emails')
        
        return result
    
    def analyze_sms(self, sms_content: str, sender: str = '') -> Dict:
        """
        Analyze an SMS message for smishing indicators.
        
        Args:
            sms_content: SMS text content
            sender: Sender phone number or ID
            
        Returns:
            Analysis results dictionary
        """
        result = {
            'type': 'sms',
            'timestamp': datetime.now().isoformat(),
            'sender': sender,
            'risk_score': 0.0,
            'risk_level': 'unknown',
            'indicators': [],
            'urls_found': [],
            'recommendation': ''
        }
        
        # Check sender blacklist
        if sender:
            is_bl, _ = self.is_blacklisted(sender)
            if is_bl:
                result['risk_score'] = 1.0
                result['risk_level'] = 'critical'
                result['indicators'].append('Sender is blacklisted')
                result['recommendation'] = 'This SMS is from a known malicious sender. Delete immediately.'
                return result
        
        features = self.text_extractor.extract_text_features(sms_content)
        
        indicators = []
        risk_score = 0.0
        
        # Check for urgency
        if features.get('urgency_word_count', 0) > 0:
            indicators.append('Contains urgency language')
            risk_score += 0.2
        
        # Check for phishing indicators
        if features.get('phishing_indicator_count', 0) > 0:
            indicators.append('Contains phishing keywords')
            risk_score += 0.25
        
        # Extract and analyze URLs
        import re
        urls = re.findall(r'https?://[^\s]+|www\.[^\s]+|bit\.ly/[^\s]+|tinyurl\.com/[^\s]+', sms_content)
        result['urls_found'] = urls
        
        # URL shorteners are common in smishing
        shorteners = ['bit.ly', 'tinyurl', 'goo.gl', 't.co', 'ow.ly', 'is.gd', 'buff.ly']
        for url in urls:
            if any(short in url.lower() for short in shorteners):
                indicators.append(f'Contains shortened URL (hiding true destination): {url}')
                risk_score += 0.35
            else:
                url_analysis = self.analyze_url(url)
                if url_analysis['risk_level'] in ['high', 'critical']:
                    indicators.append(f'Contains suspicious URL')
                    risk_score += url_analysis['risk_score'] * 0.4
        
        # Check for prize/money scams
        money_words = ['won', 'winner', 'prize', 'reward', 'cash', 'free', 'gift', 'lottery', 'claim']
        found_money = [w for w in money_words if w in sms_content.lower()]
        if found_money:
            indicators.append(f'Contains reward/prize language: {", ".join(found_money)}')
            risk_score += 0.3
        
        # Check for verification requests
        verify_words = ['verify', 'confirm', 'validate', 'update', 'expire', 'suspend']
        found_verify = [w for w in verify_words if w in sms_content.lower()]
        if found_verify:
            indicators.append(f'Requests verification/action: {", ".join(found_verify)}')
            risk_score += 0.25
        
        # Check for personal info requests
        info_words = ['ssn', 'social security', 'password', 'pin', 'credit card', 'bank account']
        if any(word in sms_content.lower() for word in info_words):
            indicators.append('Requests sensitive personal information')
            risk_score += 0.4
        
        # Normalize risk score
        risk_score = min(risk_score, 1.0)
        
        # Determine risk level
        if risk_score < 0.2:
            risk_level = 'low'
            recommendation = 'SMS appears relatively safe.'
        elif risk_score < 0.5:
            risk_level = 'medium'
            recommendation = 'SMS shows suspicious indicators. Do not click any links.'
        elif risk_score < 0.8:
            risk_level = 'high'
            recommendation = 'SMS shows multiple smishing indicators. Delete and block sender.'
        else:
            risk_level = 'critical'
            recommendation = 'SMS is highly likely to be a smishing attempt. Delete immediately and report.'
        
        result['risk_score'] = round(risk_score, 3)
        result['risk_level'] = risk_level
        result['indicators'] = indicators
        result['recommendation'] = recommendation
        
        # Add sender to blacklist if critical
        if risk_level == 'critical' and sender:
            self.add_to_blacklist(sender, 'phone_numbers')
        
        return result
    
    def batch_analyze(self, items: List[Dict]) -> List[Dict]:
        """
        Analyze multiple items in batch.
        
        Args:
            items: List of dicts with 'content', 'type', and optional metadata
            
        Returns:
            List of analysis results
        """
        results = []
        for item in items:
            content = item.get('content', '')
            content_type = item.get('type', 'url')
            
            if content_type == 'url':
                result = self.analyze_url(content)
            elif content_type == 'email':
                result = self.analyze_email(
                    content,
                    sender=item.get('sender', ''),
                    subject=item.get('subject', '')
                )
            elif content_type == 'sms':
                result = self.analyze_sms(content, sender=item.get('sender', ''))
            else:
                result = {'error': f'Unknown content type: {content_type}'}
            
            results.append(result)
        
        return results
    
    def save_model(self, path: str):
        """Save the trained model."""
        if not self.is_trained:
            print("Warning: No trained model to save.")
            return
        
        model_data = {
            'model_state': self.model.state_dict() if TORCH_AVAILABLE and self.model else None,
            'scaler': self.scaler,
            'feature_selector': self.feature_selector,
            'blacklist': self.blacklist
        }
        
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load a trained model."""
        try:
            with open(path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.scaler = model_data.get('scaler')
            self.feature_selector = model_data.get('feature_selector')
            self.blacklist = model_data.get('blacklist', self.blacklist)
            self.is_trained = True
            print(f"Model loaded from {path}")
        except Exception as e:
            print(f"Error loading model: {e}")


def print_result(result: Dict, verbose: bool = False):
    """Pretty print analysis result."""
    # Color codes
    colors = {
        'low': '\033[92m',      # Green
        'medium': '\033[93m',   # Yellow
        'high': '\033[91m',     # Red
        'critical': '\033[95m', # Magenta
        'unknown': '\033[94m',  # Blue
        'reset': '\033[0m'
    }
    
    risk_level = result.get('risk_level', 'unknown')
    color = colors.get(risk_level, colors['reset'])
    
    print("\n" + "="*60)
    print(f"  PHISHING DETECTION RESULT")
    print("="*60)
    
    if 'url' in result:
        print(f"  URL: {result['url'][:60]}{'...' if len(result.get('url', '')) > 60 else ''}")
    if 'sender' in result and result['sender']:
        print(f"  Sender: {result['sender']}")
    if 'subject' in result and result['subject']:
        print(f"  Subject: {result['subject'][:50]}{'...' if len(result.get('subject', '')) > 50 else ''}")
    
    print(f"\n  {color}Risk Level: {risk_level.upper()}{colors['reset']}")
    print(f"  Risk Score: {result.get('risk_score', 0):.1%}")
    
    if result.get('blacklisted'):
        print(f"  {colors['critical']}⚠️  BLACKLISTED{colors['reset']}")
    
    if result.get('indicators'):
        print(f"\n  Indicators Found ({len(result['indicators'])}):")
        for indicator in result['indicators']:
            print(f"    • {indicator}")
    
    if result.get('urls_found'):
        print(f"\n  URLs Found ({len(result['urls_found'])}):")
        for url in result['urls_found'][:3]:
            print(f"    • {url[:50]}{'...' if len(url) > 50 else ''}")
    
    print(f"\n  💡 Recommendation:")
    print(f"     {result.get('recommendation', 'No recommendation available.')}")
    
    if verbose and 'features' in result:
        print(f"\n  Technical Features:")
        for key, value in list(result['features'].items())[:10]:
            print(f"    {key}: {value}")
    
    print("="*60 + "\n")


def interactive_mode(detector: PhishingDetector):
    """Run interactive mode for continuous analysis."""
    print("\n" + "="*60)
    print("  PHISHING DETECTOR - Interactive Mode")
    print("="*60)
    print("  Commands:")
    print("    url <url>        - Analyze a URL")
    print("    email            - Analyze an email (multi-line input)")
    print("    sms <message>    - Analyze an SMS")
    print("    blacklist        - View blacklist")
    print("    add <type> <item>- Add to blacklist")
    print("    help             - Show help")
    print("    quit             - Exit")
    print("="*60 + "\n")
    
    while True:
        try:
            user_input = input("detector> ").strip()
            
            if not user_input:
                continue
            
            parts = user_input.split(maxsplit=1)
            command = parts[0].lower()
            arg = parts[1] if len(parts) > 1 else ''
            
            if command in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            elif command == 'url':
                if not arg:
                    arg = input("Enter URL: ").strip()
                result = detector.analyze_url(arg)
                print_result(result)
            
            elif command == 'email':
                print("Enter email (press Enter twice to finish):")
                sender = input("Sender: ").strip()
                subject = input("Subject: ").strip()
                print("Body (press Enter twice to finish):")
                lines = []
                while True:
                    line = input()
                    if line == '':
                        if lines and lines[-1] == '':
                            break
                    lines.append(line)
                body = '\n'.join(lines[:-1] if lines else lines)
                result = detector.analyze_email(body, sender, subject)
                print_result(result)
            
            elif command == 'sms':
                if not arg:
                    arg = input("Enter SMS content: ").strip()
                sender = input("Sender (optional): ").strip()
                result = detector.analyze_sms(arg, sender)
                print_result(result)
            
            elif command == 'blacklist':
                print("\nCurrent Blacklist:")
                for category, items in detector.blacklist.items():
                    if items:
                        print(f"  {category}: {len(items)} items")
                        for item in items[:5]:
                            print(f"    - {item}")
                        if len(items) > 5:
                            print(f"    ... and {len(items) - 5} more")
                print()
            
            elif command == 'add':
                if arg:
                    parts = arg.split(maxsplit=1)
                    if len(parts) == 2:
                        bl_type, item = parts
                        if detector.add_to_blacklist(item, bl_type):
                            print(f"Added to {bl_type} blacklist: {item}")
                        else:
                            print("Failed to add (invalid type or already exists)")
                    else:
                        print("Usage: add <type> <item>")
                        print("Types: urls, domains, emails, phone_numbers")
                else:
                    print("Usage: add <type> <item>")
            
            elif command == 'help':
                print("\nCommands:")
                print("  url <url>         - Analyze a URL for phishing")
                print("  email             - Analyze an email (interactive)")
                print("  sms <message>     - Analyze an SMS message")
                print("  blacklist         - View current blacklist")
                print("  add <type> <item> - Add item to blacklist")
                print("  quit              - Exit the program")
                print()
            
            else:
                # Treat as URL if it looks like one
                if '.' in command or '://' in user_input:
                    result = detector.analyze_url(user_input)
                    print_result(result)
                else:
                    print(f"Unknown command: {command}. Type 'help' for available commands.")
        
        except KeyboardInterrupt:
            print("\nUse 'quit' to exit.")
        except Exception as e:
            print(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(
        description='Phishing Detector - Detect phishing in URLs, emails, and SMS',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --url "http://suspicious-site.com/login"
  %(prog)s --email "Click here to verify your account" --sender "support@fake.com"
  %(prog)s --sms "You've won $1000! Click: bit.ly/abc123"
  %(prog)s --interactive
  %(prog)s --file urls.txt --type url
        """
    )
    
    parser.add_argument('--url', '-u', help='URL to analyze')
    parser.add_argument('--email', '-e', help='Email content to analyze')
    parser.add_argument('--sms', '-s', help='SMS content to analyze')
    parser.add_argument('--sender', help='Sender address/number')
    parser.add_argument('--subject', help='Email subject')
    parser.add_argument('--file', '-f', help='File containing items to analyze (one per line)')
    parser.add_argument('--type', '-t', choices=['url', 'email', 'sms'], default='url',
                       help='Type of content in file')
    parser.add_argument('--interactive', '-i', action='store_true',
                       help='Run in interactive mode')
    parser.add_argument('--json', '-j', action='store_true',
                       help='Output results as JSON')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Show verbose output with features')
    parser.add_argument('--model', '-m', help='Path to trained model')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = PhishingDetector(model_path=args.model)
    
    if args.interactive:
        interactive_mode(detector)
        return
    
    results = []
    
    if args.url:
        result = detector.analyze_url(args.url)
        results.append(result)
    
    if args.email:
        result = detector.analyze_email(args.email, args.sender or '', args.subject or '')
        results.append(result)
    
    if args.sms:
        result = detector.analyze_sms(args.sms, args.sender or '')
        results.append(result)
    
    if args.file:
        with open(args.file, 'r') as f:
            items = [line.strip() for line in f if line.strip()]
        
        for item in items:
            if args.type == 'url':
                result = detector.analyze_url(item)
            elif args.type == 'email':
                result = detector.analyze_email(item)
            elif args.type == 'sms':
                result = detector.analyze_sms(item)
            results.append(result)
    
    # Output results
    if results:
        if args.json:
            print(json.dumps(results, indent=2, default=str))
        else:
            for result in results:
                print_result(result, args.verbose)
    elif not args.interactive:
        parser.print_help()


if __name__ == '__main__':
    main()
