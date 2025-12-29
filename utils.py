"""
Utility functions for phishing detection
Includes URL parsing, text analysis, and feature extraction helpers
"""

import re
import numpy as np
from urllib.parse import urlparse, parse_qs
from typing import Dict, List, Tuple, Optional, Any
import string

# Try to import optional dependencies
try:
    import tldextract
    HAS_TLDEXTRACT = True
except ImportError:
    HAS_TLDEXTRACT = False

try:
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False


class URLFeatureExtractor:
    """Extract features from URLs for phishing detection"""
    
    # Suspicious patterns commonly found in phishing URLs
    SUSPICIOUS_KEYWORDS = [
        'login', 'signin', 'verify', 'account', 'update', 'secure',
        'banking', 'confirm', 'password', 'credential', 'suspend',
        'alert', 'notification', 'validate', 'authenticate'
    ]
    
    SUSPICIOUS_TLD = [
        '.tk', '.ml', '.ga', '.cf', '.gq', '.xyz', '.top', '.work',
        '.click', '.link', '.info', '.online', '.site'
    ]
    
    @staticmethod
    def extract_url_features(url: str) -> Dict[str, Any]:
        """
        Extract comprehensive features from a URL
        
        Args:
            url: The URL to analyze
            
        Returns:
            Dictionary of extracted features
        """
        features = {}
        
        # Parse URL
        try:
            parsed = urlparse(url)
        except:
            return URLFeatureExtractor._get_default_features()
        
        # Basic length features
        features['length_url'] = len(url)
        features['length_hostname'] = len(parsed.hostname or '')
        features['length_path'] = len(parsed.path)
        
        # Protocol features
        features['has_https'] = 1 if parsed.scheme == 'https' else 0
        features['has_http'] = 1 if parsed.scheme == 'http' else 0
        
        # IP address detection
        features['has_ip'] = URLFeatureExtractor._has_ip_address(url)
        
        # Port detection
        features['has_port'] = 1 if parsed.port else 0
        features['port_number'] = parsed.port or 0
        
        # Character-based features
        features['nb_dots'] = url.count('.')
        features['nb_hyphens'] = url.count('-')
        features['nb_underscores'] = url.count('_')
        features['nb_slashes'] = url.count('/')
        features['nb_questionmarks'] = url.count('?')
        features['nb_equals'] = url.count('=')
        features['nb_at'] = url.count('@')
        features['nb_ampersand'] = url.count('&')
        features['nb_percent'] = url.count('%')
        
        # Special character ratio
        special_chars = sum(1 for c in url if c in '!#$%^&*()+=[]{}|;:,<>?')
        features['special_char_ratio'] = special_chars / len(url) if url else 0
        
        # Digit ratio
        digit_count = sum(1 for c in url if c.isdigit())
        features['digit_ratio'] = digit_count / len(url) if url else 0
        
        # Letter ratio
        letter_count = sum(1 for c in url if c.isalpha())
        features['letter_ratio'] = letter_count / len(url) if url else 0
        
        # Subdomain features
        if HAS_TLDEXTRACT:
            try:
                ext = tldextract.extract(url)
                features['subdomain_length'] = len(ext.subdomain)
                features['domain_length'] = len(ext.domain)
                features['suffix_length'] = len(ext.suffix)
                features['nb_subdomains'] = ext.subdomain.count('.') + 1 if ext.subdomain else 0
            except:
                features['subdomain_length'] = 0
                features['domain_length'] = 0
                features['suffix_length'] = 0
                features['nb_subdomains'] = 0
        else:
            # Fallback without tldextract
            hostname = parsed.hostname or ''
            parts = hostname.split('.')
            features['subdomain_length'] = len('.'.join(parts[:-2])) if len(parts) > 2 else 0
            features['domain_length'] = len(parts[-2]) if len(parts) >= 2 else len(hostname)
            features['suffix_length'] = len(parts[-1]) if parts else 0
            features['nb_subdomains'] = max(0, len(parts) - 2)
        
        # Suspicious patterns
        url_lower = url.lower()
        features['has_suspicious_keywords'] = sum(
            1 for kw in URLFeatureExtractor.SUSPICIOUS_KEYWORDS if kw in url_lower
        )
        
        # Suspicious TLD
        features['has_suspicious_tld'] = int(
            any(url_lower.endswith(tld) for tld in URLFeatureExtractor.SUSPICIOUS_TLD)
        )
        
        # Path depth
        features['path_depth'] = parsed.path.count('/') - 1 if parsed.path else 0
        
        # Query parameters
        query_params = parse_qs(parsed.query)
        features['nb_params'] = len(query_params)
        features['query_length'] = len(parsed.query)
        
        # Fragment
        features['has_fragment'] = 1 if parsed.fragment else 0
        features['fragment_length'] = len(parsed.fragment)
        
        # Double slash (excluding protocol)
        path_and_query = url.split('://')[-1] if '://' in url else url
        features['has_double_slash'] = 1 if '//' in path_and_query else 0
        
        # URL shortening services
        shortening_services = ['bit.ly', 'tinyurl', 'goo.gl', 't.co', 'ow.ly', 'is.gd']
        features['is_shortened'] = int(
            any(svc in url_lower for svc in shortening_services)
        )
        
        return features
    
    @staticmethod
    def _has_ip_address(url: str) -> int:
        """Check if URL contains an IP address"""
        # IPv4 pattern
        ipv4_pattern = r'\b(?:\d{1,3}\.){3}\d{1,3}\b'
        # IPv6 pattern (simplified)
        ipv6_pattern = r'\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b'
        
        if re.search(ipv4_pattern, url) or re.search(ipv6_pattern, url):
            return 1
        return 0
    
    @staticmethod
    def _get_default_features() -> Dict[str, Any]:
        """Return default features when URL parsing fails"""
        return {
            'length_url': 0, 'length_hostname': 0, 'length_path': 0,
            'has_https': 0, 'has_http': 0, 'has_ip': 0, 'has_port': 0,
            'port_number': 0, 'nb_dots': 0, 'nb_hyphens': 0,
            'nb_underscores': 0, 'nb_slashes': 0, 'nb_questionmarks': 0,
            'nb_equals': 0, 'nb_at': 0, 'nb_ampersand': 0, 'nb_percent': 0,
            'special_char_ratio': 0, 'digit_ratio': 0, 'letter_ratio': 0,
            'subdomain_length': 0, 'domain_length': 0, 'suffix_length': 0,
            'nb_subdomains': 0, 'has_suspicious_keywords': 0,
            'has_suspicious_tld': 0, 'path_depth': 0, 'nb_params': 0,
            'query_length': 0, 'has_fragment': 0, 'fragment_length': 0,
            'has_double_slash': 0, 'is_shortened': 0
        }


class TextFeatureExtractor:
    """Extract features from text content (SMS, Email)"""
    
    PHISHING_INDICATORS = [
        'urgent', 'immediately', 'verify', 'suspend', 'unauthorized',
        'click here', 'act now', 'limited time', 'winner', 'congratulations',
        'account', 'password', 'security', 'update required', 'confirm',
        'expire', 'locked', 'unusual activity', 'fraud', 'alert'
    ]
    
    @staticmethod
    def extract_text_features(text: str) -> Dict[str, Any]:
        """
        Extract features from text content
        
        Args:
            text: The text to analyze
            
        Returns:
            Dictionary of extracted features
        """
        features = {}
        
        if not text:
            return TextFeatureExtractor._get_default_features()
        
        text_lower = text.lower()
        
        # Basic length features
        features['text_length'] = len(text)
        features['word_count'] = len(text.split())
        features['char_count'] = len(text.replace(' ', ''))
        
        # Sentence count
        sentences = re.split(r'[.!?]+', text)
        features['sentence_count'] = len([s for s in sentences if s.strip()])
        
        # Average word length
        words = text.split()
        features['avg_word_length'] = np.mean([len(w) for w in words]) if words else 0
        
        # Uppercase ratio
        upper_count = sum(1 for c in text if c.isupper())
        features['uppercase_ratio'] = upper_count / len(text) if text else 0
        
        # Digit ratio
        digit_count = sum(1 for c in text if c.isdigit())
        features['digit_ratio'] = digit_count / len(text) if text else 0
        
        # Special character ratio
        special_count = sum(1 for c in text if c in string.punctuation)
        features['special_char_ratio'] = special_count / len(text) if text else 0
        
        # URL count
        url_pattern = r'https?://\S+|www\.\S+'
        urls = re.findall(url_pattern, text)
        features['url_count'] = len(urls)
        
        # Email count
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, text)
        features['email_count'] = len(emails)
        
        # Phone number detection
        phone_pattern = r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b|\+\d{1,3}[-.]?\d{3,}'
        phones = re.findall(phone_pattern, text)
        features['phone_count'] = len(phones)
        
        # Currency symbols
        currency_pattern = r'[$€£¥₹]|\d+\s*(?:dollar|euro|pound|usd|gbp)'
        currencies = re.findall(currency_pattern, text_lower)
        features['currency_mentions'] = len(currencies)
        
        # Phishing indicator count
        features['phishing_indicator_count'] = sum(
            1 for indicator in TextFeatureExtractor.PHISHING_INDICATORS
            if indicator in text_lower
        )
        
        # Urgency words
        urgency_words = ['urgent', 'immediately', 'now', 'asap', 'hurry', 'quick']
        features['urgency_count'] = sum(
            1 for word in urgency_words if word in text_lower
        )
        
        # Action words
        action_words = ['click', 'call', 'reply', 'download', 'open', 'visit']
        features['action_word_count'] = sum(
            1 for word in action_words if word in text_lower
        )
        
        # Question marks and exclamation
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        
        # HTML tag detection (for emails)
        html_pattern = r'<[^>]+>'
        html_tags = re.findall(html_pattern, text)
        features['html_tag_count'] = len(html_tags)
        
        return features
    
    @staticmethod
    def _get_default_features() -> Dict[str, Any]:
        """Return default features for empty text"""
        return {
            'text_length': 0, 'word_count': 0, 'char_count': 0,
            'sentence_count': 0, 'avg_word_length': 0, 'uppercase_ratio': 0,
            'digit_ratio': 0, 'special_char_ratio': 0, 'url_count': 0,
            'email_count': 0, 'phone_count': 0, 'currency_mentions': 0,
            'phishing_indicator_count': 0, 'urgency_count': 0,
            'action_word_count': 0, 'exclamation_count': 0,
            'question_count': 0, 'html_tag_count': 0
        }


class HTMLFeatureExtractor:
    """Extract features from HTML content"""
    
    @staticmethod
    def extract_html_features(html_content: str) -> Dict[str, Any]:
        """
        Extract features from HTML content
        
        Args:
            html_content: Raw HTML string
            
        Returns:
            Dictionary of extracted features
        """
        features = {}
        
        if not html_content or not HAS_BS4:
            return HTMLFeatureExtractor._get_default_features()
        
        try:
            soup = BeautifulSoup(html_content, 'html.parser')
        except:
            return HTMLFeatureExtractor._get_default_features()
        
        # Link features
        all_links = soup.find_all('a', href=True)
        features['total_links'] = len(all_links)
        
        # External vs internal links
        external_links = 0
        null_links = 0
        for link in all_links:
            href = link.get('href', '')
            if href.startswith('http'):
                external_links += 1
            elif href in ['#', '', 'javascript:void(0)']:
                null_links += 1
        
        features['external_links'] = external_links
        features['null_links'] = null_links
        features['internal_links'] = len(all_links) - external_links - null_links
        
        # Form features
        forms = soup.find_all('form')
        features['form_count'] = len(forms)
        
        # Input fields
        inputs = soup.find_all('input')
        features['input_count'] = len(inputs)
        
        # Password fields
        password_inputs = soup.find_all('input', {'type': 'password'})
        features['password_field_count'] = len(password_inputs)
        
        # Hidden fields
        hidden_inputs = soup.find_all('input', {'type': 'hidden'})
        features['hidden_field_count'] = len(hidden_inputs)
        
        # iframes
        iframes = soup.find_all('iframe')
        features['iframe_count'] = len(iframes)
        
        # Script tags
        scripts = soup.find_all('script')
        features['script_count'] = len(scripts)
        
        # External scripts
        external_scripts = sum(1 for s in scripts if s.get('src'))
        features['external_script_count'] = external_scripts
        
        # Images
        images = soup.find_all('img')
        features['image_count'] = len(images)
        
        # Meta tags
        meta_tags = soup.find_all('meta')
        features['meta_tag_count'] = len(meta_tags)
        
        # Title
        title = soup.find('title')
        features['has_title'] = 1 if title else 0
        features['title_length'] = len(title.get_text()) if title else 0
        
        # Favicon
        favicon = soup.find('link', rel='icon') or soup.find('link', rel='shortcut icon')
        features['has_favicon'] = 1 if favicon else 0
        
        # CSS links
        css_links = soup.find_all('link', rel='stylesheet')
        features['css_link_count'] = len(css_links)
        
        return features
    
    @staticmethod
    def _get_default_features() -> Dict[str, Any]:
        """Return default features when HTML parsing fails"""
        return {
            'total_links': 0, 'external_links': 0, 'null_links': 0,
            'internal_links': 0, 'form_count': 0, 'input_count': 0,
            'password_field_count': 0, 'hidden_field_count': 0,
            'iframe_count': 0, 'script_count': 0, 'external_script_count': 0,
            'image_count': 0, 'meta_tag_count': 0, 'has_title': 0,
            'title_length': 0, 'has_favicon': 0, 'css_link_count': 0
        }


class JavaScriptFeatureExtractor:
    """Extract features from JavaScript code"""
    
    SUSPICIOUS_JS_PATTERNS = [
        'eval(', 'document.write(', 'unescape(', 'escape(',
        'fromCharCode', 'atob(', 'btoa(', 'setTimeout(',
        'setInterval(', 'XMLHttpRequest', 'fetch('
    ]
    
    @staticmethod
    def extract_js_features(js_code: str) -> Dict[str, Any]:
        """
        Extract features from JavaScript code
        
        Args:
            js_code: JavaScript code string
            
        Returns:
            Dictionary of extracted features
        """
        features = {}
        
        if not js_code:
            return JavaScriptFeatureExtractor._get_default_features()
        
        # Basic features
        features['js_length'] = len(js_code)
        features['js_lines'] = js_code.count('\n') + 1
        
        # String count
        single_strings = re.findall(r"'[^']*'", js_code)
        double_strings = re.findall(r'"[^"]*"', js_code)
        features['js_string_count'] = len(single_strings) + len(double_strings)
        
        # Average string length
        all_strings = single_strings + double_strings
        if all_strings:
            features['avg_string_length'] = np.mean([len(s) for s in all_strings])
        else:
            features['avg_string_length'] = 0
        
        # Word count
        words = re.findall(r'\b[a-zA-Z_]\w*\b', js_code)
        features['js_word_count'] = len(words)
        
        # Comment count
        single_comments = re.findall(r'//.*', js_code)
        multi_comments = re.findall(r'/\*.*?\*/', js_code, re.DOTALL)
        features['js_comment_count'] = len(single_comments) + len(multi_comments)
        
        # Unicode usage
        unicode_pattern = r'\\u[0-9a-fA-F]{4}'
        features['unicode_count'] = len(re.findall(unicode_pattern, js_code))
        
        # Hex/Octal numbers
        hex_pattern = r'0x[0-9a-fA-F]+'
        octal_pattern = r'\\[0-7]{1,3}'
        features['hex_octal_count'] = (
            len(re.findall(hex_pattern, js_code)) +
            len(re.findall(octal_pattern, js_code))
        )
        
        # Function count
        function_pattern = r'\bfunction\s*\w*\s*\('
        features['function_count'] = len(re.findall(function_pattern, js_code))
        
        # Variable declarations
        var_pattern = r'\b(?:var|let|const)\s+\w+'
        features['variable_count'] = len(re.findall(var_pattern, js_code))
        
        # Suspicious patterns
        features['suspicious_pattern_count'] = sum(
            1 for pattern in JavaScriptFeatureExtractor.SUSPICIOUS_JS_PATTERNS
            if pattern.lower() in js_code.lower()
        )
        
        # DOM manipulation
        dom_methods = ['getElementById', 'getElementsByClassName', 'querySelector',
                       'innerHTML', 'outerHTML', 'appendChild', 'removeChild']
        features['dom_manipulation_count'] = sum(
            1 for method in dom_methods if method in js_code
        )
        
        # Event handlers
        event_pattern = r'\bon\w+\s*='
        features['event_handler_count'] = len(re.findall(event_pattern, js_code))
        
        # Obfuscation indicators
        long_strings = [s for s in all_strings if len(s) > 100]
        features['long_string_count'] = len(long_strings)
        
        # Entropy (measure of randomness/obfuscation)
        features['entropy'] = JavaScriptFeatureExtractor._calculate_entropy(js_code)
        
        return features
    
    @staticmethod
    def _calculate_entropy(text: str) -> float:
        """Calculate Shannon entropy of text"""
        if not text:
            return 0.0
        
        # Count character frequencies
        freq = {}
        for char in text:
            freq[char] = freq.get(char, 0) + 1
        
        # Calculate entropy
        entropy = 0.0
        length = len(text)
        for count in freq.values():
            p = count / length
            entropy -= p * np.log2(p)
        
        return entropy
    
    @staticmethod
    def _get_default_features() -> Dict[str, Any]:
        """Return default features for empty JavaScript"""
        return {
            'js_length': 0, 'js_lines': 0, 'js_string_count': 0,
            'avg_string_length': 0, 'js_word_count': 0, 'js_comment_count': 0,
            'unicode_count': 0, 'hex_octal_count': 0, 'function_count': 0,
            'variable_count': 0, 'suspicious_pattern_count': 0,
            'dom_manipulation_count': 0, 'event_handler_count': 0,
            'long_string_count': 0, 'entropy': 0
        }


def combine_features(*feature_dicts) -> np.ndarray:
    """
    Combine multiple feature dictionaries into a single feature vector
    
    Args:
        *feature_dicts: Variable number of feature dictionaries
        
    Returns:
        NumPy array of combined features
    """
    combined = []
    for fd in feature_dicts:
        if fd:
            combined.extend(list(fd.values()))
    return np.array(combined, dtype=np.float32)


def normalize_features(features: np.ndarray, method: str = 'minmax') -> np.ndarray:
    """
    Normalize feature values
    
    Args:
        features: Feature array
        method: 'minmax' or 'zscore'
        
    Returns:
        Normalized feature array
    """
    if method == 'minmax':
        min_val = features.min(axis=0)
        max_val = features.max(axis=0)
        range_val = max_val - min_val
        range_val[range_val == 0] = 1  # Avoid division by zero
        return (features - min_val) / range_val
    elif method == 'zscore':
        mean_val = features.mean(axis=0)
        std_val = features.std(axis=0)
        std_val[std_val == 0] = 1  # Avoid division by zero
        return (features - mean_val) / std_val
    else:
        return features
