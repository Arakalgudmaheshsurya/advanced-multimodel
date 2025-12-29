#!/usr/bin/env python3
"""
PHISHING DETECTION FRAMEWORK DEMO
Based on EM-BERT and SPCA-BASED EAI-SC-LSTM Research Paper
"""

import sys
import os
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detector import PhishingDetector

# ANSI Colors
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BOLD = '\033[1m'
    END = '\033[0m'

def print_header():
    print(f"""
{Colors.CYAN}{'='*74}
  
   🛡️  MULTIMODAL PHISHING DETECTION FRAMEWORK
  
   Based on EM-BERT and SPCA-BASED EAI-SC-LSTM Research Paper
   Frontiers in Communications and Networks, July 2025
  
{'='*74}{Colors.END}
""")

def print_section(title):
    print(f"\n{Colors.BLUE}{'─'*70}")
    print(f"  {Colors.BOLD}{title}{Colors.END}")
    print(f"{Colors.BLUE}{'─'*70}{Colors.END}\n")

def print_result_box(result):
    risk_level = result.get('risk_level', 'unknown')
    risk_score = result.get('risk_score', 0)
    
    colors = {'low': Colors.GREEN, 'medium': Colors.YELLOW, 
              'high': Colors.RED, 'critical': Colors.RED + Colors.BOLD}
    emojis = {'low': '✅', 'medium': '⚠️', 'high': '🚨', 'critical': '🔴'}
    
    color = colors.get(risk_level, Colors.CYAN)
    emoji = emojis.get(risk_level, '❓')
    
    print(f"  {color}┌{'─'*66}┐{Colors.END}")
    print(f"  {color}│{Colors.END}  {emoji} Risk Level: {color}{risk_level.upper():12}{Colors.END} Risk Score: {color}{risk_score:6.1%}{Colors.END}          {color}│{Colors.END}")
    print(f"  {color}└{'─'*66}┘{Colors.END}")
    
    if result.get('indicators'):
        print(f"\n  {Colors.YELLOW}Threat Indicators:{Colors.END}")
        for indicator in result['indicators']:
            print(f"    • {indicator}")
    
    print(f"\n  {Colors.CYAN}💡 {result.get('recommendation', '')}{Colors.END}")

def pause(msg="Press Enter to continue..."):
    input(f"\n  {Colors.BLUE}[{msg}]{Colors.END}")

def run_demo():
    print_header()
    print(f"  {Colors.CYAN}Date:{Colors.END} {datetime.now().strftime('%B %d, %Y')}")
    pause("Press Enter to start the demonstration...")
    
    # Initialize
    print_section("1. SYSTEM INITIALIZATION")
    print("  Loading Phishing Detection Framework...")
    print("    ├── URL Feature Extractor (35+ features)")
    print("    ├── Text Feature Extractor (18+ features)")  
    print("    ├── HTML Feature Extractor (18+ features)")
    print("    └── JavaScript Feature Extractor (15+ features)")
    
    detector = PhishingDetector()
    print(f"\n  {Colors.GREEN}✓ System ready{Colors.END}")
    pause()
    
    # URL Tests
    print_section("2. URL PHISHING DETECTION")
    
    urls = [
        ('https://www.google.com', 'Legitimate URL'),
        ('http://paypal-secure-login.tk/verify.php', 'Suspicious URL'),
        ('http://192.168.1.1:8080/bank-login@confirm.xyz/verify', 'Critical Threat')
    ]
    
    for url, desc in urls:
        print(f"  {Colors.BOLD}{desc}:{Colors.END} {url[:55]}...")
        result = detector.analyze_url(url)
        print_result_box(result)
        pause()
    
    # Email Test
    print_section("3. EMAIL PHISHING DETECTION")
    
    email_body = """Dear Customer,
Your account has been suspended due to suspicious activity.
Click here to verify: http://bank-secure.tk/verify?id=123
Act within 24 hours or your account will be closed.
Security Team"""
    
    print(f"  {Colors.BOLD}Analyzing suspicious email...{Colors.END}")
    print(f"  {Colors.CYAN}From:{Colors.END} security@bank-alerts.com")
    print(f"  {Colors.CYAN}Subject:{Colors.END} URGENT: Account Suspended")
    
    result = detector.analyze_email(email_body, "security@bank-alerts.com", "URGENT: Account Suspended")
    print_result_box(result)
    pause()
    
    # SMS Tests
    print_section("4. SMS SMISHING DETECTION")
    
    sms_tests = [
        ("CONGRATULATIONS! You won $10,000! Claim: bit.ly/win123", "Prize Scam"),
        ("Your Netflix expired. Update: netflix-billing.tk/pay", "Subscription Scam")
    ]
    
    for sms, desc in sms_tests:
        print(f"  {Colors.BOLD}{desc}:{Colors.END}")
        print(f"  {Colors.CYAN}Message:{Colors.END} {sms}")
        result = detector.analyze_sms(sms)
        print_result_box(result)
        pause()
    
    # Architecture
    print_section("5. TECHNICAL ARCHITECTURE")
    print("""
  Framework Pipeline:
  
  INPUT DATA ──► FEATURE EXTRACTION ──► EM-BERT ──► SPCA ──► CSOA ──► EAI-SC-LSTM
  (SMS/Email/URL)  (86+ features)     (embedding) (dim red) (select)  (classify)
  
  Key Innovations:
  • EM-BERT: Entropy-based weight initialization
  • SPCA: Preserves geometric relationships  
  • CSOA: Cauchy distribution prevents premature convergence
  • EAI-SC-LSTM: SERF CoLU activation + Explainable AI
""")
    pause()
    
    # Results
    print_section("6. RESEARCH RESULTS")
    print(f"""
  {Colors.BOLD}Detection Accuracy:{Colors.END}
  
  Dataset          Accuracy    Precision   F-Measure
  ─────────────────────────────────────────────────
  SSC (SMS)        99.627%     99.895%     99.562%
  PEC (Email)      99.645%     99.652%       -
  WPD (URL)        99.541%       -           -
  
  {Colors.GREEN}✓ Outperforms RF, LSTM-CNN, and other methods{Colors.END}
""")
    
    print(f"\n{Colors.CYAN}{'='*70}")
    print(f"              DEMO COMPLETE - Thank You!")
    print(f"{'='*70}{Colors.END}\n")
    
    if input("  Try interactive mode? (y/n): ").lower() == 'y':
        from detector import interactive_mode
        interactive_mode(detector)

if __name__ == '__main__':
    try:
        run_demo()
    except KeyboardInterrupt:
        print(f"\n  {Colors.YELLOW}Demo ended.{Colors.END}\n")
