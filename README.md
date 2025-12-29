# 🛡️ Phishing Detection Framework

A multimodal phishing detection system based on the research paper **"Multimodal framework for phishing attack detection and mitigation through behavior analysis using EM-BERT and SPCA-BASED EAI-SC-LSTM"** (Murhej & Nallasivan, 2025).

## 🎯 Features

- **Multi-source Detection**: Analyze URLs, emails, and SMS messages
- **Behavior Analysis**: Examine user behavior patterns in URLs
- **Real-time Analysis**: Instant threat assessment
- **Blacklist Management**: Automatic and manual blacklisting
- **Multiple Interfaces**: CLI tool, Web UI, and Python API
- **Explainable AI**: Understand why content is flagged as phishing

## 📋 Requirements

- Python 3.8 or higher
- pip (Python package manager)

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Navigate to the project directory
cd phishing_detection

# Install required packages
pip install -r requirements.txt
```

### 2. Run the Detector

#### Option A: Command Line Interface (Recommended for quick checks)

```bash
# Analyze a URL
python detector.py --url "http://suspicious-site.com/login"

# Analyze an SMS
python detector.py --sms "You won $1000! Click: bit.ly/abc123"

# Analyze an email
python detector.py --email "Click here to verify your account" --sender "support@fake.com" --subject "Urgent: Verify Now"

# Interactive mode (continuous analysis)
python detector.py --interactive
```

#### Option B: Web Interface (Recommended for regular use)

```bash
# Start the web server
python web_app.py

# Open in browser: http://127.0.0.1:5000
```

#### Option C: Python API (For integration)

```python
from detector import PhishingDetector

detector = PhishingDetector()

# Analyze a URL
result = detector.analyze_url("http://suspicious-site.com")
print(f"Risk Level: {result['risk_level']}")
print(f"Risk Score: {result['risk_score']}")

# Analyze an email
result = detector.analyze_email(
    email_content="Click here to verify your account immediately!",
    sender="support@bank-secure.com",
    subject="Urgent: Account Suspended"
)

# Analyze SMS
result = detector.analyze_sms("Free gift! Click: bit.ly/win123")
```

## 📖 Detailed Usage

### Command Line Options

```
usage: detector.py [-h] [--url URL] [--email EMAIL] [--sms SMS]
                   [--sender SENDER] [--subject SUBJECT] [--file FILE]
                   [--type {url,email,sms}] [--interactive] [--json]
                   [--verbose] [--model MODEL]

Options:
  --url, -u          URL to analyze
  --email, -e        Email content to analyze
  --sms, -s          SMS content to analyze
  --sender           Sender address/number
  --subject          Email subject line
  --file, -f         File with items to analyze (one per line)
  --type, -t         Type of content in file (url/email/sms)
  --interactive, -i  Run in interactive mode
  --json, -j         Output as JSON
  --verbose, -v      Show detailed features
  --model, -m        Path to trained model
```

### Interactive Mode Commands

```
detector> url https://example.com     # Analyze a URL
detector> email                        # Analyze email (prompts for input)
detector> sms You won a prize!         # Analyze SMS
detector> blacklist                    # View blacklist
detector> add urls http://bad.com      # Add to blacklist
detector> help                         # Show help
detector> quit                         # Exit
```

### Web API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web interface |
| `/api/analyze/url` | POST | Analyze URL |
| `/api/analyze/email` | POST | Analyze email |
| `/api/analyze/sms` | POST | Analyze SMS |
| `/api/blacklist` | GET | Get blacklist |
| `/api/blacklist` | POST | Add to blacklist |

**Example API call:**
```bash
curl -X POST http://127.0.0.1:5000/api/analyze/url \
  -H "Content-Type: application/json" \
  -d '{"url": "http://suspicious-site.com"}'
```

## 📊 Risk Levels

| Level | Score | Description |
|-------|-------|-------------|
| 🟢 Low | 0-20% | Appears safe |
| 🟡 Medium | 20-50% | Some suspicious indicators |
| 🟠 High | 50-80% | Multiple phishing indicators |
| 🔴 Critical | 80-100% | Highly likely phishing |

## 🔍 What It Detects

### URL Analysis
- IP addresses instead of domains
- Suspicious TLDs (.tk, .xyz, etc.)
- URL shorteners
- Brand impersonation
- Excessive subdomains
- Missing HTTPS
- Suspicious keywords

### Email Analysis
- Urgency language
- Phishing keywords
- Suspicious sender patterns
- Malicious links
- Attachment mentions
- Request for personal info

### SMS Analysis
- URL shorteners
- Prize/reward scams
- Verification requests
- Personal info requests
- Suspicious sender numbers

## 🏗️ Project Structure

```
phishing_detection/
├── detector.py       # Main CLI application
├── web_app.py        # Web interface
├── config.py         # Configuration settings
├── utils.py          # Feature extractors
├── spca.py          # Spherical PCA (feature extraction)
├── embert.py        # EM-BERT (word embedding)
├── csoa.py          # Cauchy SOA (feature selection)
├── eai_sc_lstm.py   # EAI-SC-LSTM (classification)
├── data_loader.py   # Dataset handlers
├── train.py         # Training pipeline
├── requirements.txt # Dependencies
├── blacklist.json   # Stored blacklist
└── README.md        # This file
```

## 🧠 Training Custom Models

To train on your own datasets:

```bash
# Train on all default datasets
python train.py --dataset all --epochs 100

# Train on specific dataset
python train.py --dataset sms --epochs 50 --batch-size 64

# Save trained model
python train.py --dataset url --save-path ./my_model.pkl
```

## 📚 Technical Details

This implementation is based on the academic paper and includes:

- **EM-BERT**: Entropy MacQueen-based BERT for word embedding
- **SPCA**: Spherical Principal Component Analysis for feature extraction
- **CSOA**: Cauchy-based Seagull Optimization Algorithm for feature selection
- **EAI-SC-LSTM**: Explainable AI SERF CoLU LSTM for classification

### Performance (from paper)
- SSC Dataset: 99.627% accuracy
- PEC Dataset: 99.645% accuracy
- WPD Dataset: 99.541% accuracy

## ⚠️ Limitations

- Real-time HTML fetching may be slow for some URLs
- Requires internet connection for full URL analysis
- Not a replacement for comprehensive security software
- Detection is heuristic-based when model is not trained

## 🤝 Contributing

Feel free to submit issues and enhancement requests!

## 📄 License

This project is for educational and research purposes.

## 📚 References

Murhej, M., & Nallasivan, G. (2025). Multimodal framework for phishing attack detection and mitigation through behavior analysis using EM-BERT and SPCA-BASED EAI-SC-LSTM. *Frontiers in Communications and Networks*, 6:1587654.

## 💡 Tips for Best Results

1. **Always verify**: Even "low risk" results should be treated with caution
2. **Check the indicators**: Review the specific warnings provided
3. **Update blacklist**: Add known threats to improve future detection
4. **Use multiple sources**: Cross-reference suspicious content
5. **Stay updated**: Phishing techniques evolve constantly
