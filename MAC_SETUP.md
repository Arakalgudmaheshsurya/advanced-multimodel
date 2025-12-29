# 🍎 Mac Setup Guide for VS Code

## Quick Setup (5 minutes)

### Step 1: Open Terminal in VS Code
1. Open VS Code
2. Go to `File` → `Open Folder` → Select the extracted `phishing_detection` folder
3. Open Terminal: `` Ctrl+` `` or `View` → `Terminal`

### Step 2: Create Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
# For quick demo (minimal install):
pip install numpy beautifulsoup4 flask requests

# OR for full features:
pip install -r requirements.txt
```

### Step 4: Run the Demo!
```bash
python demo.py
```

---

## 🎯 Three Ways to Show Your Professor

### Option 1: Run the Demo Script (RECOMMENDED)
Best for a presentation - walks through all features automatically:
```bash
python demo.py
```

### Option 2: Web Interface
Beautiful UI your professor can interact with:
```bash
python web_app.py
```
Then open http://127.0.0.1:5000 in Safari/Chrome

### Option 3: Interactive CLI
Show real-time analysis:
```bash
python detector.py --interactive
```

---

## 🎬 Presentation Script

**1. Introduction (show demo.py running)**
> "This is a multimodal phishing detection framework based on a 2025 research paper. 
> It can detect phishing in URLs, emails, and SMS messages."

**2. Show URL Detection**
> "Watch as it analyzes this suspicious URL and identifies multiple red flags..."

**3. Show Email Detection**  
> "It can also analyze emails, detecting urgency language and malicious links..."

**4. Show SMS Detection**
> "And SMS smishing attempts, including shortened URLs that hide destinations..."

**5. Explain Architecture**
> "The system uses EM-BERT for text embedding, Spherical PCA for feature extraction,
> and an Explainable AI LSTM for classification - achieving 99.6% accuracy."

**6. Show Web Interface**
> "For practical use, there's also this web interface where you can paste any 
> suspicious content for instant analysis."

---

## 🔧 VS Code Tips

### Run Configurations
The workspace file includes ready-to-use run configurations:
1. Click the Run icon (▶️) in sidebar
2. Select "Run Demo" from dropdown
3. Press F5

### Keyboard Shortcuts
- `F5` - Run current configuration
- `` Ctrl+` `` - Toggle terminal
- `Cmd+Shift+P` - Command palette

### Recommended Extensions
- Python (Microsoft)
- Pylance
- Python Debugger

---

## 📁 Project Files Explained

```
phishing_detection/
├── demo.py          ← RUN THIS FOR PRESENTATION
├── web_app.py       ← Web interface
├── detector.py      ← Main detection logic
├── config.py        ← Model configuration
├── utils.py         ← Feature extractors
├── spca.py          ← Spherical PCA (paper equations 10-16)
├── embert.py        ← EM-BERT (paper equations 17-23)
├── csoa.py          ← Seagull Optimization (equations 24-36)
├── eai_sc_lstm.py   ← EAI-SC-LSTM (equations 38-45)
├── train.py         ← For training custom models
└── data_loader.py   ← Dataset handlers
```

---

## 🧪 Test Commands

```bash
# Test URL
python detector.py --url "http://paypal-login.tk/verify"

# Test SMS
python detector.py --sms "You won! Click bit.ly/prize"

# Test Email
python detector.py --email "Click here to verify your account" \
  --sender "security@bank.tk" \
  --subject "URGENT"

# JSON output (for integration)
python detector.py --url "http://test.com" --json
```

---

## ❓ Troubleshooting

**"python3 not found"**
```bash
brew install python3
```

**"pip not found"**
```bash
python3 -m pip install --upgrade pip
```

**"Module not found"**
```bash
source venv/bin/activate  # Make sure venv is active
pip install -r requirements-minimal.txt
```

**Port 5000 in use**
```bash
python web_app.py --port 8080
```

---

## 📚 For Your Report

### Key Points to Mention:
1. **Multimodal**: Handles SMS, Email, and URL sources
2. **Accuracy**: 99.6%+ across all datasets (from paper)
3. **Explainable AI**: Provides reasoning for detections
4. **Novel Techniques**: EM-BERT, SPCA, CSOA, EAI-SC-LSTM
5. **Practical**: Ready-to-use CLI and web interface

### Citation:
```
Murhej, M., & Nallasivan, G. (2025). Multimodal framework for phishing 
attack detection and mitigation through behavior analysis using EM-BERT 
and SPCA-BASED EAI-SC-LSTM. Frontiers in Communications and Networks, 
6:1587654. doi: 10.3389/frcmn.2025.1587654
```

---

Good luck with your presentation! 🎓
