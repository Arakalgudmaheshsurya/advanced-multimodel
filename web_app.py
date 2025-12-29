#!/usr/bin/env python3
"""
Phishing Detector Web Interface
Simple Flask-based web UI for phishing detection.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, render_template_string, request, jsonify
from detector import PhishingDetector

app = Flask(__name__)
detector = PhishingDetector()

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Phishing Detector</title>
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            min-height: 100vh;
            color: #fff;
            padding: 20px;
        }
        .container {
            max-width: 900px;
            margin: 0 auto;
        }
        header {
            text-align: center;
            padding: 40px 0;
        }
        header h1 {
            font-size: 2.5rem;
            margin-bottom: 10px;
            background: linear-gradient(90deg, #00d4ff, #7b2ff7);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        header p {
            color: #888;
            font-size: 1.1rem;
        }
        .tabs {
            display: flex;
            gap: 10px;
            margin-bottom: 20px;
            flex-wrap: wrap;
        }
        .tab {
            padding: 12px 24px;
            background: rgba(255,255,255,0.1);
            border: none;
            border-radius: 8px;
            color: #fff;
            cursor: pointer;
            transition: all 0.3s;
            font-size: 1rem;
        }
        .tab:hover {
            background: rgba(255,255,255,0.2);
        }
        .tab.active {
            background: linear-gradient(90deg, #00d4ff, #7b2ff7);
        }
        .input-section {
            background: rgba(255,255,255,0.05);
            border-radius: 16px;
            padding: 30px;
            margin-bottom: 20px;
        }
        .form-group {
            margin-bottom: 20px;
        }
        .form-group label {
            display: block;
            margin-bottom: 8px;
            color: #aaa;
            font-size: 0.9rem;
        }
        .form-group input, .form-group textarea {
            width: 100%;
            padding: 14px;
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 8px;
            background: rgba(0,0,0,0.3);
            color: #fff;
            font-size: 1rem;
            transition: border-color 0.3s;
        }
        .form-group input:focus, .form-group textarea:focus {
            outline: none;
            border-color: #00d4ff;
        }
        .form-group textarea {
            min-height: 120px;
            resize: vertical;
        }
        .analyze-btn {
            width: 100%;
            padding: 16px;
            background: linear-gradient(90deg, #00d4ff, #7b2ff7);
            border: none;
            border-radius: 8px;
            color: #fff;
            font-size: 1.1rem;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.3s, box-shadow 0.3s;
        }
        .analyze-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 30px rgba(0, 212, 255, 0.3);
        }
        .analyze-btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }
        .result-section {
            display: none;
            background: rgba(255,255,255,0.05);
            border-radius: 16px;
            padding: 30px;
            animation: fadeIn 0.5s;
        }
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .result-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 20px;
            flex-wrap: wrap;
            gap: 10px;
        }
        .risk-badge {
            padding: 10px 20px;
            border-radius: 20px;
            font-weight: 600;
            text-transform: uppercase;
            font-size: 0.9rem;
        }
        .risk-low { background: #00c853; color: #fff; }
        .risk-medium { background: #ffc107; color: #000; }
        .risk-high { background: #ff5722; color: #fff; }
        .risk-critical { background: #d50000; color: #fff; animation: pulse 1s infinite; }
        @keyframes pulse {
            0%, 100% { transform: scale(1); }
            50% { transform: scale(1.05); }
        }
        .risk-score {
            font-size: 2rem;
            font-weight: 700;
        }
        .indicators {
            margin: 20px 0;
        }
        .indicators h3 {
            margin-bottom: 15px;
            color: #aaa;
            font-size: 0.9rem;
            text-transform: uppercase;
        }
        .indicator {
            display: flex;
            align-items: flex-start;
            gap: 10px;
            padding: 12px;
            background: rgba(255,255,255,0.05);
            border-radius: 8px;
            margin-bottom: 10px;
        }
        .indicator-icon {
            color: #ff5722;
            font-size: 1.2rem;
        }
        .recommendation {
            background: rgba(0, 212, 255, 0.1);
            border-left: 4px solid #00d4ff;
            padding: 20px;
            border-radius: 0 8px 8px 0;
            margin-top: 20px;
        }
        .recommendation h3 {
            color: #00d4ff;
            margin-bottom: 10px;
        }
        .urls-found {
            margin-top: 20px;
        }
        .urls-found h3 {
            margin-bottom: 10px;
            color: #aaa;
            font-size: 0.9rem;
        }
        .url-item {
            padding: 10px;
            background: rgba(0,0,0,0.3);
            border-radius: 6px;
            margin-bottom: 8px;
            word-break: break-all;
            font-family: monospace;
            font-size: 0.85rem;
        }
        .hidden {
            display: none !important;
        }
        .loading {
            text-align: center;
            padding: 40px;
        }
        .spinner {
            width: 40px;
            height: 40px;
            border: 3px solid rgba(255,255,255,0.1);
            border-top-color: #00d4ff;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto 20px;
        }
        @keyframes spin {
            to { transform: rotate(360deg); }
        }
        footer {
            text-align: center;
            padding: 40px 0;
            color: #666;
            font-size: 0.9rem;
        }
        footer a {
            color: #00d4ff;
            text-decoration: none;
        }
        @media (max-width: 600px) {
            header h1 { font-size: 1.8rem; }
            .tabs { flex-direction: column; }
            .tab { width: 100%; text-align: center; }
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🛡️ Phishing Detector</h1>
            <p>Analyze URLs, emails, and SMS messages for phishing threats</p>
        </header>

        <div class="tabs">
            <button class="tab active" onclick="switchTab('url')">🔗 URL</button>
            <button class="tab" onclick="switchTab('email')">📧 Email</button>
            <button class="tab" onclick="switchTab('sms')">💬 SMS</button>
        </div>

        <div class="input-section">
            <!-- URL Form -->
            <div id="url-form">
                <div class="form-group">
                    <label for="url-input">Enter URL to analyze</label>
                    <input type="text" id="url-input" placeholder="https://example.com/login">
                </div>
                <button class="analyze-btn" onclick="analyzeURL()">🔍 Analyze URL</button>
            </div>

            <!-- Email Form -->
            <div id="email-form" class="hidden">
                <div class="form-group">
                    <label for="email-sender">Sender Email</label>
                    <input type="text" id="email-sender" placeholder="sender@example.com">
                </div>
                <div class="form-group">
                    <label for="email-subject">Subject</label>
                    <input type="text" id="email-subject" placeholder="Email subject">
                </div>
                <div class="form-group">
                    <label for="email-body">Email Body</label>
                    <textarea id="email-body" placeholder="Paste email content here..."></textarea>
                </div>
                <button class="analyze-btn" onclick="analyzeEmail()">🔍 Analyze Email</button>
            </div>

            <!-- SMS Form -->
            <div id="sms-form" class="hidden">
                <div class="form-group">
                    <label for="sms-sender">Sender Number (optional)</label>
                    <input type="text" id="sms-sender" placeholder="+1234567890">
                </div>
                <div class="form-group">
                    <label for="sms-content">SMS Content</label>
                    <textarea id="sms-content" placeholder="Paste SMS message here..."></textarea>
                </div>
                <button class="analyze-btn" onclick="analyzeSMS()">🔍 Analyze SMS</button>
            </div>
        </div>

        <div id="loading" class="hidden">
            <div class="loading">
                <div class="spinner"></div>
                <p>Analyzing for threats...</p>
            </div>
        </div>

        <div id="result-section" class="result-section">
            <div class="result-header">
                <div class="risk-score" id="risk-score">0%</div>
                <div class="risk-badge" id="risk-badge">Unknown</div>
            </div>
            
            <div class="indicators" id="indicators">
                <h3>⚠️ Threat Indicators</h3>
                <div id="indicator-list"></div>
            </div>

            <div class="urls-found hidden" id="urls-found">
                <h3>🔗 URLs Found</h3>
                <div id="url-list"></div>
            </div>

            <div class="recommendation">
                <h3>💡 Recommendation</h3>
                <p id="recommendation-text"></p>
            </div>
        </div>

        <footer>
            <p>Powered by <a href="#">EAI-SC-LSTM Phishing Detection Framework</a></p>
            <p>Based on EM-BERT and SPCA-BASED EAI-SC-LSTM Research</p>
        </footer>
    </div>

    <script>
        function switchTab(tab) {
            // Update tab buttons
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            event.target.classList.add('active');
            
            // Show/hide forms
            document.getElementById('url-form').classList.add('hidden');
            document.getElementById('email-form').classList.add('hidden');
            document.getElementById('sms-form').classList.add('hidden');
            document.getElementById(tab + '-form').classList.remove('hidden');
            
            // Hide results
            document.getElementById('result-section').style.display = 'none';
        }

        function showLoading() {
            document.getElementById('loading').classList.remove('hidden');
            document.getElementById('result-section').style.display = 'none';
        }

        function hideLoading() {
            document.getElementById('loading').classList.add('hidden');
        }

        function displayResult(data) {
            hideLoading();
            const resultSection = document.getElementById('result-section');
            
            // Risk score
            const score = Math.round(data.risk_score * 100);
            document.getElementById('risk-score').textContent = score + '%';
            
            // Risk badge
            const badge = document.getElementById('risk-badge');
            badge.textContent = data.risk_level.toUpperCase();
            badge.className = 'risk-badge risk-' + data.risk_level;
            
            // Indicators
            const indicatorList = document.getElementById('indicator-list');
            indicatorList.innerHTML = '';
            if (data.indicators && data.indicators.length > 0) {
                data.indicators.forEach(ind => {
                    indicatorList.innerHTML += `
                        <div class="indicator">
                            <span class="indicator-icon">⚠️</span>
                            <span>${ind}</span>
                        </div>
                    `;
                });
                document.getElementById('indicators').style.display = 'block';
            } else {
                indicatorList.innerHTML = '<div class="indicator"><span>No suspicious indicators found</span></div>';
            }
            
            // URLs found
            const urlsSection = document.getElementById('urls-found');
            const urlList = document.getElementById('url-list');
            if (data.urls_found && data.urls_found.length > 0) {
                urlList.innerHTML = '';
                data.urls_found.forEach(url => {
                    urlList.innerHTML += `<div class="url-item">${url}</div>`;
                });
                urlsSection.classList.remove('hidden');
            } else {
                urlsSection.classList.add('hidden');
            }
            
            // Recommendation
            document.getElementById('recommendation-text').textContent = data.recommendation;
            
            resultSection.style.display = 'block';
        }

        function analyzeURL() {
            const url = document.getElementById('url-input').value.trim();
            if (!url) {
                alert('Please enter a URL');
                return;
            }
            
            showLoading();
            fetch('/api/analyze/url', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({url: url})
            })
            .then(res => res.json())
            .then(displayResult)
            .catch(err => {
                hideLoading();
                alert('Error analyzing URL: ' + err);
            });
        }

        function analyzeEmail() {
            const sender = document.getElementById('email-sender').value.trim();
            const subject = document.getElementById('email-subject').value.trim();
            const body = document.getElementById('email-body').value.trim();
            
            if (!body) {
                alert('Please enter email content');
                return;
            }
            
            showLoading();
            fetch('/api/analyze/email', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({sender: sender, subject: subject, body: body})
            })
            .then(res => res.json())
            .then(displayResult)
            .catch(err => {
                hideLoading();
                alert('Error analyzing email: ' + err);
            });
        }

        function analyzeSMS() {
            const sender = document.getElementById('sms-sender').value.trim();
            const content = document.getElementById('sms-content').value.trim();
            
            if (!content) {
                alert('Please enter SMS content');
                return;
            }
            
            showLoading();
            fetch('/api/analyze/sms', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({sender: sender, content: content})
            })
            .then(res => res.json())
            .then(displayResult)
            .catch(err => {
                hideLoading();
                alert('Error analyzing SMS: ' + err);
            });
        }

        // Allow Enter key to submit
        document.getElementById('url-input').addEventListener('keypress', function(e) {
            if (e.key === 'Enter') analyzeURL();
        });
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/analyze/url', methods=['POST'])
def analyze_url():
    data = request.get_json()
    url = data.get('url', '')
    if not url:
        return jsonify({'error': 'No URL provided'}), 400
    result = detector.analyze_url(url)
    return jsonify(result)

@app.route('/api/analyze/email', methods=['POST'])
def analyze_email():
    data = request.get_json()
    body = data.get('body', '')
    sender = data.get('sender', '')
    subject = data.get('subject', '')
    if not body:
        return jsonify({'error': 'No email content provided'}), 400
    result = detector.analyze_email(body, sender, subject)
    return jsonify(result)

@app.route('/api/analyze/sms', methods=['POST'])
def analyze_sms():
    data = request.get_json()
    content = data.get('content', '')
    sender = data.get('sender', '')
    if not content:
        return jsonify({'error': 'No SMS content provided'}), 400
    result = detector.analyze_sms(content, sender)
    return jsonify(result)

@app.route('/api/blacklist', methods=['GET'])
def get_blacklist():
    return jsonify(detector.blacklist)

@app.route('/api/blacklist', methods=['POST'])
def add_to_blacklist():
    data = request.get_json()
    item = data.get('item', '')
    item_type = data.get('type', 'urls')
    if detector.add_to_blacklist(item, item_type):
        return jsonify({'success': True})
    return jsonify({'success': False}), 400


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Phishing Detector Web Interface')
    parser.add_argument('--host', default='127.0.0.1', help='Host to bind to')
    parser.add_argument('--port', type=int, default=5000, help='Port to listen on')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    args = parser.parse_args()
    
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║           🛡️  PHISHING DETECTOR WEB INTERFACE  🛡️            ║
╠══════════════════════════════════════════════════════════════╣
║  Server starting at: http://{args.host}:{args.port}                    ║
║  Open this URL in your browser to use the detector.          ║
║  Press Ctrl+C to stop the server.                            ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == '__main__':
    main()
