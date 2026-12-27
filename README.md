# 🛡 EntroGuard — Entropy-Based Hybrid Intrusion Detection System

> A real-time network anomaly detection system built on a **Raspberry Pi 4**,
> using a hybrid of **Shannon Entropy Analysis** and **XGBoost Machine Learning**.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-green)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

> **Status:** the Pi now captures real packets. The detection model is still trained on
> synthetic data, so its alerts and scores are not meaningful until it is retrained on
> real recordings.

## 📋 Project Overview

EntroGuard is a lightweight Edge AI Intrusion Detection System (IDS) designed for
resource-constrained environments. It is designed to detect:

- 🔴 DoS / DDoS Attacks
- 🔴 Port Scanning
- 🔴 Brute Force Attacks
- 🔴 Abnormal Traffic Patterns

---

## 🏗 System Architecture

```
Network port on the Raspberry Pi 4
        │  real packets (tcpdump, headers only)
        ▼
capture.py             • Calculates 10 features every 5 seconds
        │              • Saves them to features_log.csv
        │  UDP inside the Pi, with --send
        ▼
pi_receiver.py         • XGBoost + entropy scoring
        │              • Logs results to metrics_log.csv
        ▼
Streamlit dashboard

Laptop
  • Trains XGBoost model
  • Deploys model to Pi via SCP
```

The Pi sees the traffic sent to and from itself. Watching other devices needs a switch
with port mirroring.

---

## 📁 Project Structure

```
EntroGuard/
├── pi/
│   ├── capture.py                # Live packet capture
│   ├── entroguard-capture.service # Keeps the capture running
│   ├── label.py                  # Records when a test run happened
│   ├── packet_features.py        # Packets to features (live and saved files)
│   └── pi_receiver.py            # Detection engine
│
├── dashboard/
│   └── streamlit_dashboard_v2.py # Streamlit SOC dashboard
│
├── model/
│   └── train_model.py            # XGBoost training script (run on laptop)
│
├── tests/                        # Tests for packet reading and features
├── deploy.sh                     # One-click deploy to Pi
├── requirements.txt              # Python dependencies
└── README.md
```

---

## ⚙️ Hardware Requirements

| Component | Details |
|---|---|
| Raspberry Pi 4 | 2GB RAM or higher recommended |
| Laptop | For model training and deployment |

---

## 🚀 Quick Start

### Step 1 — See real traffic on the Pi
This step needs no Python packages.
```bash
sudo apt install tcpdump
cd pi/
python3 capture.py -i eth0     # or wlan0 if the Pi is on WiFi
```
A line appears every 5 seconds, and each one is also added to `features_log.csv`.
Press Ctrl+C to stop; tcpdump then reports how many packets it dropped.

To read a saved capture instead: `python3 capture.py -r saved.pcap`

If the average packet size goes far above 1,500 bytes, the network port is joining packets
together before capture. Turn that off with `sudo ethtool -K eth0 gro off gso off tso off`.

### Record a week of traffic
This keeps the capture running in the background, also after a reboot. It saves only
the 10 features, not packet contents. Run these on the Pi, in the `EntroGuard` folder:
```bash
sudo useradd --system --no-create-home entroguard
sudo install -D -t /opt/entroguard pi/capture.py pi/packet_features.py
sudo cp pi/entroguard-capture.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now entroguard-capture
```
Change `wlan0` in the service file first if the Pi uses a network cable.

Check that new lines arrive: `tail -f /var/lib/entroguard/features_log.csv`
Stop recording: `sudo systemctl disable --now entroguard-capture`

If you run a security test on your own devices during the week, record its times on the Pi
with `python3 pi/label.py port_scan`, so those windows are not learned as normal traffic.

### Step 2 — Train Model (on Laptop)
```bash
pip install -r requirements.txt
cd model/
python train_model.py
```

### Step 3 — Deploy to Pi
```bash
# Edit deploy.sh and set PI_IP to your Pi's IP
nano deploy.sh

bash deploy.sh
```

### Step 4 — Run on Pi
```bash
# Terminal 1 — Detection Engine
python3 pi_receiver.py

# Terminal 2 — Packet capture
python3 capture.py -i eth0 --send

# Terminal 3 — Dashboard
streamlit run streamlit_dashboard_v2.py
```

### Step 5 — Open Dashboard
```
http://<PI_IP>:8501
```

---

## 🔍 Finding Your Pi's IP

Run this on the Pi:
```bash
hostname -I
```

---

## 🧠 Detection Approach

### Hybrid Scoring Formula
```
Hybrid Score = (0.65 × ML Probability) + (0.35 × Entropy Score)

If Hybrid Score ≥ 0.40 → ANOMALY DETECTED
```

### Features Used
| Feature | Description |
|---|---|
| `packet_rate` | Packets per second |
| `syn_ratio` | Share of packets that open a TCP connection (SYN without ACK) |
| `ack_ratio` | Ratio of ACK packets |
| `rst_ratio` | Ratio of RST packets |
| `src_ip_entropy` | Shannon entropy of source IPs |
| `dst_port_entropy` | Shannon entropy of destination ports |
| `unique_src_count` | Number of unique source IPs |
| `unique_port_count` | Number of unique destination ports |
| `avg_packet_size` | Average packet size in bytes |
| `iat_variance` | Inter-arrival time variance |

### Attack Signatures Detected
| Attack | Key Indicators |
|---|---|
| DoS/DDoS | High packet rate + high SYN ratio + low src entropy |
| Port Scan | High port entropy + high RST ratio + low src entropy |
| Brute Force | Low port entropy + high SYN + moderate packet rate |

---

## 📊 Model Performance

These figures come from synthetic data, not real traffic.

| Metric | Isolation Forest (old) | XGBoost + SMOTE (new) |
|---|---|---|
| Accuracy | 0.930 | ~0.95+ |
| Precision | 0.800 | ~0.90+ |
| Recall | 0.400 ❌ | ~0.85+ ✅ |
| F1 Score | 0.533 | ~0.87+ |
| AUC | 0.707 | ~0.95+ |

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| Capture | tcpdump + Python standard library |
| Edge Computing | Raspberry Pi 4 + Python 3 |
| ML Model | XGBoost + SMOTE (imbalanced-learn) |
| Dashboard | Streamlit + Plotly |
| Communication | UDP inside the Pi |
| Dataset | Synthetic (CIC-IDS 2017 distribution) |

---

## 📦 Dependencies

```
xgboost
scikit-learn
imbalanced-learn
pandas
numpy
joblib
streamlit
plotly
psutil
seaborn
matplotlib
reportlab
```

---

## 👨‍💻 Author

**Nisarg Patel** - March 2026

---

## 📄 License

MIT License — free to use for academic and research purposes.
