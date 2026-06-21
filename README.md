# PetroCast Core

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-111111?style=for-the-badge&logo=xgboost&logoColor=white)
![Vercel](https://img.shields.io/badge/Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)

> An advanced multi-horizon petroleum price forecasting system leveraging Variational Mode Decomposition (VMD), financial news sentiment analysis via FinBERT, and a stacked GRU-ARIMA-XGBoost ensemble model.

---

## 📸 Preview

**PetroCast Web Interface**
![Preview](UI%20Design/HomePage.png)

---

## 📖 About This Project

PetroCast Core is the central research and machine learning repository for the PetroCast platform, an intelligent forecasting system designed for Brent Oil Futures prices. The system decomposes complex time-series price data using Variational Mode Decomposition (VMD) into distinct frequency bands (Trend, Mid-frequency, and High-frequency) and utilizes a stacked ensemble architecture containing ARIMA, XGBoost, and dual-stream GRU models. It incorporates news headline sentiment scores extracted using a FinBERT-based NLP model with attention-based features to model external market factors. Model evaluation is conducted via walk-forward cross-validation, generating deployment packages ready for a FastAPI web backend.

---

## ✨ Features

- 📊 **Variational Mode Decomposition (VMD)** - Decomposes Brent Oil log returns into Trend, Mid-frequency, and High-frequency components to capture distinct time-series scales.
- 🤖 **FinBERT Sentiment Integration** - Leverages financial-domain BERT (`yiyanghkust/finbert-tone`) to compute daily market news sentiment scores and apply memory decay effects.
- 🧠 **Dual-Stream Attention GRU** - Implements a dual-stream gated recurrent unit network that fuses historical price sequences and sentiment signals via attention mechanisms.
- 📈 **Stacked Meta-Ensemble** - Stacks predictions from ARIMA (Trend), Mid-GRU and Sentiment-GRU (Mid-frequency), and XGBoost (High-frequency) using a Ridge regression meta-model.
- 🔄 **Walk-Forward Cross-Validation** - Evaluates models using expanding-window walk-forward testing to ensure robustness and prevent data leakage in time-series splits.
- 📉 **Forecast Uncertainty Fan Charts** - Generates probabilistic fan charts plotting 50%, 70%, and 90% confidence bands of multi-step price forecasts.
- 🎯 **Multi-Horizon Support** - Configured for multiple forecast horizons including short-term H5 (5 days), mid-term H7 (7 days), and long-term H14 (14 days).
- 🗜️ **Production FastAPI Export** - Automatically packages model weights, feature scalers, configurations, and meta-models into a deployment-ready zip package.

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| Deep Learning Framework | [PyTorch](https://pytorch.org/) |
| Classical Time Series | [statsmodels (ARIMA)](https://www.statsmodels.org/) |
| Gradient Boosting | [XGBoost](https://xgboost.readthedocs.io/) |
| Meta-Learner & Scaling | [scikit-learn](https://scikit-learn.org/) |
| NLP & Sentiment Analysis | [Hugging Face Transformers (FinBERT)](https://huggingface.co/docs/transformers/) |
| Signal Decomposition | [vmdpy](https://github.com/vmdpy/vmdpy) |
| Language | [Python 3.12](https://www.python.org/) |
| Deployment Platform | [Vercel (Frontend)](https://vercel.com/) / [FastAPI (Backend Target)](https://fastapi.tiangolo.com/) |

---

## 📋 Prerequisites

- [Python](https://www.python.org/) **v3.10 or higher**
- [Jupyter Notebook / JupyterLab](https://jupyter.org/)
- [Git](https://git-scm.com/)

---

## ⚙️ Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/PramudithaN/petrocast-core.git
cd petrocast-core
```

### 2. Install dependencies

```bash
pip install pandas numpy scikit-learn statsmodels xgboost vmdpy transformers tqdm matplotlib
pip install torch torchvision torchaudio
```

### 3. Run the Notebooks

Launch Jupyter Notebook to view and run the source code files:

```bash
jupyter notebook
```

Alternatively, upload the notebooks inside `Collab Notebooks/` to Google Colab, mount Google Drive, and run the pipeline from top to bottom.

---

## 📁 Project Structure

```
petrocast-core/
├── Collab Notebooks/          # Jupyter Notebooks for FinBERT sentiment scoring and ensemble modeling
│   ├── W1902262_FinBERT_model_SentimentScore.ipynb  # FinBERT sentiment analysis & feature extraction
│   └── W1902262_Testing_EnsembleModel_v10.ipynb     # VMD decomposition, sub-models, and stacked meta-learner
├── Diagrams/                  # System architecture, data flow, process, and tech stack diagrams
│   ├── F-Architecture Diagram (2).png
│   ├── Flow Diagram (1).png
│   ├── L02 Data Preprocessing DFD.png
│   ├── Process Diagram.drawio.png
│   └── Tech Stack tiers.png
├── FYP-Low Fidelity/          # Low-fidelity wireframes and custom UI sketches
│   ├── Forecast-custom.jpg
│   └── News- custom.jpg
├── Mobile UI/                 # Mobile application UI mockups grouped by target device
│   ├── Ipad 10th gen - thusindu/
│   ├── Iphone 16 - oshidie/
│   ├── Pixel 9a -Pramuditha/
│   └── Redmi note 13 pro plus-jude/
├── Testing/                   # Performance charts, ROC curves, confusion matrices, and ablation study plots
│   ├── ablation_stacking_h5.png
│   ├── auc_per_horizon_h5.png
│   ├── comparison_chart_h5.png
│   ├── confusion_matrix_h5.png
│   └── price_error_h5.png
├── UI Design/                 # Desktop/web application high-fidelity UI design screenshots
│   ├── HomePage.png
│   ├── Forecasts.png
│   ├── Analystics.png
│   ├── HistoricalData.png
│   └── petrocast.vercel.app_ (2).png
├── PetroCast_IEEE_Conference.pdf  # Academic paper draft outlining the PetroCast system
├── PetroCast_Presentation.pptx     # Slide presentation explaining the methodology and results
└── Petrocast_W1902262_Pramuditha_Thesis.pdf # Complete undergraduate research thesis document
```

---

## 🙋‍♂️ Connect with Me

- **GitHub**: [github.com/PramudithaN](https://github.com/PramudithaN)
- **LinkedIn**: [linkedin.com/in/pramuditha-nadun-612b1b204](https://linkedin.com/in/pramuditha-nadun-612b1b204)
- **Email**: pramudithanadun@gmail.com

---

*Developed with ❤️ by Pramuditha Nadun.*
