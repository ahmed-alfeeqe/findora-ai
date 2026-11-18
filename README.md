# Findora AI — Face Recognition & Missing Persons Matching Engine

AI microservice and data science workspace for **Findora** (Graduation Project) — an AI-powered platform for missing persons and personal belongings retrieval.

## Project Structure

```text
findora_ai/
├── notebooks/
│   └── lfw_audit.ipynb              # Comprehensive LFW Dataset Audit (integrity, imbalance, duplicates, quality, splits)
├── api_server.py                    # Flask REST API microservice for Node.js backend integration
├── face_matcher.py                  # Core ArcFace + Vector Search matching engine
├── build_embeddings.py              # Builds full LFW face embeddings database
├── train_custom_model.py            # PyTorch pair-verification neural network (official LFW train/test split)
├── train_full_dataset.py            # Full 13,233-image indexing & 12,000-pair neural network training
├── evaluate_model.py                # Official LFW benchmark evaluation (Accuracy, Precision, Recall, F1, ROC-AUC)
├── plot_results.py                  # Generates ROC curve, confusion matrix, and similarity distribution plots
├── test_model.py                    # Interactive & automated model verification/search tester
├── best_face_matching_model.pth     # Trained PyTorch matching classifier weights
├── evaluation_report.txt            # LFW benchmark metrics summary
├── requirements.txt                 # Python dependencies
└── .gitignore                       # Excludes raw datasets, venvs, and private test images
```

## Dataset Setup (LFW)

The raw LFW dataset is excluded from Git due to size (~180 MB). After cloning this repo:

1. Extract `lfw.tgz` so that the `lfw/` folder is placed in **any** of these standard relative locations (the notebook automatically resolves them):
   - `<repo_root>/raw/lfw` *(recommended)*
   - `<repo_root>/data/raw/lfw`
   - `<repo_root>/lfw`
   - Or set environment variable `LFW_DATA_DIR=/path/to/lfw`
2. Optionally place `pairsDevTrain.txt` and `pairsDevTest.txt` in `<repo_root>/raw/` or `<repo_root>/`.

## Quick Start

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the Data Audit Notebook
jupyter notebook notebooks/lfw_audit.ipynb

# 4. Train / Evaluate / Test
python train_full_dataset.py
python evaluate_model.py
python test_model.py

# 5. Start the REST API server for Node.js Backend
python api_server.py
```

## REST API Endpoints (`api_server.py`)

| Endpoint | Method | Payload (`multipart/form-data`) | Description |
| :--- | :---: | :--- | :--- |
| `/api/health` | `GET` | — | Health check & loaded embedding count |
| `/api/verify` | `POST` | `image1`, `image2` | Verify if two photos depict the same person |
| `/api/match` | `POST` | `image`, `top_k` (opt), `threshold` (opt) | Retrieve top matching faces from database |
