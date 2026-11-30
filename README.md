# Findora AI — Face Recognition & Missing Persons Matching Engine

AI microservice and data science workspace for **Findora** (Graduation Project) — an AI-powered platform for missing persons and personal belongings retrieval.

📖 **[تحميل الدليل والتوثيق التقني الشامل (PDF)](Findora_AI_Documentation.pdf)**

## Project Structure

```text
findora_ai/
├── Findora_AI_Documentation.pdf    # Comprehensive Technical Guide & File Documentation (12 Pages)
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

The raw LFW dataset is excluded from Git due to its size (~180 MB).

After cloning this repository:

1. Download and extract `lfw.tgz` so that the `lfw/` folder is placed in any of these supported locations:
   - `<repo_root>/raw/lfw` (recommended)
   - `<repo_root>/data/raw/lfw`
   - `<repo_root>/lfw`
   - Or set the environment variable `LFW_DATA_DIR` to the dataset directory.

2. Place `pairsDevTrain.txt` and `pairsDevTest.txt` in either:
   - `<repo_root>/raw/` (recommended)
   - `<repo_root>/`
   
The configuration module automatically resolves these paths. 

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

The AI service can be deployed with FastAPI (via `uvicorn`) or Flask automatically.

| Endpoint | Method | Payload (`multipart/form-data`) | Description |
| :--- | :---: | :--- | :--- |
| `/api/health` | `GET` | — | Service status, model info, and total loaded identities |
| `/api/search` | `POST` | `image`, `top_k` (opt, default=10), `threshold` (opt, default=0.30) | Identity-deduplicated 1:N candidate retrieval with similarity scores and supporting image counts |
| `/api/verify` | `POST` | `image1`, `image2`, `threshold` (opt) | 1:1 face verification with calibrated decision and raw cosine similarity |

*(Note: `/api/match` is supported as an alias for `/api/search` for backward compatibility).*
