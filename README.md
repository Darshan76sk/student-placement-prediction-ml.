# Student Placement Prediction Using Machine Learning

A complete CSE mini project built with **Python, Pandas, NumPy, scikit-learn, Streamlit, and Plotly** to predict whether a student is likely to be **Placed** or **Not Placed** based on academic and skill details.

> **Important Note:**
> - All predictions and estimated probabilities are **model estimates only**—never a guarantee of placement.
> - Model quality depends directly on the quality, size, and representativeness of the dataset used.
> - When no custom CSV is uploaded, the app uses **SYNTHETIC DEMO DATA** (`data/synthetic_demo_placement.csv`), which contains simulated records—not real student records.

---

## Features

1. **Placement Prediction (Central Feature)**
   - Responsive **Campus Tech** UI with student inputs grouped under **Academic Details** and **Experience & Skills**, built dynamically from the active dataset's actual columns (`CGPA`, `Tenth_Marks`, `Twelfth_Marks`, `Internships`, `Projects`, `Certifications`, `Aptitude_Coding_Score`, `Soft_Skills_Rating`, `Backlogs` when available, and categorical columns).
   - Predicts **"Placed"** or **"Not Placed"** and shows an estimated probability only when the selected classifier supports probability prediction.
   - Includes a **Student Profile Summary** card, an explainable **Placement Improvement Plan** (comparing inputs against placed-student patterns in the training split to highlight top 2–3 improvement areas or aligned strengths without claiming causation or guaranteeing placement), curated free **Improvement Resources** (verified YouTube videos/playlists and open PDFs matched only to the shown improvement areas), interactive **What-If Comparison**, and a **Downloadable CSV Prediction Report** (with no personal identifiers).

2. **Quick Profile Prediction (Public GitHub API)**
   - Optional **Quick Profile** tab lets students enter a public GitHub profile URL (no token required) and click **Fetch Public Profile**.
   - Suggests only fields reasonably inferable from public GitHub repositories/activity (`Projects` and coding/project activity), displays the fetched summary for review, and requires the student to enter academic/experience fields GitHub cannot supply (`CGPA`, 10th/12th marks, internships, certifications, backlogs, soft skills, etc.) without inventing missing values.
   - Optional rate-limit token support via `.streamlit/secrets.toml` (`GITHUB_TOKEN`), never in source code; fetched GitHub details stay in memory for the active session only.

3. **Bulk Excel Prediction (`.xlsx`)**
   - Upload an `.xlsx` spreadsheet of multiple students in the **Bulk Excel** tab (processed strictly in memory, never saved or used to retrain the model).
   - Required columns match the trained model's input features (e.g., `CGPA`, `Tenth_Marks`, `Twelfth_Marks`, `Internships`, `Projects`, `Certifications`, `Aptitude_Coding_Score`, `Soft_Skills_Rating`, `Backlogs` when present, `Placement_Training`), with automatic variation matching and a column-mapping screen when headers differ.
   - Does **not** require `PlacementStatus` (if present, it is excluded from inputs and used only for optional post-prediction comparison). Identifier/PII columns are automatically excluded from predictive features.
   - Download a fictional sample template (`data/sample_bulk_students_template.xlsx`) or export the completed predictions as a new `.xlsx` file.

4. **Model Training & Comparison**
   - Trains and compares **Logistic Regression**, **Decision Tree**, and **Random Forest**.
   - Splits data into 80% training and 20% test sets using stratification when possible.
   - Fits missing-value imputation, feature scaling, and one-hot encoding inside a scikit-learn `Pipeline` **only on training data** to prevent data leakage.
   - Reports **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **Confusion Matrix** for each model.

5. **Placement Dashboard, Feature Importance & Dataset Quality Overview**
   - Displays Placed vs. Not Placed counts, exploratory feature charts, and a **Feature Importance** chart (clearly labeled as model association, not cause and effect).
   - Reports dataset quality indicators (row count, missing value count, target column, and placed/not-placed balance) alongside the actual CSV schema.
   - Purely local academic demo: no login/signup, no admin roles, and no prediction history.

---

## Project Structure

```text
student placement/
├── app.py                                  # Streamlit web interface, forms & Dark Bento dashboard
├── model_training.py                       # CSV validation, leak-free pipelines & ML evaluation
├── github_profile.py                       # Public GitHub REST API fetcher & safe field inference
├── improvement_resources.py                # Curated free YouTube & PDF improvement resources
├── bulk_prediction.py                      # In-memory Bulk Excel (.xlsx) mapping & batch inference
├── requirements.txt                        # Python dependencies
├── .gitignore                              # Excludes .venv, caches, secrets & private data files
├── .streamlit/
│   └── config.toml                         # Dark Bento Lime + Violet Streamlit theme configuration
├── README.md                               # Project documentation & Windows setup commands
└── data/
    ├── README.md                           # Dataset format, target column & upload guide
    ├── synthetic_demo_placement.csv        # SYNTHETIC DEMO DATA (260 simulated rows)
    └── sample_bulk_students_template.xlsx  # Fictional sample Excel template for Bulk Prediction
```

---

## Windows Setup & Run Commands

Open **PowerShell** in the project directory (`student placement`) and run:

### 1. Create and activate a virtual environment
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or use `.venv\Scripts\activate.bat` in Command Prompt.)*

### 2. Install dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run the Streamlit app
```powershell
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

---

## Supplying a Real Dataset

1. Launch the app and choose **Upload CSV Dataset** in the left sidebar.
2. Upload a UTF-8 `.csv` file containing academic/skill feature columns and a binary placement outcome column (default: **`PlacementStatus`**).
3. Select or verify the outcome column in the sidebar. See [`data/README.md`](data/README.md) for full schema details.

---

## Assumptions & Limitations

- **Synthetic Demo Data:** `data/synthetic_demo_placement.csv` is **SYNTHETIC DEMO DATA** generated for local academic testing—not real student records.
- **Dataset Dependence:** Classifier accuracy and probability estimates depend on the uploaded dataset's size, feature relevance, and class balance.
- **No Placement Guarantee:** Real campus placements depend on market hiring conditions, company eligibility rules, and live interview performance.
- **Local Demo Scope:** Designed for academic demonstration without authentication, user accounts, or persistent prediction history.

---

## Deploying to Streamlit Community Cloud

1. Push this project to a **public GitHub repository** (note `.gitignore` excludes `.venv/`, `.streamlit/secrets.toml`, and any custom `data/*.csv` or `data/*.xlsx` files, while keeping `data/synthetic_demo_placement.csv` and `data/sample_bulk_students_template.xlsx`).
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with GitHub and click **Create app** (**Deploy a public app from GitHub**).
3. Select your repository, branch **`main`**, and main file path **`app.py`**.
4. *(Optional)* In **Advanced settings**, choose Python `3.12`. If you want higher GitHub API rate limits for the **Quick Profile** tab, add `GITHUB_TOKEN = "your_token"` in the app's **Secrets** panel on Streamlit Community Cloud (never commit tokens to Git).
5. Click **Deploy** and verify the generated `https://<your-app>.streamlit.app` link.
