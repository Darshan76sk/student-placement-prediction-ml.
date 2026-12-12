# Dataset Guide (`data/`)

This directory contains the built-in **SYNTHETIC DEMO DATA** (`synthetic_demo_placement.csv`). Any custom `.csv` files you place here are ignored by `.gitignore` so private datasets are not committed to Git.

---

## Built-in Demo File: `synthetic_demo_placement.csv`

- **Label:** **SYNTHETIC DEMO DATA** (260 simulated student records).
- **Columns:** `CGPA`, `Tenth_Marks`, `Twelfth_Marks`, `Internships`, `Projects`, `Certifications`, `Aptitude_Coding_Score`, `Soft_Skills_Rating`, `Backlogs`, `Placement_Training`, `PlacementStatus`.
- **Important:** These rows are simulated for demonstration only and are not real student records.

---

## How to Supply Your Own CSV Dataset

1. Start the app (`streamlit run app.py`).
2. In the left sidebar under **Dataset Selection**, choose **Upload CSV Dataset** and select your `.csv` file.
3. Confirm the **Placement Outcome Column** selected in the sidebar (auto-detects `PlacementStatus` when present).

---

## Required Target Column & Feature Expectations

- **Required Target Column:** A binary placement outcome column such as **`PlacementStatus`** (also auto-detects common names like `Placement_Status`, `Placed`, or `Status`, or you can select any binary column in the sidebar).
  - Accepted positive labels (case-insensitive): `Placed`, `Yes`, `1`, `True`
  - Accepted negative labels (case-insensitive): `Not Placed`, `NotPlaced`, `No`, `0`, `False`
  - Must contain at least **20 valid labeled rows** with both Placed and Not Placed examples represented.
- **Feature Columns:** At least 2 usable academic/skill columns (numeric or low-cardinality categorical). The app preserves your CSV's **actual column names** and builds the student prediction form directly from them (including `Backlogs` whenever present).
- **Missing Values & Privacy:** Missing numeric values are imputed with the training-set median and missing categorical values with the training-set mode inside a scikit-learn `Pipeline`. Potential personal identifier columns (`Name`, `Email`, `Phone`, `StudentID`, `RollNo`, etc.) are automatically excluded from modeling.
