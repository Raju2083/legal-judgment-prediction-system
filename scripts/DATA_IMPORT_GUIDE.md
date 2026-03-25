# Dataset Import Guide

## Data Format Requirements

Your dataset must contain **three columns**:

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `case_id` | string | Unique identifier for each case | `CASE001`, `State_v_Smith_2023` |
| `case_text` | string | Full case description/facts | Full paragraph of case details |
| `label` | string | Outcome verdict | `guilty` or `not_guilty` |

## Supported File Formats

✅ **CSV** (comma-separated values)
```
case_id,case_text,label
CASE001,"The defendant was...",guilty
```

✅ **Excel (.xlsx, .xls)**
- Create columns: case_id, case_text, label
- Save as `.xlsx` file

✅ **JSON** (array of objects)
```json
[
  {"case_id": "CASE001", "case_text": "...", "label": "guilty"},
  {"case_id": "CASE002", "case_text": "...", "label": "not_guilty"}
]
```

## Column Name Flexibility

If your dataset uses different column names, the importer will try to map them:

| Your Column | Mapped To |
|-------------|-----------|
| `id`, `name`, `case_name` | `case_id` |
| `text`, `description`, `overview` | `case_text` |
| `outcome`, `verdict`, `result` | `label` |

## Usage

### 1. Basic Import (Append to existing data)
```bash
python scripts/import_new_dataset.py path/to/your_dataset.csv
```

### 2. Import with Sampling (Use only 50 cases)
```bash
python scripts/import_new_dataset.py path/to/your_dataset.csv --sample 50
```

### 3. Replace Entire Dataset
```bash
python scripts/import_new_dataset.py path/to/your_dataset.csv --replace
```

### 4. Validate Without Importing
```bash
python scripts/import_new_dataset.py path/to/your_dataset.csv --validate-only
```

## Step-by-Step Process

### Step 1️⃣: Prepare Your Data
Create a CSV/Excel file with three columns: `case_id`, `case_text`, `label`

**Example CSV** (see DATASET_TEMPLATE.csv):
```csv
case_id,case_text,label
SAMPLE001,"The defendant was charged with assault...",guilty
SAMPLE002,"The defendant was accused of contract breach...",not_guilty
```

### Step 2️⃣: Import the Dataset
```bash
cd legal_judgment_prediction_system/legal_judgment_prediction_system
python scripts/import_new_dataset.py path/to/your_data.csv
```

### Step 3️⃣: Rebuild the Index
This creates embeddings, FAISS index, and trains the model:
```bash
python scripts/build_index.py --force
```

### Step 4️⃣: Restart Services
Kill and restart the API and frontend servers to load the new model.

## Tips & Best Practices

✨ **Clean Case Text**
- Remove HTML tags, excessive whitespace
- Ensure text is meaningful and contains case facts
- Minimum ~100 words per case recommended

✨ **Label Accuracy**
- Use only `guilty` or `not_guilty` (case-insensitive)
- Ensure labels accurately reflect case outcomes
- More balanced datasets improve model performance

✨ **Case IDs**
- Make unique and descriptive
- Use format like: `CASE001`, `State_v_Smith_2023`, `APPEAL_2023_456`

✨ **Data Size**
- Minimum: 50 cases for viable training
- Recommended: 200+ cases for good performance
- Benchmark: With 500 cases, expect ~85% accuracy

## Example: Import from Multiple Sources

If you have multiple datasets, import them one by one:

```bash
# Import Dataset 1 (append)
python scripts/import_new_dataset.py dataset1.csv

# Import Dataset 2 (append more cases)
python scripts/import_new_dataset.py dataset2.xlsx

# Import Dataset 3 (sample 25 from this one)
python scripts/import_new_dataset.py dataset3.csv --sample 25

# Rebuild everything
python scripts/build_index.py --force
```

## Troubleshooting

### Missing columns error
→ Ensure your file has `case_id`, `case_text`, and `label` columns
→ Or use column name variants (e.g., `name` → `case_id`)

### Invalid label values
→ Import script auto-cleans invalid labels
→ Use only: `guilty` or `not_guilty`

### Large file takes too long
→ Use `--sample N` to import subset first
→ Test with sample before full import

### Duplicate case_ids
→ Import script automatically removes duplicates
→ First occurrence is kept, duplicates are discarded

## Questions?

For more info, check:
- [config.py](../config.py) - System configuration
- [src/preprocessing.py](../src/preprocessing.py) - Data preprocessing
- [README.md](../README.md) - Architecture overview
