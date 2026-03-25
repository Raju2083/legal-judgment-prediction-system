#!/usr/bin/env python
# ============================================================
# Legal Judgment Prediction System
# Script: scripts/import_new_dataset.py
# Purpose: Flexible dataset importer supporting CSV, Excel, JSON formats
# 
# Usage:
#   python scripts/import_new_dataset.py <file_path>
#   python scripts/import_new_dataset.py <file_path> --sample 10
#   python scripts/import_new_dataset.py <file_path> --replace
# ============================================================

import sys
import argparse
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.logger import logger

def validate_dataframe(df):
    """Validate that dataframe has required columns."""
    required_cols = {'case_id', 'case_text', 'label'}
    actual_cols = set(df.columns)
    
    if not required_cols.issubset(actual_cols):
        missing = required_cols - actual_cols
        logger.error(f"Missing required columns: {missing}")
        logger.info(f"Available columns: {list(actual_cols)}")
        return False
    
    return True

def load_input_file(file_path):
    """Load data from CSV, Excel, or JSON file."""
    file_path = Path(file_path)
    
    if not file_path.exists():
        logger.error(f"File not found: {file_path}")
        return None
    
    logger.info(f"Loading {file_path.suffix.lower()} file...")
    
    try:
        if file_path.suffix.lower() in ['.xlsx', '.xls']:
            df = pd.read_excel(file_path)
        elif file_path.suffix.lower() == '.csv':
            df = pd.read_csv(file_path)
        elif file_path.suffix.lower() == '.json':
            df = pd.read_json(file_path)
        else:
            logger.error(f"Unsupported file format: {file_path.suffix}")
            return None
        
        logger.success(f"Loaded {len(df)} rows")
        return df
    except Exception as e:
        logger.error(f"Error reading file: {e}")
        return None

def normalize_dataset(df):
    """Normalize dataset columns to standard format."""
    df = df.copy()
    
    # Map common column name variations
    column_mapping = {
        'id': 'case_id',
        'case_name': 'case_id',
        'name': 'case_id',
        'text': 'case_text',
        'description': 'case_text',
        'case_description': 'case_text',
        'overview': 'case_text',
        'judgement': 'case_text',
        'decision': 'case_text',
        'outcome': 'label',
        'verdict': 'label',
        'result': 'label',
    }
    
    # Rename columns if they exist
    rename_map = {}
    for old, new in column_mapping.items():
        if old in df.columns and new not in df.columns:
            rename_map[old] = new
    
    if rename_map:
        logger.info(f"Renaming columns: {rename_map}")
        df = df.rename(columns=rename_map)
    
    # For Indian courts dataset: combine case_info + judgement into case_text
    if 'case_info' in df.columns and 'case_text' in df.columns:
        logger.info("Combining case_info and judgement into case_text...")
        def combine_text(row):
            info = str(row.get('case_info', '')) if pd.notna(row.get('case_info')) else ''
            text = str(row.get('case_text', '')) if pd.notna(row.get('case_text')) else ''
            combined = f"{info}\n{text}".strip()
            return combined if combined else None
        
        df['case_text'] = df.apply(combine_text, axis=1)
        # Remove case_info column after combining
        df = df.drop(columns=['case_info'], errors='ignore')
    
    return df

def map_label_values(label_val):
    """Map various label formats to standard guilty/not_guilty."""
    if pd.isna(label_val):
        return None
    
    label_str = str(label_val).strip().lower()
    
    # Map common Indian court labels
    if label_str in ['accepted', 'allowed', 'yes', 'favorable', '1']:
        return 'not_guilty'
    elif label_str in ['rejected', 'dismissed', 'no', 'unfavorable', '0']:
        return 'guilty'
    elif label_str in ['other', 'partial', 'mixed']:
        return None  # Filter out ambiguous cases
    
    # Return None for unmapped labels (will be filtered out)
    return None

def derive_labels(df):
    """Map label values to standard format and derive if needed."""
    if 'label' in df.columns:
        logger.info("Mapping label values to standard format...")
        df['label'] = df['label'].apply(map_label_values)
    elif 'case_text' in df.columns:
        logger.info("Deriving labels from case_text...")
        
        def infer_label(text):
            text_lower = str(text).lower()
            if any(kw in text_lower for kw in 
                   ["acquitted", "not guilty", "quashed", "set aside", 
                    "appeal allowed", "reversed", "dismissed", "exonerated"]):
                return "not_guilty"
            return "guilty"
        
        df['label'] = df['case_text'].apply(infer_label)
    
    return df

def main():
    parser = argparse.ArgumentParser(
        description="Import new dataset into the Legal Judgment Prediction System"
    )
    parser.add_argument("file", help="Path to data file (CSV, Excel, or JSON)")
    parser.add_argument("--sample", type=int, default=None,
                        help="Sample N random cases from the dataset")
    parser.add_argument("--replace", action="store_true",
                        help="Replace existing dataset instead of appending")
    parser.add_argument("--validate-only", action="store_true",
                        help="Only validate the file without importing")
    
    args = parser.parse_args()
    
    # Load input file
    df_new = load_input_file(args.file)
    if df_new is None:
        return
    
    # Normalize column names
    df_new = normalize_dataset(df_new)
    
    # Derive labels if needed
    df_new = derive_labels(df_new)
    
    # Validate
    if not validate_dataframe(df_new):
        logger.error("Validation failed!")
        return
    
    logger.success("✓ Validation passed")
    
    # Sample if requested
    if args.sample and args.sample > 0:
        sample_size = min(args.sample, len(df_new))
        logger.info(f"Sampling {sample_size} cases from {len(df_new)}...")
        df_new = df_new.sample(n=sample_size, random_state=42)
    
    # Keep only required columns
    df_processed = df_new[['case_id', 'case_text', 'label']].copy()
    
    # Validate labels
    valid_labels = {'guilty', 'not_guilty'}
    invalid_labels = df_processed[~df_processed['label'].isin(valid_labels)]
    if len(invalid_labels) > 0:
        logger.warning(f"Found {len(invalid_labels)} invalid labels. Cleaning...")
        df_processed = df_processed[df_processed['label'].isin(valid_labels)]
    
    logger.info(f"Label distribution:")
    print(df_processed['label'].value_counts().to_string())
    
    if args.validate_only:
        logger.success("Validation complete!")
        return
    
    # Get output path
    root_dir = Path(__file__).resolve().parent.parent
    cases_csv = root_dir / "data" / "cases.csv"
    
    # Merge with existing or replace
    if args.replace:
        logger.info("Replacing existing dataset...")
        df_final = df_processed
    else:
        if cases_csv.exists():
            df_existing = pd.read_csv(cases_csv)
            logger.info(f"Found {len(df_existing)} existing cases")
            df_final = pd.concat([df_existing, df_processed], 
                                ignore_index=True)
            logger.info(f"Appending {len(df_processed)} new cases")
        else:
            logger.info("No existing dataset found, creating new one")
            df_final = df_processed
    
    # Remove duplicates by case_id
    duplicates = len(df_final) - len(df_final.drop_duplicates(subset=['case_id']))
    if duplicates > 0:
        logger.warning(f"Removing {duplicates} duplicate case_ids")
        df_final = df_final.drop_duplicates(subset=['case_id'], keep='first')
    
    # Save
    logger.info(f"Saving {len(df_final)} cases to {cases_csv}...")
    df_final.to_csv(cases_csv, index=False)
    logger.success("✓ Dataset imported successfully!")
    
    logger.info("\nNext steps:")
    logger.info(f"  1. Run: python scripts/build_index.py --force")
    logger.info(f"  2. Restart the API and frontend servers")

if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(__doc__)
        print("\nExample usage:")
        print("  python scripts/import_new_dataset.py data/my_cases.csv")
        print("  python scripts/import_new_dataset.py cases.xlsx --sample 50")
        print("  python scripts/import_new_dataset.py new_cases.json --replace")
    else:
        main()
