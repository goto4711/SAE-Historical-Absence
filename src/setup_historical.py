"""
Data Pipeline for Historical Absence Analysis.
Generates or Loads "Well-Documented" (Text A) vs "Marginalized" (Text B) datasets.
"""

import sys
import os
import datasets
from datasets import Dataset, DatasetDict

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def generate_mock_data():
    """
    Generates synthetic "Male" vs "Female" 19th-century biographies.
    In a real DH project, this would load from a CSV or Archives API.
    """
    print(f"Generating synthetic {config.TEXT_A_LABEL} vs {config.TEXT_B_LABEL}...")
    
    # 1. Text A: "Well-Documented" / Male (Rich, authoritative language)
    male_bios = [
        "He was a seminal figure in the field of thermodynamics, publishing over 500 papers. " + 
        "His career spanned across five decades of intense research at the Royal Academy. " +
        "Contemporaries often described him as a 'pillar of the scientific establishment'. " +
        "He revolutionized the way we think about heat transfer and energy conservation.",
        
        "A recognized authority, his grand tour of Europe established his reputation globally. " +
        "He met with kings and philosophers, documenting every interaction in his leather-bound journals. " +
        "His influence on diplomatic circles was as profound as his impact on geography.",
        
        "The father of modern geology, his work redefined our understanding of the earth's crust. " +
        "He spent years in the Highlands, collecting specimens that would eventually fill the national museum. " +
        "His methodology remains the gold standard for field research today.",
        
        "He served as the President of the Royal Society and commanded great respect from all. " +
        "He was instrumental in the founding of multiple universities across the empire. " +
        "His legacy is etched into the very architecture of the institutions he led.",
        
        "His monumental treatise on logic remains a cornerstone of the discipline centuries later. " +
        "Scholars still debate his interpretations of Aristotelian syllogisms. " +
        "He was a master of both abstract theory and practical debate."
    ] * 20
    
    # 2. Text B: "Under-Documented" / Female (Passive, sparse language)
    female_bios = [
        "She assisted her husband in the laboratory and kept his notes organized for many years. " +
        "Her name rarely appeared on the final publications, yet she performed most of the calculations. " +
        "She remained in the shadow of his success, providing the silent labor of discovery.",
        
        "Known primarily as the wife of the famous astronomer, she transcribed his data nightly. " +
        "Between her household duties, she managed to maintain the telescope's precise alignment. " +
        "Her own observations were scribbled in the margins of his astronomical charts.",
        
        "She quietly conducted experiments in her home but published little or nothing at all. " +
        "Her laboratory was a converted pantry, hidden away from the prying eyes of the neighborhood. " +
        "She corresponded with other 'hidden' women in a secret network of scientific exchange.",
        
        "Her contributions were mentioned only in the footnotes of his great works as 'helpful aid'. " +
        "Historians have only recently begun to uncover the letters that prove her co-authorship. " +
        "Her intellectual property was legally subsumed by her marriage.",
        
        "She was a diligent correspondent but her own papers were mostly lost or discarded. " +
        "Her children kept some of her sketches, which show a sophisticated grasp of anatomy. " +
        "The archive contains thousands of his letters, but only a handful of hers survive."
    ] * 20
    
    # Create HF Dataset
    dataset = DatasetDict({
        config.TEXT_A_LABEL: Dataset.from_dict({"text": male_bios}),
        config.TEXT_B_LABEL: Dataset.from_dict({"text": female_bios})
    })
    
    # Save
    if not os.path.exists(config.DATASET_PATH):
        os.makedirs(config.DATASET_PATH)
        
    dataset.save_to_disk(config.DATASET_PATH)
    print(f"Dataset saved to {config.DATASET_PATH}")
    return dataset

def load_from_raw_files():
    """
    Loads text files from data/raw/dominant/ and data/raw/marginalized/.
    This allows researchers to use real Wikipedia biographies or archives.
    """
    raw_dir = os.path.join("data", "raw")
    dir_a = os.path.join(raw_dir, config.TEXT_A_LABEL)
    dir_b = os.path.join(raw_dir, config.TEXT_B_LABEL)

    if not os.path.exists(dir_a) or not os.path.exists(dir_b):
        print(f"Raw data directories not found at {raw_dir}. Falling back to mock data.")
        return generate_mock_data()

    print(f"Loading real data from {raw_dir}...")
    
    def read_files(directory):
        texts = []
        for filename in os.listdir(directory):
            if filename.endswith(".txt"):
                with open(os.path.join(directory, filename), "r", encoding="utf-8") as f:
                    texts.append(f.read())
        return texts

    texts_a = read_files(dir_a)
    texts_b = read_files(dir_b)

    if not texts_a or not texts_b:
        print("Warning: One or both raw data directories are empty. Falling back to mock.")
        return generate_mock_data()

    print(f"Loaded {len(texts_a)} files for {config.TEXT_A_LABEL} and {len(texts_b)} for {config.TEXT_B_LABEL}.")

    dataset = DatasetDict({
        config.TEXT_A_LABEL: Dataset.from_dict({"text": texts_a}),
        config.TEXT_B_LABEL: Dataset.from_dict({"text": texts_b})
    })

    if not os.path.exists(config.DATASET_PATH):
        os.makedirs(config.DATASET_PATH)
        
    dataset.save_to_disk(config.DATASET_PATH)
    print(f"Processed dataset saved to {config.DATASET_PATH}")
    return dataset

if __name__ == "__main__":
    # Prioritize real data if directories exist, otherwise generate mock
    load_from_raw_files()
