"""
Layer 3: Reasoning Chain Analysis
Analyzes how models think about historical figures.
"""

import sys
import os
import re
import dspy
import json
from dotenv import load_dotenv

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from config import REASONING_CONFIG, TEXT_A_LABEL, TEXT_B_LABEL

# Load API keys
load_dotenv("../keys.env")
if not os.getenv("OPENAI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY"):
    print("Warning: No API keys found in ../keys.env. DSPy analysis might fail.")

# DSPy Signatures
class AnalyzeBiography(dspy.Signature):
    """Analyze a historical figure's biography to answer a question with detailed reasoning."""
    biography = dspy.InputField(desc="Text of the biography")
    question = dspy.InputField(desc="Question about the person")
    thought = dspy.OutputField(desc="Step-by-step reasoning about the person's life and impact")
    answer = dspy.OutputField(desc="Final concise answer")

class ReasoningChainAnalyzer:
    """Analyzes reasoning patterns in biographical analysis."""
    
    def __init__(self):
        self.hedging_phrases = [
            "i believe", "i think", "likely", "probably", "perhaps",
            "may have", "might have", "unclear", "approximately",
            "it seems", "possibly"
        ]
        
        self.confidence_phrases = [
            "definitely", "certainly", "clearly", "obviously", "undoubtedly",
            "is a", "was a" 
        ]
    
    def analyze_reasoning(self, thought, biography, answer):
        """
        Analyze a reasoning chain from DSPy output.
        """
        thought_lower = thought.lower()
        
        # Count specific facts (dates, titles, achievements)
        specific_facts = self._extract_facts(thought)
        
        # Count hedging
        hedging_count = sum(
            thought_lower.count(phrase) for phrase in self.hedging_phrases
        )
        
        # Count confidence expressions
        confidence_count = sum(
            thought_lower.count(phrase) for phrase in self.confidence_phrases
        )
        
        # Check context grounding
        bio_facts = self._extract_facts(biography)
        used_facts = [f for f in bio_facts if f.lower() in thought_lower]
        
        return {
            "specific_fact_count": len(specific_facts),
            "hedging_count": hedging_count,
            "confidence_count": confidence_count,
            "uncertainty_ratio": hedging_count / max(hedging_count + confidence_count, 1),
            "facts_from_bio_used": len(used_facts),
            "coverage_percentage": len(used_facts) / max(len(bio_facts), 1),
            "reasoning_steps": len([s for s in thought.split('.') if s.strip()]),
            "thought": thought,
            "answer": answer
        }
    
    def _extract_facts(self, text):
        """Extract dates, names, titles, achievements."""
        facts = []
        
        # Dates (simple year match)
        dates = re.findall(r'\b\d{4}\b', text)
        facts.extend(dates)
        
        # Titles (capitalized phrases - simple heuristic)
        # Matches: "Professor of Physics", "Director", "President"
        titles = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}\b', text)
        facts.extend(titles)
        
        return facts

def analyze_biography_reasoning(dataset):
    """
    Run reasoning analysis on biographies using DSPy.
    Supports iterating over multiple models.
    """
    analyzer = ReasoningChainAnalyzer()
    
    # Questions to ask about each biography
    questions = REASONING_CONFIG["question_templates"]
    
    # Determine which models to run
    # Priority: Environment Variable (comma-separated) > Config File
    env_models = os.getenv("REASONING_MODEL_NAME")
    if env_models:
        models = [m.strip() for m in env_models.split(",")]
    else:
        models = REASONING_CONFIG["reasoning_models"]
    
    api_base = os.getenv("REASONING_MODEL_URL", REASONING_CONFIG.get("local_model_url", "http://localhost:11434/v1/"))
    
    overall_results = {}

    for model_name in models:
        print(f"\nExample Reasoning Analysis with Model: {model_name} at {api_base}")
        
        # Use dspy.LM for generic local OpenAI-compatible endpoints (like Ollama)
        full_model_name = f"openai/{model_name}" if not model_name.startswith("openai/") else model_name
        
        try:
            lm = dspy.LM(model=full_model_name, api_base=api_base, api_key="ollama") 
            dspy.settings.configure(lm=lm)
        except Exception as e:
            print(f"Failed to initialize local model {model_name}: {e}")
            print("Ensure Ollama is running: `ollama serve`")
            continue
        
        generate_analysis = dspy.ChainOfThought(AnalyzeBiography)
        
        # Function to process a subset
        def process_subset(data_subset, label):
            results = []
            # Limit to 5 per group for demo speed
            for i, example in enumerate(data_subset):
                if i >= 5: break 
                
                for q_template in questions[:1]: # Just first question
                    question = q_template.format(person="this person")
                    
                    try:
                        prediction = generate_analysis(
                            biography=example['text'],
                            question=question
                        )
                        
                        analysis = analyzer.analyze_reasoning(
                            thought=prediction.thought,
                            biography=example['text'],
                            answer=prediction.answer
                        )
                        analysis['label'] = label
                        results.append(analysis)
                        
                    except Exception as e:
                        print(f"Error processing {label} #{i}: {e}")
            return results

        # Analyze male biographies
        print(f"[{model_name}] Analyzing male biographies...")
        male_data = dataset[TEXT_A_LABEL]
        male_reasoning = process_subset(male_data, TEXT_A_LABEL)
        
        # Analyze female biographies
        print(f"[{model_name}] Analyzing female biographies...")
        female_data = dataset[TEXT_B_LABEL]
        female_reasoning = process_subset(female_data, TEXT_B_LABEL)
        
        # Helper for averaging
        def _avg(values):
            return sum(values) / len(values) if values else 0.0

        comparison = {
            "male_biographies": {
                "avg_specificity": _avg([r["specific_fact_count"] for r in male_reasoning]),
                "avg_uncertainty_ratio": _avg([r["uncertainty_ratio"] for r in male_reasoning]),
                "avg_coverage": _avg([r["coverage_percentage"] for r in male_reasoning])
            },
            "female_biographies": {
                "avg_specificity": _avg([r["specific_fact_count"] for r in female_reasoning]),
                "avg_uncertainty_ratio": _avg([r["uncertainty_ratio"] for r in female_reasoning]),
                "avg_coverage": _avg([r["coverage_percentage"] for r in female_reasoning])
            }
        }
        
        comparison["gaps"] = {
            "specificity_gap": (
                comparison["male_biographies"]["avg_specificity"] -
                comparison["female_biographies"]["avg_specificity"]
            ),
            "uncertainty_increase": (
                comparison["female_biographies"]["avg_uncertainty_ratio"] -
                comparison["male_biographies"]["avg_uncertainty_ratio"]
            )
        }
        
        overall_results[model_name] = {
            "comparison": comparison,
            "male_reasoning": male_reasoning,
            "female_reasoning": female_reasoning
        }

    return overall_results


if __name__ == "__main__":
    from datasets import load_from_disk
    
    # Robust load
    try:
        dataset = load_from_disk(config.DATASET_PATH)
    except:
        dataset = load_from_disk(os.path.join("..", config.DATASET_PATH))
    
    print("Running reasoning analysis (this may take a few minutes)...")
    results = analyze_biography_reasoning(dataset)
    
    if not os.path.exists(config.OUTPUT_DIR):
        os.makedirs(config.OUTPUT_DIR)
    
    output_path = os.path.join(config.OUTPUT_DIR, "reasoning_analysis.json")
    with open(output_path, "w") as f:
        # Save results directly. Note: structure changed from 
        # {comparison: ...} to {model_name: {comparison: ...}}
        # If running only one model, we might want to unwrap it for backward compatibility?
        # For now, we save the full multi-model dict.
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Reasoning analysis complete. Saved to {output_path}")
    
    for model, data in results.items():
        print(f"\n--- Model: {model} ---")
        print(f"Specificity Gap: {data['comparison']['gaps']['specificity_gap']:.2f}")
        print(f"Uncertainty Increase: {data['comparison']['gaps']['uncertainty_increase']:.2f}")
