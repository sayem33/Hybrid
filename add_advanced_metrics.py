"""
Add Advanced Metrics (ROUGE, METEOR, BERTScore) to Test Results

Reads existing results files and adds ROUGE, METEOR, and BERTScore metrics
without re-running expensive API calls.

Usage:
    python add_advanced_metrics.py
    python add_advanced_metrics.py --files hybrid_results.json rag_results.json
    python add_advanced_metrics.py --all
"""

import json
import sys
import os
from typing import Dict, List, Any
from tqdm import tqdm

# Import metric libraries
try:
    from rouge_score import rouge_scorer
    from nltk.translate.meteor_score import meteor_score
    from nltk import word_tokenize
    import nltk
    from bert_score import score as bert_score
except ImportError as e:
    print("Error: Missing required libraries. Please install:")
    print("  pip install rouge-score nltk bert-score")
    print(f"\nSpecific error: {e}")
    sys.exit(1)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("Downloading NLTK data...")
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    print("Downloading punkt_tab...")
    nltk.download('punkt_tab', quiet=True)


def calculate_rouge(generated: str, reference: str) -> Dict[str, float]:
    """Calculate ROUGE scores (ROUGE-1, ROUGE-2, ROUGE-L)."""
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference, generated)
    
    return {
        'rouge1_f1': scores['rouge1'].fmeasure,
        'rouge1_precision': scores['rouge1'].precision,
        'rouge1_recall': scores['rouge1'].recall,
        'rouge2_f1': scores['rouge2'].fmeasure,
        'rouge2_precision': scores['rouge2'].precision,
        'rouge2_recall': scores['rouge2'].recall,
        'rougeL_f1': scores['rougeL'].fmeasure,
        'rougeL_precision': scores['rougeL'].precision,
        'rougeL_recall': scores['rougeL'].recall,
    }


def calculate_meteor(generated: str, reference: str) -> float:
    """Calculate METEOR score."""
    try:
        gen_tokens = word_tokenize(generated.lower())
        ref_tokens = word_tokenize(reference.lower())
        return meteor_score([ref_tokens], gen_tokens)
    except Exception as e:
        print(f"Warning: METEOR calculation failed: {e}")
        return 0.0


def calculate_bertscore_batch(generated_list: List[str], reference_list: List[str]) -> List[Dict[str, float]]:
    """Calculate BERTScore for a batch of texts (more efficient)."""
    try:
        P, R, F1 = bert_score(generated_list, reference_list, lang="en", verbose=False)
        
        results = []
        for p, r, f1 in zip(P.tolist(), R.tolist(), F1.tolist()):
            results.append({
                'bertscore_precision': p,
                'bertscore_recall': r,
                'bertscore_f1': f1
            })
        return results
    except Exception as e:
        print(f"Warning: BERTScore calculation failed: {e}")
        return [{'bertscore_precision': 0.0, 'bertscore_recall': 0.0, 'bertscore_f1': 0.0}] * len(generated_list)


def process_results_file(filename: str, batch_size: int = 10) -> bool:
    """Process a single results file and add advanced metrics."""
    
    if not os.path.exists(filename):
        print(f"⚠️  File not found: {filename}")
        return False
    
    print(f"\n📂 Processing: {filename}")
    
    # Load results
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            results = json.load(f)
    except json.JSONDecodeError as e:
        print(f"❌ Error parsing {filename}: {e}")
        return False
    
    if not results:
        print(f"⚠️  No results found in {filename}")
        return False
    
    print(f"   Found {len(results)} test cases")
    
    # Check if metrics already exist
    if results[0].get('advanced_metrics'):
        overwrite = input(f"   Advanced metrics already exist. Overwrite? (y/n): ").lower()
        if overwrite != 'y':
            print("   Skipped.")
            return False
    
    # Process in batches for BERTScore efficiency
    print("   Calculating metrics...")
    
    for i in tqdm(range(0, len(results), batch_size), desc="   Progress"):
        batch = results[i:i + batch_size]
        
        # Prepare batch data
        generated_list = []
        reference_list = []
        valid_indices = []
        
        for idx, result in enumerate(batch):
            generated = result.get('generated_output', '')
            reference = result.get('reference_answer', '')
            
            # Convert to string if needed
            if isinstance(generated, dict):
                generated = json.dumps(generated)
            if isinstance(reference, dict):
                reference = json.dumps(reference)
            
            # Skip if error or empty
            if result.get('error') or not generated or not reference:
                result['advanced_metrics'] = {
                    'rouge1_f1': 0.0,
                    'rouge2_f1': 0.0,
                    'rougeL_f1': 0.0,
                    'meteor': 0.0,
                    'bertscore_f1': 0.0
                }
                continue
            
            generated_list.append(str(generated))
            reference_list.append(str(reference))
            valid_indices.append(idx)
        
        # Calculate BERTScore for valid items in batch
        if valid_indices:
            bertscores = calculate_bertscore_batch(generated_list, reference_list)
            
            # Calculate ROUGE and METEOR for each valid item
            for j, idx in enumerate(valid_indices):
                result = batch[idx]
                generated = generated_list[j]
                reference = reference_list[j]
                
                # Calculate all metrics
                rouge_scores = calculate_rouge(generated, reference)
                meteor = calculate_meteor(generated, reference)
                bertscore = bertscores[j]
                
                # Add to result
                result['advanced_metrics'] = {
                    'rouge1_f1': rouge_scores['rouge1_f1'],
                    'rouge1_precision': rouge_scores['rouge1_precision'],
                    'rouge1_recall': rouge_scores['rouge1_recall'],
                    'rouge2_f1': rouge_scores['rouge2_f1'],
                    'rouge2_precision': rouge_scores['rouge2_precision'],
                    'rouge2_recall': rouge_scores['rouge2_recall'],
                    'rougeL_f1': rouge_scores['rougeL_f1'],
                    'rougeL_precision': rouge_scores['rougeL_precision'],
                    'rougeL_recall': rouge_scores['rougeL_recall'],
                    'meteor': meteor,
                    'bertscore_precision': bertscore['bertscore_precision'],
                    'bertscore_recall': bertscore['bertscore_recall'],
                    'bertscore_f1': bertscore['bertscore_f1']
                }
    
    # Save updated results
    backup_filename = filename.replace('.json', '_backup.json')
    try:
        # Create backup
        with open(backup_filename, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # Save updated file
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"   ✅ Updated {filename}")
        print(f"   📄 Backup saved to {backup_filename}")
        return True
    except Exception as e:
        print(f"   ❌ Error saving {filename}: {e}")
        return False


def print_summary_stats(filename: str):
    """Print summary statistics of advanced metrics."""
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            results = json.load(f)
    except:
        return
    
    # Calculate averages
    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []
    meteor_scores = []
    bertscore_scores = []
    
    for result in results:
        metrics = result.get('advanced_metrics', {})
        if metrics and not result.get('error'):
            rouge1_scores.append(metrics.get('rouge1_f1', 0))
            rouge2_scores.append(metrics.get('rouge2_f1', 0))
            rougeL_scores.append(metrics.get('rougeL_f1', 0))
            meteor_scores.append(metrics.get('meteor', 0))
            bertscore_scores.append(metrics.get('bertscore_f1', 0))
    
    if rouge1_scores:
        print(f"\n   📊 Average Scores:")
        print(f"      ROUGE-1:    {sum(rouge1_scores)/len(rouge1_scores):.4f}")
        print(f"      ROUGE-2:    {sum(rouge2_scores)/len(rouge2_scores):.4f}")
        print(f"      ROUGE-L:    {sum(rougeL_scores)/len(rougeL_scores):.4f}")
        print(f"      METEOR:     {sum(meteor_scores)/len(meteor_scores):.4f}")
        print(f"      BERTScore:  {sum(bertscore_scores)/len(bertscore_scores):.4f}")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Add advanced metrics to test results')
    parser.add_argument('--files', nargs='+', help='Specific result files to process')
    parser.add_argument('--all', action='store_true', help='Process all architecture result files')
    parser.add_argument('--batch-size', type=int, default=10, help='Batch size for BERTScore (default: 10)')
    
    args = parser.parse_args()
    
    # Determine which files to process
    if args.all:
        files = [
            'monolithic_results.json',
            'rag_results.json',
            'fine_tuned_results.json',
            'multi_agent_results.json',
            'hybrid_results.json'
        ]
    elif args.files:
        files = args.files
    else:
        # Default: process all available
        files = [
            'monolithic_results.json',
            'rag_results.json',
            'fine_tuned_results.json',
            'multi_agent_results.json',
            'hybrid_results.json'
        ]
    
    print("=" * 80)
    print("🔬 ADVANCED METRICS CALCULATOR")
    print("=" * 80)
    print("\nThis will add ROUGE, METEOR, and BERTScore to your results files.")
    print("Original files will be backed up with '_backup.json' suffix.")
    print("\nMetrics to be calculated:")
    print("  • ROUGE-1, ROUGE-2, ROUGE-L (n-gram overlap)")
    print("  • METEOR (semantic similarity with synonyms)")
    print("  • BERTScore (contextual embedding similarity)")
    
    # Process each file
    processed = 0
    for filename in files:
        if process_results_file(filename, args.batch_size):
            print_summary_stats(filename)
            processed += 1
    
    print("\n" + "=" * 80)
    print(f"✅ Processed {processed}/{len(files)} files successfully")
    print("=" * 80)
    
    if processed > 0:
        print("\n💡 Next steps:")
        print("   • Use quick_stats.py to view statistics")
        print("   • Use results_comparison.py to compare architectures")
        print("   • Advanced metrics are now in 'advanced_metrics' field")


if __name__ == "__main__":
    main()

