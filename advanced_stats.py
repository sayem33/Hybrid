"""
Advanced Statistics Analyzer for APUOPE-RE Test Results

Analyzes results with ROUGE, METEOR, and BERTScore metrics.

Usage:
    python advanced_stats.py --input hybrid_results.json
    python advanced_stats.py --compare  # Compare all architectures
"""

import json
import sys
from datetime import datetime
from typing import Dict, List, Any
from collections import defaultdict

# Fix Windows console encoding
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


def load_results(filename: str) -> List[Dict]:
    """Load test results from JSON file."""
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"⚠️  {filename} not found!")
        return []
    except json.JSONDecodeError as e:
        print(f"❌ Error parsing {filename}: {e}")
        return []


def calculate_advanced_statistics(results: List[Dict]) -> Dict:
    """Calculate statistics including advanced metrics."""
    
    stats = {
        'total_tests': len(results),
        'succeeded': 0,
        'failed': 0,
        'llm_scores': [],
        'word_f1_scores': [],
        'rouge1_scores': [],
        'rouge2_scores': [],
        'rougeL_scores': [],
        'meteor_scores': [],
        'bertscore_scores': [],
        'by_task_type': defaultdict(lambda: {
            'count': 0,
            'llm_scores': [],
            'word_f1': [],
            'rouge1': [],
            'rouge2': [],
            'rougeL': [],
            'meteor': [],
            'bertscore': []
        })
    }
    
    for result in results:
        task_type = result.get('task_type', 'unknown')
        error = result.get('error')
        
        if error:
            stats['failed'] += 1
            continue
        
        stats['succeeded'] += 1
        
        # LLM evaluation scores
        llm_eval = result.get('llm_evaluation', {})
        if llm_eval and 'scores' in llm_eval:
            overall = llm_eval['scores'].get('overall')
            if overall is not None:
                stats['llm_scores'].append(overall)
                stats['by_task_type'][task_type]['llm_scores'].append(overall)
        
        # Automated metrics
        auto_metrics = result.get('automated_metrics', {})
        if auto_metrics:
            word_f1 = auto_metrics.get('word_f1', 0)
            stats['word_f1_scores'].append(word_f1)
            stats['by_task_type'][task_type]['word_f1'].append(word_f1)
        
        # Advanced metrics
        adv_metrics = result.get('advanced_metrics', {})
        if adv_metrics:
            rouge1 = adv_metrics.get('rouge1_f1', 0)
            rouge2 = adv_metrics.get('rouge2_f1', 0)
            rougeL = adv_metrics.get('rougeL_f1', 0)
            meteor = adv_metrics.get('meteor', 0)
            bertscore = adv_metrics.get('bertscore_f1', 0)
            
            stats['rouge1_scores'].append(rouge1)
            stats['rouge2_scores'].append(rouge2)
            stats['rougeL_scores'].append(rougeL)
            stats['meteor_scores'].append(meteor)
            stats['bertscore_scores'].append(bertscore)
            
            stats['by_task_type'][task_type]['rouge1'].append(rouge1)
            stats['by_task_type'][task_type]['rouge2'].append(rouge2)
            stats['by_task_type'][task_type]['rougeL'].append(rougeL)
            stats['by_task_type'][task_type]['meteor'].append(meteor)
            stats['by_task_type'][task_type]['bertscore'].append(bertscore)
        
        stats['by_task_type'][task_type]['count'] += 1
    
    return stats


def print_architecture_report(arch_name: str, stats: Dict):
    """Print report for a single architecture."""
    
    print(f"\n{'='*80}")
    print(f"📊 {arch_name.upper()} ARCHITECTURE")
    print(f"{'='*80}")
    
    total = stats['total_tests']
    succeeded = stats['succeeded']
    failed = stats['failed']
    
    print(f"\nTotal Tests:     {total}")
    print(f"✅ Succeeded:    {succeeded} ({succeeded/total*100:.1f}%)")
    print(f"❌ Failed:       {failed}")
    
    # Overall metrics
    print(f"\n{'─'*80}")
    print("📈 OVERALL METRICS")
    print(f"{'─'*80}")
    
    def avg(scores):
        return sum(scores) / len(scores) if scores else 0
    
    if stats['llm_scores']:
        print(f"LLM Judge (Overall):     {avg(stats['llm_scores']):.3f} / 10")
    
    if stats['word_f1_scores']:
        print(f"Word F1:                 {avg(stats['word_f1_scores']):.3f}")
    
    if stats['rouge1_scores']:
        print(f"\nROUGE-1 F1:              {avg(stats['rouge1_scores']):.3f}")
        print(f"ROUGE-2 F1:              {avg(stats['rouge2_scores']):.3f}")
        print(f"ROUGE-L F1:              {avg(stats['rougeL_scores']):.3f}")
    
    if stats['meteor_scores']:
        print(f"METEOR:                  {avg(stats['meteor_scores']):.3f}")
    
    if stats['bertscore_scores']:
        print(f"BERTScore F1:            {avg(stats['bertscore_scores']):.3f}")
    
    # By task type
    if stats['by_task_type']:
        print(f"\n{'─'*80}")
        print("📋 METRICS BY TASK TYPE")
        print(f"{'─'*80}")
        
        for task_type in sorted(stats['by_task_type'].keys()):
            task_stats = stats['by_task_type'][task_type]
            count = task_stats['count']
            
            print(f"\n{task_type.upper()} ({count} tests):")
            
            if task_stats['llm_scores']:
                print(f"  LLM Judge:     {avg(task_stats['llm_scores']):.3f}")
            if task_stats['word_f1']:
                print(f"  Word F1:       {avg(task_stats['word_f1']):.3f}")
            if task_stats['rouge1']:
                print(f"  ROUGE-1:       {avg(task_stats['rouge1']):.3f}")
            if task_stats['rouge2']:
                print(f"  ROUGE-2:       {avg(task_stats['rouge2']):.3f}")
            if task_stats['rougeL']:
                print(f"  ROUGE-L:       {avg(task_stats['rougeL']):.3f}")
            if task_stats['meteor']:
                print(f"  METEOR:        {avg(task_stats['meteor']):.3f}")
            if task_stats['bertscore']:
                print(f"  BERTScore:     {avg(task_stats['bertscore']):.3f}")


def compare_architectures(arch_results: Dict[str, List[Dict]]):
    """Compare all architectures side by side."""
    
    print(f"\n{'='*80}")
    print("🔬 ARCHITECTURE COMPARISON")
    print(f"{'='*80}")
    
    # Calculate stats for each architecture
    all_stats = {}
    for arch_name, results in arch_results.items():
        all_stats[arch_name] = calculate_advanced_statistics(results)
    
    # Comparison table
    print(f"\n{'Metric':<20} ", end='')
    for arch_name in all_stats.keys():
        print(f"{arch_name:<15}", end='')
    print()
    print('─' * (20 + 15 * len(all_stats)))
    
    def avg(scores):
        return sum(scores) / len(scores) if scores else 0
    
    metrics = [
        ('LLM Judge', 'llm_scores'),
        ('Word F1', 'word_f1_scores'),
        ('ROUGE-1', 'rouge1_scores'),
        ('ROUGE-2', 'rouge2_scores'),
        ('ROUGE-L', 'rougeL_scores'),
        ('METEOR', 'meteor_scores'),
        ('BERTScore', 'bertscore_scores')
    ]
    
    for metric_name, metric_key in metrics:
        print(f"{metric_name:<20} ", end='')
        values = []
        for arch_name in all_stats.keys():
            scores = all_stats[arch_name].get(metric_key, [])
            value = avg(scores)
            values.append(value)
            print(f"{value:>6.3f}{'':>9}", end='')
        print()
        
        # Highlight best
        if values:
            best_idx = values.index(max(values))
            arch_names = list(all_stats.keys())
            print(f"{'':20} {'👑 ' + arch_names[best_idx]}")
    
    print('─' * (20 + 15 * len(all_stats)))
    
    # Success rates
    print(f"\n{'Success Rate':<20} ", end='')
    for arch_name, stats in all_stats.items():
        rate = stats['succeeded'] / stats['total_tests'] * 100 if stats['total_tests'] > 0 else 0
        print(f"{rate:>6.1f}%{'':>8}", end='')
    print()


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze advanced metrics in test results')
    parser.add_argument('--input', type=str, help='Single result file to analyze')
    parser.add_argument('--compare', action='store_true', help='Compare all architectures')
    parser.add_argument('--output', type=str, help='Save report to file')
    
    args = parser.parse_args()
    
    if args.compare:
        # Load all architecture results
        arch_files = {
            'Monolithic': 'monolithic_results.json',
            'RAG': 'rag_results.json',
            'Fine-Tuned': 'fine_tuned_results.json',
            'Multi-Agent': 'multi_agent_results.json',
            'Hybrid': 'hybrid_results.json'
        }
        
        arch_results = {}
        for arch_name, filename in arch_files.items():
            results = load_results(filename)
            if results:
                arch_results[arch_name] = results
        
        if not arch_results:
            print("❌ No results files found!")
            return
        
        compare_architectures(arch_results)
        
    elif args.input:
        # Analyze single file
        results = load_results(args.input)
        if not results:
            return
        
        stats = calculate_advanced_statistics(results)
        arch_name = args.input.replace('_results.json', '').replace('.json', '')
        print_architecture_report(arch_name, stats)
    
    else:
        # Default: analyze all available
        arch_files = {
            'Monolithic': 'monolithic_results.json',
            'RAG': 'rag_results.json',
            'Fine-Tuned': 'fine_tuned_results.json',
            'Multi-Agent': 'multi_agent_results.json',
            'Hybrid': 'hybrid_results.json'
        }
        
        for arch_name, filename in arch_files.items():
            results = load_results(filename)
            if results:
                stats = calculate_advanced_statistics(results)
                print_architecture_report(arch_name, stats)


if __name__ == "__main__":
    main()

