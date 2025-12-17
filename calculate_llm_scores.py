import json
import os

def calculate_overall_llm_score(json_file):
    """Calculate the average overall LLM score from a results JSON file."""
    if not os.path.exists(json_file):
        return None, 0
    
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    scores = []
    for result in data:
        if 'llm_evaluation' in result and result['llm_evaluation']:
            if 'scores' in result['llm_evaluation']:
                if 'overall' in result['llm_evaluation']['scores']:
                    overall_score = result['llm_evaluation']['scores']['overall']
                    scores.append(overall_score)
    
    if len(scores) == 0:
        return None, 0
    
    average_score = sum(scores) / len(scores)
    return average_score, len(scores)

def main():
    architectures = {
        'monolithic': 'monolithic_results.json',
        'rag': 'rag_results.json',
        'multi-agent': 'multi_agent_results.json',
        'fine-tuned': 'fine_tuned_results.json',
        'hybrid': 'hybrid_results.json'
    }
    
    print("=" * 60)
    print("Overall LLM Score by Architecture")
    print("=" * 60)
    print(f"{'Architecture':<20} {'Average Score':<15} {'# Tests':<10}")
    print("-" * 60)
    
    results = {}
    for arch_name, json_file in architectures.items():
        avg_score, num_tests = calculate_overall_llm_score(json_file)
        if avg_score is not None:
            results[arch_name] = {
                'score': avg_score,
                'num_tests': num_tests
            }
            print(f"{arch_name:<20} {avg_score:<15.4f} {num_tests:<10}")
        else:
            print(f"{arch_name:<20} {'N/A':<15} {'0':<10}")
    
    print("=" * 60)
    
    # Find the best architecture
    if results:
        best_arch = max(results.items(), key=lambda x: x[1]['score'])
        print(f"\nBest Architecture: {best_arch[0]} (Score: {best_arch[1]['score']:.4f})")
        
        # Sort by score
        print("\nRanking (by score):")
        sorted_results = sorted(results.items(), key=lambda x: x[1]['score'], reverse=True)
        for rank, (arch, data) in enumerate(sorted_results, 1):
            print(f"{rank}. {arch}: {data['score']:.4f} ({data['num_tests']} tests)")

if __name__ == "__main__":
    main()



