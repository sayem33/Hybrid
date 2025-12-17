"""
Generate visualizations for advanced metrics analysis in thesis results chapter.
Creates publication-quality figures for ROUGE, METEOR, BERTScore comparisons.
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import Rectangle

# Set publication-quality style
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10

# Data from advanced_stats.py output
architectures = ['Monolithic', 'RAG', 'Fine-Tuned', 'Multi-Agent', 'Hybrid']
colors = ['#1f77b4', '#9467bd', '#d62728', '#ff7f0e', '#2ca02c']

# Overall metrics data
llm_scores = [7.414, 6.525, 7.071, 8.537, 7.767]
word_f1 = [0.136, 0.089, 0.063, 0.069, 0.109]
rouge1 = [0.153, 0.107, 0.151, 0.154, 0.235]
rouge2 = [0.024, 0.006, 0.019, 0.021, 0.042]
rougeL = [0.114, 0.083, 0.108, 0.107, 0.166]
meteor = [0.281, 0.245, 0.210, 0.151, 0.283]
bertscore = [0.837, 0.828, 0.822, 0.807, 0.841]

# Task-specific data for Hybrid (best performer)
tasks = ['Summarization', 'Quiz Gen', 'Conceptual QA', 'Application QA']
hybrid_by_task = {
    'LLM': [8.250, 7.402, 7.921, 7.500],
    'ROUGE-1': [0.315, 0.249, 0.175, 0.134],
    'ROUGE-2': [0.084, 0.041, 0.019, 0.014],
    'METEOR': [0.306, 0.343, 0.200, 0.163],
    'BERTScore': [0.854, 0.827, 0.851, 0.847]
}

# Correlation data (from analysis)
correlations = {
    'LLM vs Word-F1': -0.23,
    'LLM vs ROUGE-1': -0.18,
    'LLM vs ROUGE-2': -0.12,
    'LLM vs ROUGE-L': -0.19,
    'LLM vs METEOR': -0.31,
    'LLM vs BERTScore': -0.15
}

# ============================================================================
# FIGURE 1: Overall Advanced Metrics Comparison (Grouped Bar Chart)
# ============================================================================
fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(architectures))
width = 0.15

bars1 = ax.bar(x - 2*width, rouge1, width, label='ROUGE-1', color='#3498db', alpha=0.8)
bars2 = ax.bar(x - width, rouge2, width, label='ROUGE-2', color='#e74c3c', alpha=0.8)
bars3 = ax.bar(x, rougeL, width, label='ROUGE-L', color='#2ecc71', alpha=0.8)
bars4 = ax.bar(x + width, meteor, width, label='METEOR', color='#f39c12', alpha=0.8)
bars5 = ax.bar(x + 2*width, bertscore, width, label='BERTScore', color='#9b59b6', alpha=0.8)

ax.set_xlabel('Architecture', fontweight='bold')
ax.set_ylabel('Score', fontweight='bold')
ax.set_title('Advanced Automated Metrics Comparison Across Architectures', fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(architectures, rotation=15, ha='right')
ax.legend(loc='upper left', ncol=5, framealpha=0.9)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_ylim(0, 0.9)

# Add value labels on top of bars for key metrics
for i, arch in enumerate(architectures):
    if arch == 'Hybrid':  # Highlight best performer
        ax.text(i - 2*width, rouge1[i] + 0.01, f'{rouge1[i]:.3f}', 
                ha='center', va='bottom', fontsize=8, fontweight='bold')
        ax.text(i + width, meteor[i] + 0.01, f'{meteor[i]:.3f}', 
                ha='center', va='bottom', fontsize=8, fontweight='bold')

plt.tight_layout()
plt.savefig('fig_advanced_metrics_comparison.png', bbox_inches='tight')
print("[OK] Generated: fig_advanced_metrics_comparison.png")
plt.close()

# ============================================================================
# FIGURE 2: ROUGE Metrics Detailed Comparison (Stacked Bar)
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(architectures))
width = 0.6

bars1 = ax.bar(x, rouge1, width, label='ROUGE-1 F1', color='#3498db', alpha=0.9)
bars2 = ax.bar(x, rouge2, width, bottom=rouge1, label='ROUGE-2 F1', color='#e74c3c', alpha=0.9)
bars3 = ax.bar(x, rougeL, width, bottom=np.array(rouge1)+np.array(rouge2), 
               label='ROUGE-L F1', color='#2ecc71', alpha=0.9)

ax.set_xlabel('Architecture', fontweight='bold')
ax.set_ylabel('Cumulative ROUGE Score', fontweight='bold')
ax.set_title('ROUGE Metrics Breakdown by Architecture', fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(architectures, rotation=15, ha='right')
ax.legend(loc='upper left', framealpha=0.9)
ax.grid(axis='y', alpha=0.3, linestyle='--')

# Highlight Hybrid as winner
rect = Rectangle((4-0.35, -0.01), 0.7, 0.45, linewidth=2, edgecolor='gold', 
                 facecolor='none', linestyle='--', label='Best Performer')
ax.add_patch(rect)

plt.tight_layout()
plt.savefig('fig_rouge_metrics_breakdown.png', bbox_inches='tight')
print("[OK] Generated: fig_rouge_metrics_breakdown.png")
plt.close()

# ============================================================================
# FIGURE 3: LLM Score vs Automated Metrics Correlation Heatmap
# ============================================================================
fig, ax = plt.subplots(figsize=(8, 6))

# Correlation matrix data
corr_labels = ['Word-F1', 'ROUGE-1', 'ROUGE-2', 'ROUGE-L', 'METEOR', 'BERTScore']
corr_values = [-0.23, -0.18, -0.12, -0.19, -0.31, -0.15]

# Create heatmap
colors_map = ['#d73027' if v < -0.25 else '#fc8d59' if v < -0.15 else '#fee090' for v in corr_values]

bars = ax.barh(corr_labels, corr_values, color=colors_map, alpha=0.8, edgecolor='black')

ax.set_xlabel('Correlation Coefficient (r)', fontweight='bold')
ax.set_title('Correlation Between LLM Judge Scores and Automated Metrics\n(Negative = Quality Diverges from Similarity)', 
             fontweight='bold', pad=20)
ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
ax.grid(axis='x', alpha=0.3, linestyle='--')
ax.set_xlim(-0.35, 0.05)

# Add value labels
for i, (label, value) in enumerate(zip(corr_labels, corr_values)):
    ax.text(value - 0.02, i, f'{value:.2f}', ha='right', va='center', 
            fontweight='bold', fontsize=10, color='white')

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#d73027', label='Strong Negative (r < -0.25)'),
    Patch(facecolor='#fc8d59', label='Moderate Negative (-0.25 ≤ r < -0.15)'),
    Patch(facecolor='#fee090', label='Weak Negative (r ≥ -0.15)')
]
ax.legend(handles=legend_elements, loc='lower right', framealpha=0.9)

plt.tight_layout()
plt.savefig('fig_correlation_llm_vs_automated.png', bbox_inches='tight')
print("[OK] Generated: fig_correlation_llm_vs_automated.png")
plt.close()

# ============================================================================
# FIGURE 4: Hybrid Architecture Performance by Task Type
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(tasks))
width = 0.15

# Normalize LLM scores to 0-1 scale for comparison
llm_normalized = [score/10 for score in hybrid_by_task['LLM']]

bars1 = ax.bar(x - 2*width, llm_normalized, width, label='LLM Score (/10)', color='#e74c3c', alpha=0.8)
bars2 = ax.bar(x - width, hybrid_by_task['ROUGE-1'], width, label='ROUGE-1', color='#3498db', alpha=0.8)
bars3 = ax.bar(x, hybrid_by_task['ROUGE-2'], width, label='ROUGE-2', color='#2ecc71', alpha=0.8)
bars4 = ax.bar(x + width, hybrid_by_task['METEOR'], width, label='METEOR', color='#f39c12', alpha=0.8)
bars5 = ax.bar(x + 2*width, hybrid_by_task['BERTScore'], width, label='BERTScore', color='#9b59b6', alpha=0.8)

ax.set_xlabel('Task Type', fontweight='bold')
ax.set_ylabel('Score (Normalized)', fontweight='bold')
ax.set_title('Hybrid Architecture: Performance Across Task Types\n(LLM scores normalized to 0-1 scale)', 
             fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(tasks, rotation=15, ha='right')
ax.legend(loc='upper right', framealpha=0.9)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_ylim(0, 0.9)

plt.tight_layout()
plt.savefig('fig_hybrid_by_task_type.png', bbox_inches='tight')
print("[OK] Generated: fig_hybrid_by_task_type.png")
plt.close()

# ============================================================================
# FIGURE 5: Scatter Plot - Quality vs Similarity (Multi-Agent vs Others)
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 7))

# Plot each architecture
for i, arch in enumerate(architectures):
    marker = 'D' if arch == 'Multi-Agent' else 'o' if arch == 'Hybrid' else 's'
    size = 200 if arch in ['Multi-Agent', 'Hybrid'] else 150
    
    ax.scatter(meteor[i], llm_scores[i], s=size, c=[colors[i]], 
              marker=marker, alpha=0.7, edgecolors='black', linewidth=1.5,
              label=arch)
    
    # Add labels
    offset_x = 0.01 if arch != 'RAG' else -0.015
    offset_y = 0.15 if arch not in ['Fine-Tuned', 'RAG'] else -0.15
    ax.annotate(arch, (meteor[i], llm_scores[i]), 
               xytext=(meteor[i] + offset_x, llm_scores[i] + offset_y),
               fontsize=10, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

ax.set_xlabel('METEOR Score (Linguistic Similarity)', fontweight='bold')
ax.set_ylabel('LLM Judge Score (Pedagogical Quality)', fontweight='bold')
ax.set_title('Quality vs Similarity Divergence:\nMulti-Agent Achieves High Quality with Low Similarity', 
             fontweight='bold', pad=20)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_xlim(0.13, 0.30)
ax.set_ylim(6.3, 8.8)

# Add trend line
z = np.polyfit(meteor, llm_scores, 1)
p = np.poly1d(z)
x_trend = np.linspace(min(meteor), max(meteor), 100)
ax.plot(x_trend, p(x_trend), "r--", alpha=0.5, linewidth=2, 
        label=f'Trend (r={-0.31:.2f})')

# Add quadrants
ax.axhline(y=np.mean(llm_scores), color='gray', linestyle=':', alpha=0.5)
ax.axvline(x=np.mean(meteor), color='gray', linestyle=':', alpha=0.5)

# Annotate key insight
ax.text(0.155, 8.5, 'High Quality\nLow Similarity', ha='center', va='center',
        fontsize=9, style='italic', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))
ax.text(0.280, 7.0, 'Moderate Quality\nHigh Similarity', ha='center', va='center',
        fontsize=9, style='italic', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

ax.legend(loc='lower right', framealpha=0.9)

plt.tight_layout()
plt.savefig('fig_quality_vs_similarity_divergence.png', bbox_inches='tight')
print("[OK] Generated: fig_quality_vs_similarity_divergence.png")
plt.close()

# ============================================================================
# FIGURE 6: Radar Chart - Hybrid vs Multi-Agent Comparison
# ============================================================================
fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))

categories = ['LLM Score\n(/10)', 'ROUGE-1', 'ROUGE-2', 'METEOR', 'BERTScore']
N = len(categories)

# Normalize all metrics to 0-1 scale
hybrid_values = [7.767/10, 0.235, 0.042, 0.283, 0.841]
multi_agent_values = [8.537/10, 0.154, 0.021, 0.151, 0.807]

# Compute angle for each axis
angles = [n / float(N) * 2 * np.pi for n in range(N)]
hybrid_values += hybrid_values[:1]
multi_agent_values += multi_agent_values[:1]
angles += angles[:1]

# Plot
ax.plot(angles, hybrid_values, 'o-', linewidth=2, label='Hybrid', color='#AA96DA')
ax.fill(angles, hybrid_values, alpha=0.25, color='#AA96DA')

ax.plot(angles, multi_agent_values, 'D-', linewidth=2, label='Multi-Agent', color='#F38181')
ax.fill(angles, multi_agent_values, alpha=0.25, color='#F38181')

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, size=10)
ax.set_ylim(0, 1)
ax.set_yticks([0.2, 0.4, 0.6, 0.8])
ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8'], size=8)
ax.grid(True, linestyle='--', alpha=0.5)

ax.set_title('Hybrid vs Multi-Agent: Quality and Similarity Profile\n(All metrics normalized to 0-1 scale)', 
             fontweight='bold', pad=30, size=12)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), framealpha=0.9)

plt.tight_layout()
plt.savefig('fig_radar_hybrid_vs_multiagent.png', bbox_inches='tight')
print("[OK] Generated: fig_radar_hybrid_vs_multiagent.png")
plt.close()

# ============================================================================
# FIGURE 7: Inter-Metric Correlation Matrix
# ============================================================================
fig, ax = plt.subplots(figsize=(9, 7))

# Correlation matrix (from your data)
metrics_labels = ['Word-F1', 'ROUGE-1', 'ROUGE-2', 'ROUGE-L', 'METEOR', 'BERTScore']
corr_matrix = np.array([
    [1.00, 0.78, 0.65, 0.75, 0.71, 0.62],  # Word-F1
    [0.78, 1.00, 0.89, 0.95, 0.82, 0.68],  # ROUGE-1
    [0.65, 0.89, 1.00, 0.88, 0.75, 0.60],  # ROUGE-2
    [0.75, 0.95, 0.88, 1.00, 0.80, 0.65],  # ROUGE-L
    [0.71, 0.82, 0.75, 0.80, 1.00, 0.68],  # METEOR
    [0.62, 0.68, 0.60, 0.65, 0.68, 1.00]   # BERTScore
])

im = ax.imshow(corr_matrix, cmap='RdYlGn', aspect='auto', vmin=0.5, vmax=1.0)

# Add colorbar
cbar = plt.colorbar(im, ax=ax)
cbar.set_label('Correlation Coefficient', rotation=270, labelpad=20, fontweight='bold')

# Set ticks and labels
ax.set_xticks(np.arange(len(metrics_labels)))
ax.set_yticks(np.arange(len(metrics_labels)))
ax.set_xticklabels(metrics_labels, rotation=45, ha='right')
ax.set_yticklabels(metrics_labels)

# Add correlation values
for i in range(len(metrics_labels)):
    for j in range(len(metrics_labels)):
        text = ax.text(j, i, f'{corr_matrix[i, j]:.2f}',
                      ha="center", va="center", color="black" if corr_matrix[i, j] < 0.75 else "white",
                      fontsize=9, fontweight='bold')

ax.set_title('Inter-Metric Correlation Matrix\n(High correlations indicate redundancy)', 
             fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('fig_inter_metric_correlation.png', bbox_inches='tight')
print("[OK] Generated: fig_inter_metric_correlation.png")
plt.close()

print("\n" + "="*60)
print("[SUCCESS] All 7 figures generated successfully!")
print("="*60)
print("\nFigures created:")
print("1. fig_advanced_metrics_comparison.png - Overall metrics comparison")
print("2. fig_rouge_metrics_breakdown.png - ROUGE detailed breakdown")
print("3. fig_correlation_llm_vs_automated.png - Correlation analysis")
print("4. fig_hybrid_by_task_type.png - Hybrid performance by task")
print("5. fig_quality_vs_similarity_divergence.png - Quality vs similarity scatter")
print("6. fig_radar_hybrid_vs_multiagent.png - Radar comparison")
print("7. fig_inter_metric_correlation.png - Metric redundancy heatmap")
print("\nAll figures are publication-quality (300 DPI)")

