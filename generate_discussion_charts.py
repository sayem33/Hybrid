"""
Generate visualizations for Discussion chapter.
Creates 2 additional figures for enhanced visual impact.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Set publication-quality style
plt.style.use('seaborn-v0_8-paper')
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10

# Consistent color scheme
colors = {
    "Monolithic": "#1f77b4",
    "Multi-Agent": "#ff7f0e",
    "Hybrid": "#2ca02c",
    "Fine-Tuned": "#d62728",
    "RAG": "#9467bd",
}

architectures = ['Monolithic', 'RAG', 'Fine-Tuned', 'Multi-Agent', 'Hybrid']

# Data
llm_scores = [7.414, 6.525, 7.071, 8.537, 7.767]
meteor = [0.281, 0.245, 0.210, 0.151, 0.283]
bertscore = [0.837, 0.828, 0.822, 0.807, 0.841]
rouge1 = [0.153, 0.107, 0.151, 0.154, 0.235]

# Cost data (from Table 5.1)
cost_per_test = [0.0053, 0.0059, 0.0087, 0.0198, 0.0028]
latency = [5.37, 5.31, 3.72, 21.59, 3.07]

# ============================================================================
# FIGURE 1: Metric Misalignment - Ranking Comparison
# ============================================================================
fig, ax = plt.subplots(figsize=(12, 7))

# Calculate rankings (1 = best, 5 = worst)
def get_rankings(values, reverse=True):
    """Get rankings where 1 is best."""
    sorted_indices = np.argsort(values)
    if reverse:
        sorted_indices = sorted_indices[::-1]
    rankings = np.empty_like(sorted_indices)
    rankings[sorted_indices] = np.arange(1, len(values) + 1)
    return rankings

llm_ranks = get_rankings(llm_scores)
meteor_ranks = get_rankings(meteor)
bertscore_ranks = get_rankings(bertscore)
rouge1_ranks = get_rankings(rouge1)

# Create dataframe for easier plotting
df = pd.DataFrame({
    'Architecture': architectures,
    'LLM Judge': llm_ranks,
    'METEOR': meteor_ranks,
    'BERTScore': bertscore_ranks,
    'ROUGE-1': rouge1_ranks
})

# Plot
x_pos = np.arange(len(architectures))
width = 0.2

bars1 = ax.bar(x_pos - 1.5*width, df['LLM Judge'], width, 
               label='LLM Judge (Quality)', color='#e74c3c', alpha=0.8, edgecolor='black')
bars2 = ax.bar(x_pos - 0.5*width, df['METEOR'], width, 
               label='METEOR', color='#f39c12', alpha=0.8, edgecolor='black')
bars3 = ax.bar(x_pos + 0.5*width, df['BERTScore'], width, 
               label='BERTScore', color='#9b59b6', alpha=0.8, edgecolor='black')
bars4 = ax.bar(x_pos + 1.5*width, df['ROUGE-1'], width, 
               label='ROUGE-1', color='#3498db', alpha=0.8, edgecolor='black')

ax.set_xlabel('Architecture', fontweight='bold')
ax.set_ylabel('Rank (1 = Best, 5 = Worst)', fontweight='bold')
ax.set_title('Systematic Misalignment: Quality Rankings vs Similarity Rankings\n(Lower bars are better)', 
             fontweight='bold', pad=20)
ax.set_xticks(x_pos)
ax.set_xticklabels(architectures, rotation=15, ha='right')
ax.set_ylim(0, 5.5)
ax.set_yticks([1, 2, 3, 4, 5])
ax.invert_yaxis()  # Invert so rank 1 is at top
ax.legend(loc='upper right', framealpha=0.9, ncol=2)
ax.grid(axis='y', alpha=0.3, linestyle='--')

# Add annotations for key misalignments
# Multi-Agent: Best quality (rank 1), worst similarity (rank 5 in METEOR)
ax.annotate('', xy=(3 - 0.5*width, 5), xytext=(3 - 1.5*width, 1),
            arrowprops=dict(arrowstyle='<->', color='red', lw=2, linestyle='--'))
ax.text(3, 3.2, 'Rank Gap:\n4 positions', ha='center', va='center',
        fontsize=9, fontweight='bold', color='red',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7))

# Hybrid: Good quality (rank 2), best similarity (rank 1 in all)
ax.annotate('Consistent\nPerformer', xy=(4 + 1.5*width, 1), xytext=(4.5, 0.3),
            arrowprops=dict(arrowstyle='->', color='green', lw=2),
            fontsize=9, fontweight='bold', color='green',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.7))

plt.tight_layout()
plt.savefig('fig_discussion_ranking_misalignment.png', bbox_inches='tight')
print("[OK] Generated: fig_discussion_ranking_misalignment.png")
plt.close()

# ============================================================================
# FIGURE 2: Cost-Efficiency Frontier (Pareto Analysis)
# ============================================================================
fig, ax = plt.subplots(figsize=(11, 8))

# Normalize latency for bubble size (invert so faster = bigger)
max_latency = max(latency)
bubble_sizes = [(max_latency - l) * 50 + 100 for l in latency]

# Plot each architecture
for i, arch in enumerate(architectures):
    ax.scatter(cost_per_test[i], llm_scores[i], 
              s=bubble_sizes[i], c=colors[arch], 
              alpha=0.6, edgecolors='black', linewidth=2,
              label=arch)
    
    # Add labels with offset
    offset_x = 0.0005 if arch not in ['Multi-Agent', 'RAG'] else -0.002
    offset_y = 0.15 if arch not in ['Fine-Tuned', 'Monolithic'] else -0.2
    
    ax.annotate(f'{arch}\n({latency[i]:.1f}s)', 
               (cost_per_test[i], llm_scores[i]),
               xytext=(cost_per_test[i] + offset_x, llm_scores[i] + offset_y),
               fontsize=9, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                        edgecolor=colors[arch], alpha=0.8, linewidth=1.5),
               ha='center')

ax.set_xlabel('Cost per Test (USD)', fontweight='bold')
ax.set_ylabel('LLM Judge Score (Quality)', fontweight='bold')
ax.set_title('Cost-Efficiency Frontier: Quality vs Cost Trade-off\n(Bubble size = Speed; Larger = Faster)', 
             fontweight='bold', pad=20)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_xlim(0.001, 0.022)
ax.set_ylim(6.3, 8.8)

# Identify Pareto frontier (architectures that are not dominated)
# An architecture is dominated if another is both cheaper AND better quality
pareto_indices = []
for i in range(len(architectures)):
    is_dominated = False
    for j in range(len(architectures)):
        if i != j:
            # Check if j dominates i (cheaper AND better quality)
            if cost_per_test[j] <= cost_per_test[i] and llm_scores[j] >= llm_scores[i]:
                if cost_per_test[j] < cost_per_test[i] or llm_scores[j] > llm_scores[i]:
                    is_dominated = True
                    break
    if not is_dominated:
        pareto_indices.append(i)

# Draw Pareto frontier
pareto_points = [(cost_per_test[i], llm_scores[i]) for i in pareto_indices]
pareto_points_sorted = sorted(pareto_points, key=lambda x: x[0])
pareto_x = [p[0] for p in pareto_points_sorted]
pareto_y = [p[1] for p in pareto_points_sorted]

ax.plot(pareto_x, pareto_y, 'g--', linewidth=2.5, alpha=0.7, 
        label='Pareto Frontier\n(Optimal Trade-offs)', zorder=1)

# Highlight Pareto optimal architectures
for i in pareto_indices:
    ax.scatter(cost_per_test[i], llm_scores[i], 
              s=bubble_sizes[i] + 100, facecolors='none', 
              edgecolors='gold', linewidth=3, zorder=3)

# Add regions
ax.fill_between([0.001, 0.006], 6.3, 8.8, alpha=0.1, color='green', 
                label='Low Cost Zone')
ax.fill_between([0.006, 0.022], 8.0, 8.8, alpha=0.1, color='blue', 
                label='High Quality Zone')

# Add sweet spot annotation for Hybrid
ax.annotate('Sweet Spot:\nBest Value', 
           xy=(cost_per_test[4], llm_scores[4]),
           xytext=(0.008, 8.5),
           arrowprops=dict(arrowstyle='->', color='darkgreen', lw=3),
           fontsize=11, fontweight='bold', color='darkgreen',
           bbox=dict(boxstyle='round,pad=0.6', facecolor='lightgreen', 
                    edgecolor='darkgreen', alpha=0.9, linewidth=2))

# Add dominated region annotation
ax.text(0.015, 6.7, 'Dominated Region\n(Higher cost, lower quality)', 
        ha='center', va='center', fontsize=9, style='italic',
        bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.3))

# Legend with bubble size explanation
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', 
           markersize=15, label='Fast (< 5s)', markeredgecolor='black'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', 
           markersize=10, label='Medium (5-10s)', markeredgecolor='black'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', 
           markersize=5, label='Slow (> 20s)', markeredgecolor='black'),
]

# Add architecture legend
for arch in architectures:
    legend_elements.append(
        Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[arch],
               markersize=8, label=arch, markeredgecolor='black')
    )

ax.legend(handles=legend_elements, loc='lower right', 
         framealpha=0.95, ncol=2, fontsize=9)

plt.tight_layout()
plt.savefig('fig_discussion_cost_efficiency_frontier.png', bbox_inches='tight')
print("[OK] Generated: fig_discussion_cost_efficiency_frontier.png")
plt.close()

# ============================================================================
# BONUS FIGURE 3: Architecture Selection Decision Tree
# ============================================================================
fig, ax = plt.subplots(figsize=(12, 8))
ax.axis('off')

# Create decision tree visualization
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

def draw_box(ax, x, y, width, height, text, color, fontsize=10):
    """Draw a decision box."""
    box = FancyBboxPatch((x - width/2, y - height/2), width, height,
                         boxstyle="round,pad=0.1", 
                         facecolor=color, edgecolor='black', 
                         linewidth=2, alpha=0.8)
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', 
           fontsize=fontsize, fontweight='bold', wrap=True)

def draw_arrow(ax, x1, y1, x2, y2, label=''):
    """Draw an arrow between boxes."""
    arrow = FancyArrowPatch((x1, y1), (x2, y2),
                           arrowstyle='->', mutation_scale=20,
                           linewidth=2, color='black')
    ax.add_patch(arrow)
    if label:
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mid_x + 0.3, mid_y, label, fontsize=9, 
               style='italic', bbox=dict(boxstyle='round', 
               facecolor='white', alpha=0.8))

# Root node
draw_box(ax, 5, 9, 2.5, 0.8, 'What is your\nprimary constraint?', 'lightblue', 11)

# Level 1 - Constraints
draw_box(ax, 2, 7, 1.8, 0.7, 'Budget\nLimited', 'lightyellow')
draw_box(ax, 5, 7, 1.8, 0.7, 'Speed\nCritical', 'lightyellow')
draw_box(ax, 8, 7, 1.8, 0.7, 'Quality\nMaximum', 'lightyellow')

draw_arrow(ax, 4.2, 8.6, 2.5, 7.35, 'Cost')
draw_arrow(ax, 5, 8.6, 5, 7.35, 'Latency')
draw_arrow(ax, 5.8, 8.6, 7.5, 7.35, 'Quality')

# Level 2 - Recommendations
draw_box(ax, 2, 5, 1.8, 0.7, 'HYBRID\n$0.0028/test', colors['Hybrid'], 10)
draw_box(ax, 5, 5, 1.8, 0.7, 'HYBRID\n3.07s', colors['Hybrid'], 10)
draw_box(ax, 8, 5, 1.8, 0.7, 'MULTI-AGENT\n8.57/10', colors['Multi-Agent'], 10)

draw_arrow(ax, 2, 6.65, 2, 5.35)
draw_arrow(ax, 5, 6.65, 5, 5.35)
draw_arrow(ax, 8, 6.65, 8, 5.35)

# Level 3 - Task-specific refinements
draw_box(ax, 0.8, 3, 1.5, 0.6, 'Summaries?\nMonolithic', colors['Monolithic'], 9)
draw_box(ax, 3.2, 3, 1.5, 0.6, 'Quizzes?\nFine-Tuned', colors['Fine-Tuned'], 9)
draw_box(ax, 5.5, 3, 1.5, 0.6, 'Real-time?\nHybrid', colors['Hybrid'], 9)
draw_box(ax, 8, 3, 1.5, 0.6, 'Offline?\nMulti-Agent', colors['Multi-Agent'], 9)

draw_arrow(ax, 1.5, 4.65, 1.2, 3.3, 'Task\nType')
draw_arrow(ax, 2.5, 4.65, 2.8, 3.3, 'Task\nType')
draw_arrow(ax, 5, 4.65, 5.2, 3.3, 'Context')
draw_arrow(ax, 8, 4.65, 8, 3.3, 'Context')

# Bottom - Default recommendation
draw_box(ax, 5, 1, 3, 0.8, 'DEFAULT RECOMMENDATION:\nHybrid Architecture', 
         colors['Hybrid'], 12)

# Add title
ax.text(5, 10.5, 'Architecture Selection Decision Guide', 
       ha='center', fontsize=14, fontweight='bold')

# Add note
ax.text(5, 0.2, 'Note: Hybrid offers best balance across all scenarios', 
       ha='center', fontsize=9, style='italic',
       bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

ax.set_xlim(0, 10)
ax.set_ylim(0, 11)

plt.tight_layout()
plt.savefig('fig_discussion_decision_tree.png', bbox_inches='tight')
print("[OK] Generated: fig_discussion_decision_tree.png")
plt.close()

print("\n" + "="*60)
print("[SUCCESS] All 3 discussion figures generated!")
print("="*60)
print("\nFigures created:")
print("1. fig_discussion_ranking_misalignment.png")
print("   - Shows ranking reversals between quality and similarity")
print("   - Use in Section 5.1.4 (Why Automated Metrics Fail)")
print("\n2. fig_discussion_cost_efficiency_frontier.png")
print("   - Pareto frontier analysis with bubble chart")
print("   - Use in Section 5.2 (Cost-Benefit Analysis)")
print("\n3. fig_discussion_decision_tree.png (BONUS)")
print("   - Visual decision guide for architecture selection")
print("   - Use in Section 5.3 (Practical Deployment Recommendations)")
print("\nAll figures are publication-quality (300 DPI)")

