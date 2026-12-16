import csv
import numpy as np
import matplotlib.pyplot as plt

noiseLevels = [0.01, 0.05, 0.1]
windowLengths = [21, 41, 61]
componentCounts = [4, 9, 15]

all_results = {}
selectedSettings = {}

# Read the saved results from the CSV files for each noise level
for noise in noiseLevels:
    filename = f'pca_tuning_noise_{noise:.2f}.csv'
    with open(filename, newline='') as file:
        rows = list(csv.DictReader(file))

        for row in rows:
            row['window'] = int(row['window'])
            row['components'] = int(row['components'])
            row['seed'] = int(row['seed'])
            row['concentration_rmse_ppm'] = float(row['concentration_rmse_ppm'])
            row['emission_error_percent'] = float(row['emission_error_percent'])

        all_results[noise] = rows

# ------------------------------------------
# Figure 1: Validation Parameter Comparisons 
# ------------------------------------------

heatmaps = []
rawValidationErrors = []

for noise in noiseLevels:
    rows = all_results[noise]
    matrix = np.zeros((len(windowLengths), len(componentCounts)))

    for i, window in enumerate(windowLengths):
        for j, components in enumerate(componentCounts):
           errors = [
               row['emission_error_percent'] 
               for row in rows
               if row['stage'] == 'validation' 
               and row['window'] == window 
               and row['components'] == components 
               and row['method'] == 'PCA'
           ]
           if errors:
                matrix[i, j] = np.mean(errors)
           else:
                matrix[i, j] = np.nan  # Handle cases with no data

    ## Select using validation emission error
    bestRow, bestCol = np.unravel_index(np.argmin(matrix), matrix.shape)
    selectedSettings[noise] = (windowLengths[bestRow], componentCounts[bestCol])
    heatmaps.append(matrix)

    rawValidationErrors.append(np.mean([
        row['emission_error_percent']
        for row in rows
        if row['stage'] == 'validation' and row['method'] == 'Raw'
    ]))
# Shared scale comparing 3 heatmaps
maxError = max(matrix.max() for matrix in heatmaps)
fig, axes = plt.subplots(1, len(noiseLevels), figsize=(15, 5), constrained_layout=True)

for index, noise in enumerate(noiseLevels):
    ax = axes[index]
    matrix = heatmaps[index]
    plot = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=maxError)    
    ax.set_xticks(range(len(componentCounts)))
    ax.set_xticklabels(componentCounts)
    ax.set_yticks(range(len(windowLengths)))
    ax.set_yticklabels(windowLengths)

    ax.set_xlabel('Number of PCA Retained Components')
    ax.set_ylabel('Window Length')
    ax.set_title(f'Noise = {noise:.2f} ppm\n' 
                    f'Raw Validation Error = {rawValidationErrors[index]:.2f}%')

    bestWindow, bestComp = selectedSettings[noise]
    for i, window in enumerate(windowLengths):
        for j, components in enumerate(componentCounts):
            is_best = (window == bestWindow and components == bestComp)
            label = f"{matrix[i, j]:.2f}%" 
            if is_best:
                label += '\nSelected'

            text_color = 'white' if matrix[i, j] > maxError * 0.5 else "#07121E"
            ax.text(j, i, label, ha='center', va='center', color=text_color, fontsize=10, fontweight='bold' if is_best else 'normal')

fig.colorbar(plot, ax=axes, label='Mean ValidationEmission Error (%)', shrink=.85)
fig.suptitle('Window Length and Component Count Affect Emission Accuracy', fontsize=16)
fig.savefig('pca_validation_heatmaps.png', dpi=300)
fig.savefig('pca_validation_heatmaps.pdf')

# ------------------------------------------------------------
# Figure 2: Independent Test Results for Selected PCA Settings 
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True)

metrics = [('concentration_rmse_ppm', 'Concentration RMSE (ppm)'), ('emission_error_percent', 'Emission Error (%)')]
colors = {'Raw': 'blue', 'PCA': 'orange'}
x = np.arange(len(noiseLevels))
bar_width = 0.35

for ax, (metric_key, metric_label) in zip(axes, metrics):
    for methodIndex, method in enumerate(['Raw', 'PCA']):
        offset = (methodIndex - 0.5) * bar_width
        means = []
        measurements = []
        for noise in noiseLevels:
            rows = sorted([row for row in all_results[noise] if row['stage'] == 'test' and row['method'] == method], key=lambda row: row['seed'])
            
            if method == 'PCA':
                expect = selectedSettings[noise]

                if any(
                    row['window'] != expect[0] or row['components'] != expect[1]
                    for row in rows
                ):
                    raise ValueError(f"Unexpected PCA settings for noise {noise}: {expect}")

            values = [row[metric_key] for row in rows]
            measurements.append(values)
            means.append(np.mean(values))

        bars = ax.bar(x + offset, means, bar_width, label='Raw' if method == 'Raw' else 'Selected PCA', color=colors[method], alpha=0.86)

        # Dots show individual measurements
        for pos, vals in zip(x + offset, measurements):
            spread = np.linspace(-0.06, 0.06, len(vals))
            ax.scatter(pos + spread, vals, color='black', s=20, alpha=0.7)

        labels = [f'{value:.4f}' if metric_key == 'concentration_rmse_ppm' else f'{value:.2f}%' for value in means]
        ax.bar_label(bars, labels=labels, padding=3, fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels([f'{noise:.2f}' for noise in noiseLevels])
    ax.set_xlabel('Sensor-Noise Standard Deviation (ppm)')
    ax.set_ylabel(metric_label)
    ax.set_ylim(bottom=0)
    ax.margins(y=0.25)
    ax.grid(axis='y', linestyle='--', alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend()

axes[0].set_title('Concentration Reconstruction')
axes[1].set_title('Final Emission-Rate Estimation')

fig.supxlabel(
    'Bars: means; dots: three individual test runs per condition.\n'
    'One fixed simulated plume and flight; PCA settings selected from validation runs for each noise level.',
    fontsize=10)

fig.savefig('pca_test_comparison.png', dpi=300)
fig.savefig('pca_test_comparison.pdf')

print("Figures saved: pca_validation_heatmaps.png, pca_validation_heatmaps.pdf, pca_test_comparison.png, pca_test_comparison.pdf")

plt.show()