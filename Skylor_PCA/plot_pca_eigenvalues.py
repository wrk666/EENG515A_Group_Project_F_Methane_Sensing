import csv
import numpy as np
import matplotlib.pyplot as plt
import main

noiseLevels = [0.01, 0.05, 0.1]
windowSize = 21
selectedComponents = 15

colors = ['blue', 'orange', 'green']
print('Program is currently running...', flush=True)

fig, axes = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True)
orginalNoise = main.NOISE_SIGMA_PPM

try:
    with open('pca_eigenvalues.csv', 'w', newline='') as file:
        write = csv.writer(file)
        write.writerow(['noise_ppm', 'component', 'eigenvalue_ppm_squared', 
                        'explained_variance_ratio', 'cumulative_explained_variance'])

        for noise, color, in zip(noiseLevels, colors):
            main.NOISE_SIGMA_PPM = noise
            train = main.make_training_flights(seed=1)
            denoiser = main.WindowPCADenoiser(train, window=windowSize, n_components=windowSize)

            eigenvalues = denoiser.pca.explained_variance_
            explained_variance_ratio = denoiser.pca.explained_variance_ratio_
            cumulative_explained_variance = np.cumsum(explained_variance_ratio)

            comp = np.arange(1, len(eigenvalues) + 1)

            for component in range(len(eigenvalues)):
                write.writerow([
                    noise, comp[component], eigenvalues[component], 
                    explained_variance_ratio[component], cumulative_explained_variance[component]
                ])

            axes[0].plot(comp, eigenvalues, marker='o', color=color, label=f'Noise {noise:.2f} ppm')
            axes[1].plot(comp, cumulative_explained_variance * 100, marker='o', color=color, label=f'Noise {noise:.2f} ppm')

            print(f"Noise {noise:.2f} ppm: Cumulative explained variance for {selectedComponents} components: {cumulative_explained_variance[selectedComponents-1]*100:.2f}%")

finally:
    main.NOISE_SIGMA_PPM = orginalNoise

axes[0].set_title('Training-Window Eigenvalue Spectrum')
axes[0].set_xlabel('PCA Component')
axes[0].set_ylabel('Covariance Eigenvalue (ppm²)')
axes[0].set_yscale('log')

axes[1].set_title('Cumulative Explained Variance')
axes[1].set_xlabel('PCA Component')
axes[1].set_ylabel('Cumulative Explained Variance (%)')
axes[1].set_ylim(0, 100)

for ax in axes:
    ax.axvline(selectedComponents, color='black', linewidth=1.3, linestyle='--', label='Validation-selected k = 15')

    ax.set_xticks([1, 5, 10, 15, 21])
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=10)

fig.supxlabel('21-measurement training windows. The dashed line indicates the selected number of components by validation emission error.', fontsize=10)
fig.savefig('pca_eigenvalues_analysis.png', dpi=300)
fig.savefig('pca_eigenvalues_analysis.pdf')

print('Program has completed successfully.', flush=True)

plt.show()