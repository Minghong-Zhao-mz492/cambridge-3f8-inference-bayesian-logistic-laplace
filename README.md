# Bayesian logistic regression with a Laplace approximation

Cambridge 3F8 Inference · Binary classification · Python, NumPy, SciPy and Matplotlib

How does uncertainty in the fitted weights affect the class probability at a new point? This project fits logistic regression on radial basis functions (RBFs) and compares predictions at the most probable weights with predictions that account for a Gaussian approximation to their posterior.

| Predictive contours | Hyperparameter search |
| --- | --- |
| ![Class observations and probability contours from the Laplace approximation](figures/laplace_contour1.png) | ![Approximate log evidence across RBF length scales and feature amplitudes](figures/heatmap_evidence2.png) |

The left plot overlays probability contours on the two classes. Each cell on the right represents one pair of RBF settings. The brightest cells extend to the edge of this grid, a reason to check a wider range of length scales. Both images are saved experiment figures.

## Follow the calculation

| Stage | Implementation | What to inspect |
| --- | --- | --- |
| Features | [RBF expansion and logistic predictions](3f8_ftr_exercises_a_to_f.py#L91) | The evidence search uses the training inputs as basis centres. |
| Fit | [MAP solvers](3f8_ftr_exercises_a_to_f.py#L194) | Compare gradient ascent and L-BFGS-B under a Gaussian weight prior. |
| Uncertainty | [Hessian and prediction](3f8_ftr_exercises_a_to_f.py#L293) | The inverse Hessian of the negative log posterior at the mode approximates the weight covariance. |
| Evaluation | [Metrics and experiment sequence](3f8_ftr_exercises_a_to_f.py#L392) | Compare mean log likelihood, probability contours and confusion matrices expressed as fractions. |
| Model selection | [Laplace evidence](3f8_ftr_exercises_a_to_f.py#L524) | Two 10 × 10 searches vary the RBF amplitude and length scale with fixed prior precision. |

The [MAP contours](figures/map_contour1.png) and [Laplace contours](figures/laplace_contour1.png) provide a useful visual comparison. For a classification problem, both the position of the boundary and the rate at which probabilities change around it matter.

## Running the archived script

From a clean checkout, create the environment using [environment.yml](environment.yml).

```bash
conda env create -f environment.yml
conda activate 3f8-ftr
python 3f8_ftr_exercises_a_to_f.py
```

Alternatively, the script imports NumPy, SciPy and Matplotlib in addition to the Python standard library.

- The [main script](3f8_ftr_exercises_a_to_f.py) reads [features](data/X.txt) and [labels](data/y.txt) relative to its own directory. It shuffles 1,000 observations, fits on 800 and tests on the remaining 200.
- The shuffle and random initialisation are unseeded. Expect changes in the split, fitted weights and numerical results on another run.
- Matplotlib opens interactive figures. Close each figure to continue when using a blocking backend. The two searches reuse `heatmap_evidence.png` and `prediction_after_tuning.png` in the working directory, so the later plots can overwrite the earlier ones. The numbered files in [figures](figures/) are archived examples.
- [Earlier scripts](experiments/) cover the first part of the study. The main script covers exercises A–F.

## Course context and provenance

This repository records work for the University of Cambridge 3F8 Inference laboratory. The course supplied the task, starter material and input data. The analysis explores optimisation, posterior uncertainty and model selection. Check the source terms for the course materials and data before reusing them.

The [report directory](report/) contains two historical PDFs. The short report is the copy dated 8 February 2026. The full technical report retains an author-field placeholder on its cover. Both files are preserved as archived. The figures and results discussed here come from the saved work.

[Repository licence](LICENSE)
