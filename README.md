# Iris Classification Visualization

Matplotlib-based visualization of logistic regression and random forest classifiers on the Iris dataset.

## Project Structure

```
├── main.py              # Entry point: fits models and generates all plots
├── tasks.py             # Visualization functions for Tasks 1–4
├── requirements.txt     # Python dependencies
├── README.md            # This file
└── outputs/             # Generated figures (7 PNGs after running)
    ├── logistic_regions.png
    ├── logistic_probabilities.png
    ├── forest_regions.png
    ├── forest_probabilities.png
    ├── boundary_3d.png
    ├── probability_3d.png
    └── combined_3d.png
```

## Tasks Overview

| Task | Description | Figure(s) |
|------|-------------|-----------|
| Task 1A | 2D decision regions (contourf + scatter) | logistic_regions.png, forest_regions.png |
| Task 1B | Probability maps with unified 0–1 color scale | logistic_probabilities.png, forest_probabilities.png |
| Task 2 | 3D linear decision boundary plane | boundary_3d.png |
| Task 3 | 3D probability distribution (point cloud) | probability_3d.png |
| Task 4 (Extension) | Combined 3D view: boundary plane + probability cloud + observations | combined_3d.png |

## Dependencies

- Python 3.8+
- numpy == 1.24.3
- scipy == 1.10.1
- matplotlib == 3.7.1
- scikit-learn (latest compatible version)

Install with:

```bash
pip install -r requirements.txt
```

## Data

Uses the built-in Iris dataset from `sklearn.datasets.load_iris()`. No external data files required.

## Usage

Run all tasks and generate all 7 figures:

```bash
python3 main.py
```

Verify completion (exit code should be 0):

```bash
python3 main.py --completed
echo "exit code: $?"
```

Output figures are saved to the `outputs/` directory.

## Results

| Classifier | Validation Accuracy |
|------------|-------------------|
| Logistic Regression | 91.1% |
| Random Forest | 95.6% |

Random Forest achieves higher accuracy due to its non-linear decision boundaries, which better capture the overlapping class distributions in the Iris dataset.

## Task 4 Extension: Combined 3D Visualization

The combined 3D plot overlays three elements in a single figure:

1. **Gray semi-transparent plane**: The linear decision boundary where P(virginica) = 0.5
2. **Colored point cloud**: Predicted probabilities across the 3D feature space (coolwarm colormap, 0–1)
3. **Observation points**: Actual versicolor (blue) and virginica (red) samples

This visualization makes visible how the decision plane partitions the space, while the probability cloud reveals the model's continuous confidence gradient beyond the binary threshold.

## Author

Course project for Machine Learning Visualization
