# MLP Hyperparameter Experimentation Guide

## Overview
This notebook systematically tests different hyperparameters for a Multi-Layer Perceptron (MLP) neural network on the MNIST dataset.

## Experiment Parameters

The notebook tests the following hyperparameters:

1. **Number of Hidden Layers**: 1, 2, 3
2. **Number of Hidden Units**: [128], [256], [512], [128, 128], [256, 256], [512, 512], [128, 128, 128], [256, 256, 256]
3. **Learning Rate**: 0.1, 0.01, 0.001
4. **Number of Epochs**: 5, 10, 50

**Total Experiments**: 8 layer configs × 3 learning rates × 3 epochs = **72 experiments**

## Usage Instructions

### Step 1: Run the Notebook
1. Open `Q-mlp.ipynb` in Google Colab or Jupyter Notebook
2. Run all cells sequentially
3. The notebook will automatically:
   - Load and preprocess the MNIST dataset
   - Run all experiments systematically
   - Save plots for each experiment
   - Generate analysis and reports

### Step 2: Adjust Experiment Range (Optional)
If you want to run a smaller subset for testing, modify Cell 8:
- Uncomment the "For quick testing" section
- Comment out the full experiment ranges
- This will reduce the number of experiments significantly

### Step 3: Wait for Experiments to Complete
- Running all 72 experiments may take several hours
- Progress will be displayed for each experiment
- Results are saved automatically after each experiment

### Step 4: Review Results
After experiments complete, the notebook will:
- Generate analysis plots for each hyperparameter
- Create a comprehensive summary report
- Export results to CSV format
- Save all plots in `experiment_results/plots/`

## Output Files

After running the experiments, you will find:

1. **experiment_results/all_results.json**: All experiment results in JSON format
2. **experiment_results/all_results.csv**: All experiment results in CSV format
3. **experiment_results/analysis_report.txt**: Comprehensive text report
4. **experiment_results/plots/**: Individual plots for each experiment
5. **experiment_results/analysis_*.png**: Analysis plots for each hyperparameter

## Analysis Sections

The notebook includes detailed analysis for:

1. **Effect of Number of Hidden Layers**: Compares performance across 1, 2, and 3 layer networks
2. **Effect of Hidden Units**: Analyzes how different numbers of neurons affect performance
3. **Effect of Learning Rate**: Examines the impact of different learning rates
4. **Effect of Number of Epochs**: Studies how training duration affects results
5. **Comprehensive Comparison**: Heatmaps and summary statistics

## Key Findings to Report

When writing your report, focus on:

1. **Best Configuration**: Which combination of hyperparameters achieved the best test accuracy?
2. **Layer Depth Analysis**: Do deeper networks perform better? Is there a point of diminishing returns?
3. **Learning Rate Impact**: Which learning rate works best? Are there issues with very high or very low rates?
4. **Training Duration**: How does the number of epochs affect performance? Is there overfitting?
5. **Hidden Units**: Does increasing the number of neurons always improve performance?
6. **Trade-offs**: Are there trade-offs between model complexity and performance?

## Tips for Report Writing

1. **Include Plots**: Use the generated analysis plots in your report
2. **Compare Configurations**: Create tables comparing different hyperparameter settings
3. **Discuss Trends**: Explain why certain hyperparameters work better than others
4. **Mention Limitations**: Discuss any limitations or unexpected results
5. **Provide Recommendations**: Suggest optimal hyperparameter settings based on your findings

## Troubleshooting

### Out of Memory
- Reduce the number of experiments
- Use a smaller subset of hyperparameters
- Close other applications to free up memory

### Experiments Taking Too Long
- Reduce the number of epochs for testing
- Use fewer layer configurations
- Consider using GPU acceleration in Colab

### Missing Results
- Check that all cells ran successfully
- Verify that `experiment_results/` directory was created
- Re-run the experiment cell if needed

## Notes

- All experiments use the same random seed (42) for reproducibility
- Validation split is set to 10% of training data
- Batch size is fixed at 64
- Results are saved after each experiment to prevent data loss

