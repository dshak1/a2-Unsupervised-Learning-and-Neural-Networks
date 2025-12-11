#!/usr/bin/env python3
"""
Script to generate a comprehensive report from MLP experiment results.
This can be used to create a detailed report for the assignment.
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

def load_results(results_file='experiment_results/all_results.json'):
    """Load experiment results from JSON file."""
    if not os.path.exists(results_file):
        print(f"Error: Results file not found: {results_file}")
        return None
    
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    return results

def generate_text_report(results, output_file='experiment_results/detailed_report.txt'):
    """Generate a detailed text report from results."""
    df = pd.DataFrame(results)
    
    report = []
    report.append("="*80)
    report.append("MLP HYPERPARAMETER EXPERIMENTATION REPORT")
    report.append("MNIST Handwritten Digit Classification")
    report.append("="*80)
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"Total Experiments: {len(df)}")
    report.append("\n" + "="*80)
    
    # Executive Summary
    report.append("\nEXECUTIVE SUMMARY")
    report.append("-"*80)
    report.append(f"Best Test Accuracy: {df['test_accuracy'].max():.4f} ({df['test_accuracy'].max()*100:.2f}%)")
    report.append(f"Mean Test Accuracy: {df['test_accuracy'].mean():.4f} ({df['test_accuracy'].mean()*100:.2f}%)")
    report.append(f"Std Deviation: {df['test_accuracy'].std():.4f}")
    report.append(f"Accuracy Range: {df['test_accuracy'].min():.4f} - {df['test_accuracy'].max():.4f}")
    
    # Best Configuration
    best_exp = df.loc[df['test_accuracy'].idxmax()]
    report.append("\n" + "="*80)
    report.append("BEST CONFIGURATION")
    report.append("-"*80)
    report.append(f"Experiment ID: {int(best_exp['experiment_id'])}")
    report.append(f"Test Accuracy: {best_exp['test_accuracy']:.4f} ({best_exp['test_accuracy']*100:.2f}%)")
    report.append(f"Test Loss: {best_exp['test_loss']:.4f}")
    report.append(f"Number of Hidden Layers: {int(best_exp['num_layers'])}")
    report.append(f"Hidden Units per Layer: {best_exp['hidden_units']}")
    report.append(f"Learning Rate: {best_exp['learning_rate']}")
    report.append(f"Number of Epochs: {int(best_exp['num_epochs'])}")
    report.append(f"Final Train Accuracy: {best_exp['final_train_accuracy']:.4f}")
    report.append(f"Final Val Accuracy: {best_exp['final_val_accuracy']:.4f}")
    
    # Detailed Analysis
    report.append("\n" + "="*80)
    report.append("DETAILED ANALYSIS")
    report.append("="*80)
    
    # Effect of Number of Layers
    report.append("\n1. EFFECT OF NUMBER OF HIDDEN LAYERS")
    report.append("-"*80)
    for num_layers in sorted(df['num_layers'].unique()):
        layer_data = df[df['num_layers'] == num_layers]
        report.append(f"\n{int(num_layers)} Hidden Layer(s):")
        report.append(f"  Number of Experiments: {len(layer_data)}")
        report.append(f"  Mean Accuracy: {layer_data['test_accuracy'].mean():.4f} ({layer_data['test_accuracy'].mean()*100:.2f}%)")
        report.append(f"  Std Deviation: {layer_data['test_accuracy'].std():.4f}")
        report.append(f"  Min Accuracy: {layer_data['test_accuracy'].min():.4f} ({layer_data['test_accuracy'].min()*100:.2f}%)")
        report.append(f"  Max Accuracy: {layer_data['test_accuracy'].max():.4f} ({layer_data['test_accuracy'].max()*100:.2f}%)")
        report.append(f"  Mean Test Loss: {layer_data['test_loss'].mean():.4f}")
    
    # Effect of Learning Rate
    report.append("\n2. EFFECT OF LEARNING RATE")
    report.append("-"*80)
    for lr in sorted(df['learning_rate'].unique()):
        lr_data = df[df['learning_rate'] == lr]
        report.append(f"\nLearning Rate {lr}:")
        report.append(f"  Number of Experiments: {len(lr_data)}")
        report.append(f"  Mean Accuracy: {lr_data['test_accuracy'].mean():.4f} ({lr_data['test_accuracy'].mean()*100:.2f}%)")
        report.append(f"  Std Deviation: {lr_data['test_accuracy'].std():.4f}")
        report.append(f"  Min Accuracy: {lr_data['test_accuracy'].min():.4f} ({lr_data['test_accuracy'].min()*100:.2f}%)")
        report.append(f"  Max Accuracy: {lr_data['test_accuracy'].max():.4f} ({lr_data['test_accuracy'].max()*100:.2f}%)")
        report.append(f"  Mean Test Loss: {lr_data['test_loss'].mean():.4f}")
    
    # Effect of Epochs
    report.append("\n3. EFFECT OF NUMBER OF EPOCHS")
    report.append("-"*80)
    for epochs in sorted(df['num_epochs'].unique()):
        epoch_data = df[df['num_epochs'] == epochs]
        report.append(f"\n{int(epochs)} Epochs:")
        report.append(f"  Number of Experiments: {len(epoch_data)}")
        report.append(f"  Mean Accuracy: {epoch_data['test_accuracy'].mean():.4f} ({epoch_data['test_accuracy'].mean()*100:.2f}%)")
        report.append(f"  Std Deviation: {epoch_data['test_accuracy'].std():.4f}")
        report.append(f"  Min Accuracy: {epoch_data['test_accuracy'].min():.4f} ({epoch_data['test_accuracy'].min()*100:.2f}%)")
        report.append(f"  Max Accuracy: {epoch_data['test_accuracy'].max():.4f} ({epoch_data['test_accuracy'].max()*100:.2f}%)")
        report.append(f"  Mean Test Loss: {epoch_data['test_loss'].mean():.4f}")
    
    # Effect of Hidden Units
    report.append("\n4. EFFECT OF HIDDEN UNITS")
    report.append("-"*80)
    df_1layer = df[df['num_layers'] == 1].copy()
    if len(df_1layer) > 0:
        df_1layer['first_layer_units'] = df_1layer['hidden_units'].apply(lambda x: x[0])
        for units in sorted(df_1layer['first_layer_units'].unique()):
            units_data = df_1layer[df_1layer['first_layer_units'] == units]
            report.append(f"\n{int(units)} Units (1 layer networks):")
            report.append(f"  Number of Experiments: {len(units_data)}")
            report.append(f"  Mean Accuracy: {units_data['test_accuracy'].mean():.4f} ({units_data['test_accuracy'].mean()*100:.2f}%)")
            report.append(f"  Std Deviation: {units_data['test_accuracy'].std():.4f}")
    
    # Key Findings
    report.append("\n" + "="*80)
    report.append("KEY FINDINGS AND INSIGHTS")
    report.append("-"*80)
    
    best_layers = df.groupby('num_layers')['test_accuracy'].mean().idxmax()
    best_lr = df.groupby('learning_rate')['test_accuracy'].mean().idxmax()
    best_epochs = df.groupby('num_epochs')['test_accuracy'].mean().idxmax()
    
    report.append(f"\n1. Optimal Number of Layers: {int(best_layers)} layer(s)")
    report.append(f"   Average accuracy with {int(best_layers)} layer(s): {df[df['num_layers']==best_layers]['test_accuracy'].mean():.4f}")
    
    report.append(f"\n2. Optimal Learning Rate: {best_lr}")
    report.append(f"   Average accuracy with LR={best_lr}: {df[df['learning_rate']==best_lr]['test_accuracy'].mean():.4f}")
    
    report.append(f"\n3. Optimal Number of Epochs: {int(best_epochs)} epochs")
    report.append(f"   Average accuracy with {int(best_epochs)} epochs: {df[df['num_epochs']==best_epochs]['test_accuracy'].mean():.4f}")
    
    # Overfitting Analysis
    report.append(f"\n4. Overfitting Analysis:")
    df['overfitting'] = df['final_train_accuracy'] - df['final_val_accuracy']
    report.append(f"   Mean overfitting (train - val accuracy): {df['overfitting'].mean():.4f}")
    report.append(f"   Max overfitting: {df['overfitting'].max():.4f}")
    report.append(f"   Experiments with significant overfitting (>0.1): {len(df[df['overfitting'] > 0.1])}")
    
    # Top 10 Configurations
    report.append("\n" + "="*80)
    report.append("TOP 10 CONFIGURATIONS")
    report.append("-"*80)
    top10 = df.nlargest(10, 'test_accuracy').reset_index(drop=True)
    for i, row in top10.iterrows():
        report.append(f"\n{i+1}. Experiment {int(row['experiment_id'])}:")
        report.append(f"   Test Accuracy: {row['test_accuracy']:.4f} ({row['test_accuracy']*100:.2f}%)")
        report.append(f"   Layers: {int(row['num_layers'])}, Units: {row['hidden_units']}")
        report.append(f"   Learning Rate: {row['learning_rate']}, Epochs: {int(row['num_epochs'])}")
        report.append(f"   Train/Val Accuracy: {row['final_train_accuracy']:.4f} / {row['final_val_accuracy']:.4f}")
    
    report.append("\n" + "="*80)
    report.append("END OF REPORT")
    report.append("="*80)
    
    # Save report
    report_text = "\n".join(report)
    with open(output_file, 'w') as f:
        f.write(report_text)
    
    print(f"Report generated: {output_file}")
    return report_text

def main():
    """Main function to generate report."""
    print("Generating MLP Experiment Report...")
    print("-" * 80)
    
    # Load results
    results = load_results()
    if results is None:
        return
    
    print(f"Loaded {len(results)} experiments")
    
    # Generate report
    report = generate_text_report(results)
    
    print("\nReport generation complete!")
    print(f"Report saved to: experiment_results/detailed_report.txt")
    print("\nYou can now use this report to write your assignment report (Report.pdf)")

if __name__ == "__main__":
    main()

