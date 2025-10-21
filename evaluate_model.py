"""
Evaluate a trained model on real and fake image directories.
Automatically loads training options from the checkpoint directory.

Usage:
    python evaluate_model.py \
        --model_path ./checkpoints/hybrid_experiment_1/model_epoch_0.pth \
        --real_dir /path/to/real/images \
        --fake_dir /path/to/fake/images \
        [--batch_size 64]
"""

import os
import argparse
import numpy as np
import torch
from sklearn.metrics import average_precision_score, accuracy_score, roc_auc_score
from copy import deepcopy
from networks.hybrid_trainer import HybridTrainer
from networks.trainer import Trainer
from data import create_dataloader
from options.test_options import TestOptions


def find_best_threshold(y_true, y_pred):
    """Find the threshold that maximizes accuracy."""
    N = y_true.shape[0]
    
    # Check if perfectly separable
    real_max = y_pred[y_true == 0].max() if (y_true == 0).any() else 0
    fake_min = y_pred[y_true == 1].min() if (y_true == 1).any() else 1
    
    if real_max <= fake_min:
        return (real_max + fake_min) / 2
    
    # Search for best threshold
    best_acc = 0
    best_thres = 0.5
    
    # Try all prediction values as potential thresholds
    for thres in np.unique(y_pred):
        temp = (y_pred >= thres).astype(int)
        acc = (temp == y_true).sum() / N
        
        if acc >= best_acc:
            best_thres = thres
            best_acc = acc
    
    return best_thres


def calculate_acc(y_true, y_pred, thres):
    """Calculate accuracy metrics for real, fake, and overall."""
    pred_labels = (y_pred >= thres).astype(int)
    
    # Real accuracy (label = 0)
    if (y_true == 0).any():
        r_acc = accuracy_score(y_true[y_true == 0], pred_labels[y_true == 0])
    else:
        r_acc = 0.0
    
    # Fake accuracy (label = 1)
    if (y_true == 1).any():
        f_acc = accuracy_score(y_true[y_true == 1], pred_labels[y_true == 1])
    else:
        f_acc = 0.0
    
    # Overall accuracy
    acc = accuracy_score(y_true, pred_labels)
    
    return r_acc, f_acc, acc


def evaluate_model(model, loader):
    """Run inference and collect predictions."""
    model.eval()
    
    y_true, y_pred = [], []
    
    with torch.no_grad():
        for img, label in loader:
            in_tens = img.cuda()
            y_pred_temp = model(in_tens)
            
            # Handle different output formats
            if y_pred_temp.shape[-1] == 2:
                y_pred_temp = y_pred_temp[:, 0]
            
            y_pred.extend(y_pred_temp.sigmoid().flatten().tolist())
            y_true.extend(label.flatten().tolist())
    
    return np.array(y_true), np.array(y_pred)


def print_results(y_true, y_pred):
    """Calculate and print all performance metrics."""
    
    # Check if we have both classes
    n_real = (y_true == 0).sum()
    n_fake = (y_true == 1).sum()
    n_total = len(y_true)
    
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    print(f"\nDataset Info:")
    print(f"  Total images: {n_total}")
    print(f"  Real images: {n_real}")
    print(f"  Fake images: {n_fake}")
    
    # Calculate metrics only if we have labels
    if n_real > 0 and n_fake > 0:
        # Average Precision
        ap = average_precision_score(y_true, y_pred)
        
        # ROC AUC
        try:
            auc = roc_auc_score(y_true, y_pred)
        except:
            auc = 0.0
        
        # Accuracy with threshold = 0.5
        r_acc0, f_acc0, acc0 = calculate_acc(y_true, y_pred, 0.5)
        
        # Find best threshold and calculate accuracy
        best_thres = find_best_threshold(y_true, y_pred)
        r_acc1, f_acc1, acc1 = calculate_acc(y_true, y_pred, best_thres)
        
        # Print metrics
        print(f"\n" + "-"*80)
        print("Performance Metrics:")
        print("-"*80)
        print(f"  Average Precision (AP): {ap:.4f}")
        print(f"  ROC AUC Score: {auc:.4f}")
        
        print(f"\n  With Threshold = 0.5:")
        print(f"    Overall Accuracy: {acc0:.4f} ({acc0*100:.2f}%)")
        print(f"    Real Accuracy:    {r_acc0:.4f} ({r_acc0*100:.2f}%)")
        print(f"    Fake Accuracy:    {f_acc0:.4f} ({f_acc0*100:.2f}%)")
        
        print(f"\n  Best Threshold: {best_thres:.4f}")
        print(f"    Overall Accuracy: {acc1:.4f} ({acc1*100:.2f}%)")
        print(f"    Real Accuracy:    {r_acc1:.4f} ({r_acc1*100:.2f}%)")
        print(f"    Fake Accuracy:    {f_acc1:.4f} ({f_acc1*100:.2f}%)")
        
        # Prediction statistics
        print(f"\n" + "-"*80)
        print("Prediction Statistics:")
        print("-"*80)
        print(f"  Score Range: [{y_pred.min():.4f}, {y_pred.max():.4f}]")
        print(f"  Mean Score: {y_pred.mean():.4f}")
        print(f"  Median Score: {np.median(y_pred):.4f}")
        print(f"  Std Score: {y_pred.std():.4f}")
        
        if n_real > 0:
            print(f"\n  Real Images:")
            print(f"    Mean Score: {y_pred[y_true==0].mean():.4f}")
            print(f"    Score Range: [{y_pred[y_true==0].min():.4f}, {y_pred[y_true==0].max():.4f}]")
        
        if n_fake > 0:
            print(f"\n  Fake Images:")
            print(f"    Mean Score: {y_pred[y_true==1].mean():.4f}")
            print(f"    Score Range: [{y_pred[y_true==1].min():.4f}, {y_pred[y_true==1].max():.4f}]")
        
        print("="*80 + "\n")
        
        return {
            'ap': ap,
            'auc': auc,
            'acc_0.5': acc0,
            'r_acc_0.5': r_acc0,
            'f_acc_0.5': f_acc0,
            'best_threshold': best_thres,
            'acc_best': acc1,
            'r_acc_best': r_acc1,
            'f_acc_best': f_acc1,
        }
    else:
        print("\n⚠️  WARNING: Only one class present in dataset. Cannot calculate metrics.")
        print("="*80 + "\n")
        return None


def main():
    parser = argparse.ArgumentParser(description='Evaluate model on real and fake images')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--real_dir', type=str, required=True,
                        help='Directory containing real images')
    parser.add_argument('--fake_dir', type=str, required=True,
                        help='Directory containing fake images')
    parser.add_argument('--batch_size', type=int,
                        help='Batch size for evaluation (default: use training batch size)')
    parser.add_argument('--save_predictions', action='store_true',
                        help='Save predictions to file')
    parser.add_argument('--output_dir', type=str, default='./evaluation_results',
                        help='Directory to save results')
    
    args = parser.parse_args()
    
    # Check paths
    if not os.path.exists(args.model_path):
        print(f"Error: Model checkpoint does not exist: {args.model_path}")
        return
    if not os.path.exists(args.real_dir):
        print(f"Error: Real directory does not exist: {args.real_dir}")
        return
    if not os.path.exists(args.fake_dir):
        print(f"Error: Fake directory does not exist: {args.fake_dir}")
        return
    
    # Get checkpoint directory and read training options
    checkpoint_dir = os.path.dirname(args.model_path)
    opt_file = os.path.join(checkpoint_dir, 'opt.txt')
    
    if not os.path.exists(opt_file):
        print(f"Error: Training options file not found: {opt_file}")
        print("The checkpoint directory should contain opt.txt with training options.")
        return
    
    # Parse the opt.txt file to get training arguments
    print("\n" + "="*80)
    print("LOADING TRAINING OPTIONS")
    print("="*80)
    print(f"Reading options from: {opt_file}")
    
    train_args = []
    with open(opt_file, 'r') as f:
        lines = f.readlines()
        for line in lines:
            line = line.strip()
            if ':' in line and not line.startswith('-'):
                # Parse option line: "option_name: value [default: ...]"
                parts = line.split(':', 1)  # Split only on first colon
                if len(parts) >= 2:
                    key = parts[0].strip()
                    value = parts[1].split('[')[0].strip()  # Remove default part
                    
                    # Skip certain options that we'll override or don't need
                    skip_keys = [
                        # Evaluation mode flags
                        'isTrain', 'data_label', 'serial_batches', 'no_resize', 'no_crop',
                        # Data paths (will be overridden)
                        'real_list_path', 'fake_list_path', 'wang2020_data_path',
                        # Training/checkpoint settings
                        'name', 'checkpoints_dir', 'epoch_count', 'last_epoch',
                        'earlystop_epoch', 'loss_freq', 'niter', 'lr_policy',
                        'lr_decay_iters', 'continue_train', 'save_epoch_freq',
                        # Optimizer settings
                        'lr', 'beta1', 'optim', 'weight_decay',
                        # Split settings
                        'train_split', 'val_split',
                        # Other training-specific
                        'data_aug', 'no_flip', 'resize_or_crop'
                    ]
                    if key in skip_keys:
                        continue
                    
                    # Handle boolean flags
                    if value == 'True':
                        train_args.append(f'--{key}')
                    elif value == 'False' or value == 'None' or value == '' or value == '[]':
                        continue  # Don't add False/None/empty boolean flags
                    else:
                        # Handle list values like [14] or [224]
                        if value.startswith('[') and value.endswith(']'):
                            value = value[1:-1]  # Remove brackets
                            if ',' in value:
                                # Multiple values like [1,2,3]
                                values = [v.strip() for v in value.split(',')]
                                train_args.append(f'--{key}')
                                for v in values:
                                    if v:  # Skip empty values
                                        train_args.append(v)
                            elif value:  # Single value like [14]
                                train_args.append(f'--{key}')
                                train_args.append(value)
                        else:
                            # Regular value
                            train_args.append(f'--{key}')
                            train_args.append(value)
    
    # Override with evaluation-specific settings
    train_args.append('--model_path')
    train_args.append(args.model_path)
    train_args.append('--serial_batches')
    train_args.append('--no_resize')
    train_args.append('--no_crop')
    if args.batch_size is not None:
        # Remove existing batch_size if present
        if '--batch_size' in train_args:
            idx = train_args.index('--batch_size')
            train_args.pop(idx)  # Remove --batch_size
            train_args.pop(idx)  # Remove the value
        train_args.append('--batch_size')
        train_args.append(str(args.batch_size))
    
    # Parse with TestOptions
    import sys
    sys.argv = ['evaluate_model.py'] + train_args
    test_opt = TestOptions().parse(print_options=False)
    
    # Set evaluation mode
    test_opt.isTrain = False
    test_opt.serial_batches = True
    test_opt.no_resize = False
    test_opt.no_crop = False
    
    print("\n" + "="*80)
    print("MODEL EVALUATION")
    print("="*80)
    print(f"Model: {args.model_path}")
    print(f"Architecture: {test_opt.arch}")
    print(f"Head Type: {test_opt.head_type}")
    print(f"Use F3Net: {test_opt.use_f3net}")
    print(f"Shuffle: {test_opt.shuffle}")
    print(f"Crop Size: {test_opt.cropSize}")
    print(f"Batch Size: {test_opt.batch_size}")
    print(f"Real directory: {args.real_dir}")
    print(f"Fake directory: {args.fake_dir}")
    print("="*80)
    
    # Initialize model
    print("\nInitializing model...")
    if test_opt.use_f3net:
        model = HybridTrainer(test_opt)
    else:
        model = Trainer(test_opt)
    
    # Load checkpoint
    checkpoint_name = os.path.basename(args.model_path)
    model.save_dir = checkpoint_dir
    
    print(f"Loading checkpoint: {args.model_path}")
    model.load_networks(checkpoint_name)
    model.eval()
    
    # Create dataloader
    print("\nLoading data...")
    real_folders = [args.real_dir]
    fake_folders = [args.fake_dir]
    test_loader = create_dataloader(test_opt, real_folders, fake_folders)
    
    print(f"Number of batches: {len(test_loader)}")
    
    # Run evaluation
    print("\nRunning evaluation...")
    y_true, y_pred = evaluate_model(model.model, test_loader)
    
    # Print results
    results = print_results(y_true, y_pred)
    
    # Save predictions if requested
    if args.save_predictions and results is not None:
        os.makedirs(args.output_dir, exist_ok=True)
        output_file = os.path.join(args.output_dir, 'predictions.npz')
        np.savez(output_file, y_true=y_true, y_pred=y_pred, **results)
        print(f"✓ Predictions saved to: {output_file}")
    
    print("\nEvaluation complete!")


if __name__ == '__main__':
    main()
