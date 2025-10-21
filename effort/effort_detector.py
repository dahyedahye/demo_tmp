# /home/dahye/workspace/demo/power-ranger-demo/effort/effort_detector.py
import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from functools import wraps
import signal

# Add paths for existing CLIP implementation
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

# Use the existing CLIP implementation instead of transformers
from models.clip import clip

# Timeout decorator
def timeout(seconds=60):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            def timeout_handler(signum, frame):
                raise TimeoutError(f"Function {func.__name__} timed out after {seconds} seconds")
            
            # Set the signal handler and alarm
            old_handler = signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(seconds)
            
            try:
                result = func(*args, **kwargs)
            finally:
                # Disable the alarm and restore old handler
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)
            
            return result
        return wrapper
    return decorator


# Custom module to represent the residual using SVD components
class SVDResidualLinear(nn.Module):
    def __init__(self, in_features, out_features, r, bias=True, init_weight=None):
        super(SVDResidualLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r  # Number of top singular values to exclude

        # Original weights (fixed)
        self.weight_main = nn.Parameter(torch.Tensor(out_features, in_features), requires_grad=False)
        if init_weight is not None:
            self.weight_main.data.copy_(init_weight)
        else:
            nn.init.kaiming_uniform_(self.weight_main, a=math.sqrt(5))

        # Bias
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
            nn.init.zeros_(self.bias)
        else:
            self.register_parameter('bias', None)
    
    def compute_current_weight(self):
        if hasattr(self, 'S_residual') and self.S_residual is not None:
            return self.weight_main + self.U_residual @ torch.diag(self.S_residual) @ self.V_residual
        else:
            return self.weight_main

    def forward(self, x):
        if hasattr(self, 'U_residual') and hasattr(self, 'V_residual') and hasattr(self, 'S_residual') and self.S_residual is not None:
            # Reconstruct the residual weight
            residual_weight = self.U_residual @ torch.diag(self.S_residual) @ self.V_residual
            # Total weight is the fixed main weight plus the residual
            weight = self.weight_main + residual_weight
        else:
            # If residual components are not set, use only the main weight
            weight = self.weight_main

        return F.linear(x, weight, self.bias)

# Function to replace a module with SVDResidualLinear
def replace_with_svd_residual(module, r):
    if isinstance(module, nn.Linear):
        in_features = module.in_features
        out_features = module.out_features
        bias = module.bias is not None

        # Create SVDResidualLinear module
        new_module = SVDResidualLinear(in_features, out_features, r, bias=bias, init_weight=module.weight.data.clone())

        if bias and module.bias is not None:
            new_module.bias.data.copy_(module.bias.data)

        new_module.weight_original_fnorm = torch.norm(module.weight.data, p='fro')

        # Perform SVD on the original weight
        U, S, Vh = torch.linalg.svd(module.weight.data, full_matrices=False)

        # Determine r based on the rank of the weight matrix
        r = min(r, len(S))  # Ensure r does not exceed the number of singular values

        # Keep top r singular components (main weight)
        U_r = U[:, :r]      # Shape: (out_features, r)
        S_r = S[:r]         # Shape: (r,)
        Vh_r = Vh[:r, :]    # Shape: (r, in_features)

        # Reconstruct the main weight (fixed)
        weight_main = U_r @ torch.diag(S_r) @ Vh_r

        # Calculate the frobenius norm of main weight
        new_module.weight_main_fnorm = torch.norm(weight_main.data, p='fro')

        # Set the main weight
        new_module.weight_main.data.copy_(weight_main)

        # Residual components (trainable)
        U_residual = U[:, r:]    # Shape: (out_features, n - r)
        S_residual = S[r:]       # Shape: (n - r,)
        Vh_residual = Vh[r:, :]  # Shape: (n - r, in_features)

        if len(S_residual) > 0:
            new_module.S_residual = nn.Parameter(S_residual.clone())
            new_module.U_residual = nn.Parameter(U_residual.clone())
            new_module.V_residual = nn.Parameter(Vh_residual.clone())
            
            new_module.S_r = nn.Parameter(S_r.clone(), requires_grad=False)
            new_module.U_r = nn.Parameter(U_r.clone(), requires_grad=False)
            new_module.V_r = nn.Parameter(Vh_r.clone(), requires_grad=False)
        else:
            new_module.S_residual = None
            new_module.U_residual = None
            new_module.V_residual = None
            
            new_module.S_r = None
            new_module.U_r = None
            new_module.V_r = None

        return new_module
    else:
        return module

# Function to replace nn.Linear modules within self_attn modules with SVDResidualLinear
def apply_svd_residual_to_self_attn(model, r):
    print(f"  Applying SVD residual decomposition (r={r})...")
    count = 0
    for name, module in model.named_children():
        if 'self_attn' in name or 'attn' in name:
            # Replace nn.Linear layers in this module
            for sub_name, sub_module in module.named_modules():
                if isinstance(sub_module, nn.Linear):
                    # Get parent module within self_attn
                    parent_module = module
                    sub_module_names = sub_name.split('.')
                    for module_name in sub_module_names[:-1]:
                        parent_module = getattr(parent_module, module_name)
                    # Replace the nn.Linear layer with SVDResidualLinear
                    setattr(parent_module, sub_module_names[-1], replace_with_svd_residual(sub_module, r))
                    count += 1
        else:
            # Recursively apply to child modules
            apply_svd_residual_to_self_attn(module, r)
    
    print(f"  Replaced {count} Linear layers with SVDResidualLinear")
    
    # After replacing, set requires_grad for residual components
    for param_name, param in model.named_parameters():
        if any(x in param_name for x in ['S_residual', 'U_residual', 'V_residual']):
            param.requires_grad = True
        else:
            param.requires_grad = False
    return model

class EffortDetector(nn.Module):
    """Wrapper for Effort detector using existing CLIP implementation"""
    
    def __init__(self, num_classes=2, use_pretrained=True, checkpoint_path=None):
        super(EffortDetector, self).__init__()
        
        # Store path info for later use
        self.current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        # Load CLIP model using existing implementation
        print("  Loading CLIP ViT-L/14 backbone...")

        def load_clip_with_timeout():
            return clip.load("ViT-L/14", device="cuda:0")
        
        self.clip_model, self.preprocess = load_clip_with_timeout()
        print("  ✓ CLIP backbone loaded successfully")
                    
        self.backbone = apply_svd_residual_to_self_attn(self.clip_model.visual, r=1023)
        print("  ✓ SVD residual decomposition complete")
        # try: 
        #     # Add timeout to prevent hanging
        #     @timeout(30)
        #     def load_clip_with_timeout():
        #         return clip.load("ViT-L/14", device="cuda:0")
            
        #     self.clip_model, self.preprocess = load_clip_with_timeout()
        #     print("  ✓ CLIP backbone loaded successfully")
            
        # except TimeoutError:
        #     print("  ✗ CLIP loading timed out after 30 seconds")
        #     raise
        # except Exception as e:
        #     print(f"  ✗ Failed to load CLIP: {e}")
        #     raise
        
        # # Apply SVD residual to attention layers
        # print("  Applying SVD residual decomposition...")
        # try:
        #     self.backbone = apply_svd_residual_to_self_attn(self.clip_model.visual, r=1023)
        #     print("  ✓ SVD residual decomposition complete")
        # except Exception as e:
        #     print(f"  ✗ Failed to apply SVD residual: {e}")
        #     raise
        
        # Add classification head
        self.head = nn.Linear(1024, num_classes)
        print(f"  ✓ Classification head created ({1024} -> {num_classes})")
        
        # Load checkpoint if specified
        if use_pretrained and checkpoint_path:
            print(f"  Loading checkpoint from: {checkpoint_path}")
            self.load_checkpoint(checkpoint_path)
        elif use_pretrained:
            # Try to find default checkpoint
            self.load_default_checkpoint()
    
    def load_default_checkpoint(self):
        """Try to load checkpoint from default locations"""
        possible_paths = [
            os.path.join(self.current_dir, 'effort', 'Effort-AIGI-Detection', 'DeepfakeBench', 'training', 'weights', 'effort_ff.pth'),
            os.path.join(self.current_dir, 'effort', 'weights', 'effort_ff.pth'),
            os.path.join(self.current_dir, 'weights', 'effort_ff.pth'),
            '/home/dahye/workspace/iclr/baseline/effort/Effort-AIGI-Detection/models/effort_ff.pth',
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                print(f"  Loading default checkpoint from {path}")
                self.load_checkpoint(path)
                return
        
        print("  ⚠ Warning: No default checkpoint found. Using random initialization.")
    
    def load_checkpoint(self, checkpoint_path):
        """Load pretrained checkpoint"""
        try:
            print(f"  Loading Effort checkpoint...")
            checkpoint = torch.load(checkpoint_path, map_location='cuda:0')
            
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
            
            # Remove 'module.' prefix if present
            new_state_dict = {}
            for k, v in state_dict.items():
                new_key = k.replace('module.', '')
                # Also handle 'detector.' prefix
                new_key = new_key.replace('detector.', '')
                new_state_dict[new_key] = v
            
            # Try to load the state dict
            try:
                self.load_state_dict(new_state_dict, strict=False)
                print("  ✓ Successfully loaded checkpoint")
            except Exception as e:
                print(f"  ⚠ Warning: Could not fully load checkpoint: {e}")
                # Try to load only matching keys
                model_dict = self.state_dict()
                matched_dict = {k: v for k, v in new_state_dict.items() if k in model_dict and model_dict[k].shape == v.shape}
                model_dict.update(matched_dict)
                self.load_state_dict(model_dict)
                print(f"  ✓ Loaded {len(matched_dict)} matching parameters")
                
        except Exception as e:
            print(f"  ✗ Failed to load checkpoint: {e}")
            raise
    
    def extract_features(self, images):
        """Extract features from images using CLIP backbone"""
        # Get features from CLIP visual encoder
        features = self.backbone(images)
        return features
    
    def forward(self, images, return_features=True):
        """Forward pass"""
        features = self.extract_features(images)
        logits = self.head(features)
        
        if return_features:
            return logits, features
        else:
            return logits

# Export main functions for easy access
__all__ = ['EffortDetector', 'SVDResidualLinear', 'apply_svd_residual_to_self_attn']