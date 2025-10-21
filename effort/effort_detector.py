# /home/dahye/workspace/demo/power-ranger-demo/effort/effort_detector.py
import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Add DeepfakeBench paths - 경로를 더 명확하게 추가
current_dir = os.path.dirname(os.path.abspath(__file__))
effort_aigi_path = os.path.join(current_dir, 'Effort-AIGI-Detection')
deepfakebench_path = os.path.join(effort_aigi_path, 'DeepfakeBench')
training_path = os.path.join(deepfakebench_path, 'training')

# 모든 필요한 경로 추가
sys.path.insert(0, current_dir)
sys.path.insert(0, effort_aigi_path)
sys.path.insert(0, deepfakebench_path)
sys.path.insert(0, training_path)

# DeepfakeBench 내부 경로도 추가
sys.path.insert(0, os.path.join(training_path, 'detectors'))

# Import 시도 전에 경로 확인
print(f"Current dir: {current_dir}")
print(f"DeepfakeBench path: {deepfakebench_path}")
print(f"Training path: {training_path}")
print(f"Python path: {sys.path[:5]}")  # 처음 5개 경로만 출력

# Reimplement the key parts of EffortDetector locally to avoid import issues
from transformers import CLIPModel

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
    for name, module in model.named_children():
        if 'self_attn' in name:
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
        else:
            # Recursively apply to child modules
            apply_svd_residual_to_self_attn(module, r)
    # After replacing, set requires_grad for residual components
    for param_name, param in model.named_parameters():
        if any(x in param_name for x in ['S_residual', 'U_residual', 'V_residual']):
            param.requires_grad = True
        else:
            param.requires_grad = False
    return model

# The actual EffortDetector implementation
class _EffortDetector(nn.Module):
    def __init__(self, config=None):
        super(_EffortDetector, self).__init__()
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.backbone = self.build_backbone(config)
        self.head = nn.Linear(1024, 2)
        self.loss_func = nn.CrossEntropyLoss()

    def build_backbone(self, config):
        # ViT-L/14 224*224
        clip_model_path = "/home/dahye/workspace/iclr/baseline/effort/Effort-AIGI-Detection/models/models--openai--clip-vit-large-patch14"
        
        if os.path.exists(clip_model_path):
            clip_model = CLIPModel.from_pretrained(clip_model_path)
        else:
            print(f"Warning: CLIP model not found at {clip_model_path}, using default")
            clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
        
        clip_model = clip_model.to(self.device)
        
        # Apply SVD to self_attn layers only
        # ViT-L/14 224*224: 1024-1
        clip_model.vision_model = apply_svd_residual_to_self_attn(clip_model.vision_model, r=1024-1)

        return clip_model.vision_model

    def features(self, data_dict: dict) -> torch.tensor:
        feat = self.backbone(data_dict['image'])['pooler_output']
        return feat

    def classifier(self, features: torch.tensor) -> torch.tensor:
        return self.head(features)

    def forward(self, data_dict: dict, inference=False) -> dict:
        # get the features by backbone
        features = self.features(data_dict)
        # get the prediction by classifier
        pred = self.classifier(features)
        # get the probability of the pred
        prob = torch.softmax(pred, dim=1)[:, 1]
        # build the prediction dict for each output
        pred_dict = {'cls': pred, 'prob': prob, 'feat': features}

        return pred_dict

print(f"Successfully created local EffortDetector implementation")

class EffortDetector(nn.Module):
    """Wrapper for Effort detector to make it easier to use"""
    
    def __init__(self, num_classes=2, use_pretrained=True, checkpoint_path=None):
        super(EffortDetector, self).__init__()
        
        # Store path info for later use
        self.current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.effort_dir = os.path.join(self.current_dir, 'effort')
        self.effort_aigi_path = os.path.join(self.effort_dir, 'Effort-AIGI-Detection')
        
        # Create config for EffortDetector
        self.config = {
            'model_name': 'effort',
            'backbone_config': {
                'mode': 'original',
                'num_classes': num_classes,
                'inc': 3,
                'dropout': False
            }
        }
        
        # Initialize the actual EffortDetector
        try:
            self.detector = _EffortDetector(self.config)
            print("EffortDetector initialized successfully")
        except Exception as e:
            print(f"Error initializing EffortDetector: {e}")
            raise
        
        # Load checkpoint if specified
        if use_pretrained and checkpoint_path:
            self.load_checkpoint(checkpoint_path)
        elif use_pretrained:
            # Try to find default checkpoint
            self.load_default_checkpoint()
    
    def load_default_checkpoint(self):
        """Try to load checkpoint from default locations"""
        possible_paths = [
            os.path.join(self.effort_aigi_path, 'DeepfakeBench', 'training', 'weights', 'effort_ff.pth'),
            os.path.join(self.effort_aigi_path, 'weights', 'effort_ff.pth'),
            os.path.join(self.effort_aigi_path, 'DeepfakeBench', 'weights', 'effort_ff.pth'),
            os.path.join(self.effort_dir, 'weights', 'effort_ff.pth'),
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                print(f"Loading default checkpoint from {path}")
                self.load_checkpoint(path)
                return
        
        print("Warning: No default checkpoint found. Using random initialization.")
    
    def load_checkpoint(self, checkpoint_path):
        """Load pretrained checkpoint"""
        print(f"Loading Effort checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        
        # Remove 'module.' prefix if present
        new_state_dict = {}
        for k, v in state_dict.items():
            new_key = k.replace('module.', '')
            new_state_dict[new_key] = v
        
        self.detector.load_state_dict(new_state_dict, strict=False)
        print("Successfully loaded checkpoint")
    
    def extract_features(self, images):
        """Extract features from images"""
        data_dict = {'image': images}
        return self.detector.features(data_dict)
    
    def forward(self, images, return_features=True):
        """Forward pass"""
        data_dict = {'image': images}
        pred_dict = self.detector(data_dict, inference=False)
        
        if return_features:
            return pred_dict['cls'], pred_dict['feat']
        else:
            return pred_dict['cls']
    
    @property
    def backbone(self):
        """Get the backbone model"""
        return self.detector.backbone
    
    @property
    def classifier(self):
        """Get the classifier head"""
        return self.detector.head

# Export main functions for easy access
__all__ = ['EffortDetector', 'SVDResidualLinear', 'apply_svd_residual_to_self_attn']