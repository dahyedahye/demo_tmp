# /home/dahye/workspace/demo/power-ranger-demo/networks/hybrid_trainer.py
import functools
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from networks.base_model import BaseModel, init_weights
from models.transformer_attention import TransformerAttention

# F3Net imports
sys.path.append('/home/dahye/workspace/demo/power-ranger-demo/F3Net')
from F3Net.models import FAD_Head, LFS_Head
from F3Net.xception import Xception
from models import get_model

# Effort imports
sys.path.append('/home/dahye/workspace/demo/power-ranger-demo')
from effort.effort_detector import EffortDetector

class HybridTrainer(BaseModel):
    """
    Trainer that combines CLIP features with F3Net frequency features
    Now also supports Effort as an additional/alternative feature extractor
    """
    def name(self):
        return 'HybridTrainer'

    def __init__(self, opt):
        super(HybridTrainer, self).__init__(opt)
        self.opt = opt
        
        # Initialize original CLIP model (always loaded for compatibility)
        self.model = get_model(opt)
        print(f"Loaded original CLIP model: {self.model.__class__.__name__}")
        
        # Initialize Effort model if requested
        self.use_effort = getattr(opt, 'use_effort', False)
        self.model_effort = None
        
        if self.use_effort:
            print("Loading Effort model as additional feature extractor...")
            effort_checkpoint = getattr(opt, 'effort_checkpoint', None)
            
            # Initialize Effort
            self.model_effort = EffortDetector(
                num_classes=2,
                use_pretrained=True,
                checkpoint_path=effort_checkpoint
            )
            self.model_effort.to(opt.gpu_ids[0])
            print(f"Loaded Effort model with checkpoint: {effort_checkpoint if effort_checkpoint else 'auto-detected'}")
        
        # Initialize F3Net components
        self.init_f3net_components()
        
        # Load F3Net pretrained weights if provided
        if hasattr(opt, 'f3net_checkpoint') and opt.f3net_checkpoint:
            self.load_f3net_checkpoint(opt.f3net_checkpoint)
        
        # Determine feature dimensions based on which model we're using
        if self.use_effort:
            # When using Effort, we use 1024-dim features
            self.primary_feature_dim = 1024
            self.num_primary_tokens = 1  # Effort outputs single feature vector
        else:
            # When using CLIP
            if hasattr(self.model, 'attention_head'):
                self.primary_feature_dim = self.model.attention_head.fc.in_features // (opt.shuffle_times + opt.original_times)
                self.num_primary_tokens = opt.shuffle_times + opt.original_times
            else:
                self.primary_feature_dim = self.model.fc.in_features
                self.num_primary_tokens = 1
        
        # Option to use both CLIP and Effort features
        self.use_both = getattr(opt, 'use_both_clip_effort', False)
        
        if self.use_both:
            print("Using both CLIP and Effort features")
            # Need to handle different feature dimensions
            clip_dim = self.model.attention_head.fc.in_features // (opt.shuffle_times + opt.original_times) if hasattr(self.model, 'attention_head') else self.model.fc.in_features
            effort_dim = 1024
            
            # Project to common dimension
            self.common_dim = max(clip_dim, effort_dim)
            self.clip_projection = nn.Linear(clip_dim, self.common_dim) if clip_dim != self.common_dim else nn.Identity()
            self.effort_projection = nn.Linear(effort_dim, self.common_dim) if effort_dim != self.common_dim else nn.Identity()
            
            self.primary_feature_dim = self.common_dim
            self.num_primary_tokens = self.num_primary_tokens + 1  # CLIP tokens + Effort token
        
        # F3Net projections
        self.fad_projection = nn.Linear(1024, self.primary_feature_dim)
        self.lfs_projection = nn.Linear(1024, self.primary_feature_dim)
        
        # Total tokens = primary model tokens + 2 F3Net tokens
        total_tokens = self.num_primary_tokens + 2
        
        # Create attention layer
        self.hybrid_attention = TransformerAttention(
            input_dim=self.primary_feature_dim,
            output_dim=total_tokens,
            last_dim=1  # Binary classification
        )
        
        # Initialize weights
        torch.nn.init.normal_(self.fad_projection.weight.data, 0.0, opt.init_gain)
        torch.nn.init.normal_(self.lfs_projection.weight.data, 0.0, opt.init_gain)
        for name, params in self.hybrid_attention.named_parameters():
            torch.nn.init.normal_(params, 0.0, opt.init_gain)
        
        if self.use_both:
            if isinstance(self.clip_projection, nn.Linear):
                torch.nn.init.normal_(self.clip_projection.weight.data, 0.0, opt.init_gain)
            if isinstance(self.effort_projection, nn.Linear):
                torch.nn.init.normal_(self.effort_projection.weight.data, 0.0, opt.init_gain)
        
        # Setup parameters for optimization
        self.setup_optimization_params()
        
        # Setup optimizer
        if opt.isTrain:
            if opt.optim == 'adam':
                self.optimizer = torch.optim.AdamW(self.params, lr=opt.lr, betas=(opt.beta1, 0.999), weight_decay=opt.weight_decay)
            elif opt.optim == 'sgd':
                self.optimizer = torch.optim.SGD(self.params, lr=opt.lr, momentum=0.0, weight_decay=opt.weight_decay)
            else:
                raise ValueError("optim should be [adam, sgd]")
            
            self.loss_fn = nn.BCEWithLogitsLoss()
        else:
            self.optimizer = None
            self.loss_fn = None
        
        # Move everything to GPU
        self.to(opt.gpu_ids[0])
        self.model.to(opt.gpu_ids[0])

    def setup_optimization_params(self):
        """Setup parameters for optimization with fine-grained control"""
        if self.opt.fix_backbone:
            self.params = []
            
            # Always train F3Net components
            self.params.extend(self.FAD_head.parameters())
            self.params.extend(self.FAD_xcep.parameters())
            self.params.extend(self.FAD_channel_reduce.parameters())
            self.params.extend(self.FAD_bn_reduce.parameters())
            self.params.extend(self.LFS_head.parameters())
            self.params.extend(self.LFS_xcep.parameters())
            self.params.extend(self.LFS_channel_reduce.parameters())
            self.params.extend(self.LFS_bn_reduce.parameters())
            
            # Always train projection and fusion layers
            self.params.extend(self.fad_projection.parameters())
            self.params.extend(self.lfs_projection.parameters())
            self.params.extend(self.hybrid_attention.parameters())
            
            # Handle CLIP model (always frozen when fix_backbone=True)
            for p in self.model.parameters():
                p.requires_grad = False
            
            # Handle Effort model
            if self.model_effort is not None:
                train_effort_residual = getattr(self.opt, 'train_effort_residual', False)
                
                if train_effort_residual:
                    print("Training Effort residual components (S, U, V) only")
                    # Only train the residual SVD components
                    for name, param in self.model_effort.named_parameters():
                        if 'detector' in name and any(x in name for x in ['S_residual', 'U_residual', 'V_residual']):
                            self.params.append(param)
                            param.requires_grad = True
                            print(f"  Training: {name}")
                        else:
                            param.requires_grad = False
                    
                    # Optionally also train the classifier head
                    if getattr(self.opt, 'train_effort_head', True):
                        print("Also training Effort classifier head")
                        for name, param in self.model_effort.named_parameters():
                            if 'head' in name or 'classifier' in name:
                                self.params.append(param)
                                param.requires_grad = True
                                print(f"  Training: {name}")
                else:
                    print("Freezing entire Effort model")
                    for p in self.model_effort.parameters():
                        p.requires_grad = False
            
            # Handle projection layers if using both models
            if self.use_both:
                if isinstance(self.clip_projection, nn.Linear):
                    self.params.extend(self.clip_projection.parameters())
                if isinstance(self.effort_projection, nn.Linear):
                    self.params.extend(self.effort_projection.parameters())
            
            print(f"Total trainable parameters: {sum(p.numel() for p in self.params if p.requires_grad)}")
            print("Fixed CLIP backbone + F3Net components + fusion layers are trainable")
            
        else:
            print("Training all parameters")
            self.params = list(self.parameters())

    def extract_clip_features(self, images):
        """Extract features from original CLIP model"""
        if hasattr(self.model, 'attention_head'):
            # For attention-based models
            captured_features = []
            original_forward = self.model.attention_head.forward
            
            def capture_forward(x):
                captured_features.append(x.clone())
                return original_forward(x)
            
            self.model.attention_head.forward = capture_forward
            _ = self.model(images)
            self.model.attention_head.forward = original_forward
            
            if captured_features:
                return captured_features[0]  # [batch, num_tokens, dim]
        else:
            # For FC-based models
            with torch.no_grad():
                self.model.model.eval()
                clip_feature = self.model.model.encode_image(images)
                self.model.model.train()
                return clip_feature.unsqueeze(1)  # [batch, 1, dim]

    def extract_effort_features(self, images):
        """Extract features from Effort model"""
        # Effort expects 224x224 images
        if images.shape[-1] != 224:
            images = F.interpolate(images, size=(224, 224), mode='bilinear', align_corners=False)
        
        # Use the extract_features method from EffortDetector
        features = self.model_effort.extract_features(images)
        return features  # [batch, 1024]

    def forward(self):
        """Forward pass combining features based on configuration"""
        all_features = []
        
        if self.use_both:
            # Use both CLIP and Effort features
            # Get CLIP features
            clip_features = self.extract_clip_features(self.input)
            for i in range(clip_features.size(1)):
                feat = clip_features[:, i, :]
                if isinstance(self.clip_projection, nn.Linear):
                    feat = self.clip_projection(feat)
                all_features.append(feat)
            
            # Get Effort features
            effort_features = self.extract_effort_features(self.input)
            if isinstance(self.effort_projection, nn.Linear):
                effort_features = self.effort_projection(effort_features)
            all_features.append(effort_features)
            
        elif self.use_effort:
            # Use only Effort features
            effort_features = self.extract_effort_features(self.input)
            all_features.append(effort_features)