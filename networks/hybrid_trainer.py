# last updated: 2025-10-22 02:02 am - Shuffle + Original을 Frozen Ortho에 넣는 버전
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

# hybrid_trainer.py에 추가

class EffortWithShuffle(nn.Module):
    """Effort 모델에 CLIP과 동일한 shuffle 메커니즘 적용"""
    
    def __init__(self, effort_model, shuffle_times=1, original_times=1, patch_size=32):
        super().__init__()
        self.effort_model = effort_model
        self.shuffle_times = shuffle_times
        self.original_times = original_times
        self.patch_size = patch_size
    
    def shuffle_patches(self, x, patch_size):
        """CLIP과 동일한 shuffle 함수"""
        B, C, H, W = x.size()
        patches = F.unfold(x, kernel_size=patch_size, stride=patch_size, dilation=1)
        shuffled_patches = patches[:, :, torch.randperm(patches.size(-1))]
        shuffled_images = F.fold(shuffled_patches, output_size=(H, W), 
                                kernel_size=patch_size, stride=patch_size)
        return shuffled_images
    
    def forward(self, x):
        """CLIP과 동일한 방식으로 shuffle + original 특징 생성"""
        features = []
        
        with torch.no_grad():
            self.effort_model.eval()
            
            # 1. Shuffled views
            for i in range(self.shuffle_times):
                shuffled = self.shuffle_patches(x, self.patch_size)
                feat = self.effort_model.extract_features(shuffled)
                features.append(feat)
            
            # 2. Original views
            for i in range(self.original_times):
                feat = self.effort_model.extract_features(x)
                features.append(feat)
            
            if self.effort_model.training:
                self.effort_model.train()
        
        # Stack: [batch, shuffle_times + original_times, 1024]
        return torch.stack(features, dim=1)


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
        self.device = torch.device(f'cuda:{opt.gpu_ids[0]}')

        # Initialize original CLIP model (always loaded for compatibility)
        self.model = get_model(opt)
        print(f"Loaded original CLIP model: {self.model.__class__.__name__}")
        
        # Initialize Effort model if requested
        self.use_effort = getattr(opt, 'use_effort', False)
        self.model_effort = None
        
        print(f"use_effort flag: {self.use_effort}")
        
        if self.use_effort:
            print("Initializing Effort model as additional feature extractor...")
            effort_checkpoint = getattr(opt, 'effort_checkpoint', None)
            
            try:
                # Initialize Effort (on CPU first)
                # self.model_effort = EffortDetector(
                #     num_classes=2,
                #     use_pretrained=True,
                #     checkpoint_path=effort_checkpoint
                # ).to(self.device)
                base_effort = EffortDetector(
                    num_classes=2,
                    use_pretrained=True,
                    checkpoint_path=effort_checkpoint
                ).to(self.device)
                print(f"✓ Effort model created successfully (on CPU)")
                # 🆕 Shuffle wrapper 적용 (CLIP과 동일한 방식)
                self.model_effort = EffortWithShuffle(
                    effort_model=base_effort,
                    shuffle_times=opt.shuffle_times,
                    original_times=opt.original_times,
                    patch_size=opt.patch_size[0] if isinstance(opt.patch_size, list) else opt.patch_size
                ).to(self.device)
            except Exception as e:
                print(f"✗ Failed to initialize Effort model: {e}")
                import traceback
                traceback.print_exc()
                raise
        else:
            print("Effort model not requested, skipping initialization")
            
        # Initialize F3Net components
        self.init_f3net_components()
        
        # Load F3Net pretrained weights if provided
        if hasattr(opt, 'f3net_checkpoint') and opt.f3net_checkpoint:
            self.load_f3net_checkpoint(opt.f3net_checkpoint)
        
        # Determine feature dimensions based on which model we're using
        if self.use_effort:
            # When using Effort, we use 1024-dim features
            self.primary_feature_dim = 1024
            # self.num_primary_tokens = 1  # Effort outputs single feature vector
            self.num_primary_tokens = opt.shuffle_times + opt.original_times # Shuffle + Original을 Frozen Ortho에 넣는 버전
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
        
        # Move everything to GPU - EXPLICIT GPU ALLOCATION
        device = f'cuda:{opt.gpu_ids[0]}'
        self.device = torch.device(device)
        print(f"\n{'='*60}")
        print(f"Moving all models to GPU {opt.gpu_ids[0]}...")
        print(f"{'='*60}")
        
        # Move CLIP model to GPU
        self.model = self.model.to(device)
        print(f"✓ Moved CLIP model to GPU {opt.gpu_ids[0]}")
        
        # Move F3Net components to GPU
        self.FAD_head = self.FAD_head.to(device)
        self.FAD_xcep = self.FAD_xcep.to(device)
        self.FAD_channel_reduce = self.FAD_channel_reduce.to(device)
        self.FAD_bn_reduce = self.FAD_bn_reduce.to(device)
        self.LFS_head = self.LFS_head.to(device)
        self.LFS_xcep = self.LFS_xcep.to(device)
        self.LFS_channel_reduce = self.LFS_channel_reduce.to(device)
        self.LFS_bn_reduce = self.LFS_bn_reduce.to(device)
        self.fad_projection = self.fad_projection.to(device)
        self.lfs_projection = self.lfs_projection.to(device)
        self.hybrid_attention = self.hybrid_attention.to(device)
        print(f"✓ Moved F3Net components to GPU {opt.gpu_ids[0]}")
        
        # Move Effort model to GPU if exists
        if self.model_effort is not None:
            self.model_effort = self.model_effort.to(device)
            print(f"✓ Moved Effort model to GPU {opt.gpu_ids[0]}")
            
            # Verify GPU allocation
            if next(self.model_effort.parameters()).is_cuda:
                print(f"✓ Effort model parameters are on CUDA")
                # Check which GPU
                device_id = next(self.model_effort.parameters()).get_device()
                print(f"✓ Effort model is on GPU: {device_id}")
            else:
                print(f"✗ WARNING: Effort model parameters are NOT on GPU!")
        
        # Move projection layers if using both models
        if self.use_both:
            if isinstance(self.clip_projection, nn.Linear):
                self.clip_projection = self.clip_projection.to(device)
            if isinstance(self.effort_projection, nn.Linear):
                self.effort_projection = self.effort_projection.to(device)
            print(f"✓ Moved projection layers to GPU {opt.gpu_ids[0]}")
        
        print(f"{'='*60}\n")

    def init_f3net_components(self):
        """Initialize F3Net FAD and LFS components"""
        # Use 256x256 to match F3Net pretrained checkpoint
        img_size = 256
        
        # FAD components
        self.FAD_head = FAD_Head(img_size)
        self.FAD_xcep = Xception(1)
        
        # Store original conv1 weights for initialization
        conv1_data = self.FAD_xcep.conv1.weight.data.clone()
        
        # Modify conv1 for 12 channels (FAD output)
        self.FAD_xcep.conv1 = nn.Conv2d(12, 32, 3, 2, 0, bias=False)
        # Initialize the new conv1 with repeated original weights
        for i in range(4):
            self.FAD_xcep.conv1.weight.data[:, i*3:(i+1)*3, :, :] = conv1_data / 4.0
        
        # FAD channel reduction
        self.FAD_channel_reduce = nn.Conv2d(2048, 1024, kernel_size=1, stride=1, padding=0, bias=False)
        self.FAD_bn_reduce = nn.BatchNorm2d(1024)
        
        # LFS components (using same img_size as FAD)
        self.LFS_head = LFS_Head(img_size, window_size=10, M=6)
        self.LFS_xcep = Xception(1)
        
        # Store original conv1 weights for initialization
        conv1_data = self.LFS_xcep.conv1.weight.data.clone()
        
        # Modify conv1 for 6 channels (LFS output)
        self.LFS_xcep.conv1 = nn.Conv2d(6, 32, 3, 1, 0, bias=False)
        # Initialize the new conv1 with repeated original weights
        for i in range(2):
            self.LFS_xcep.conv1.weight.data[:, i*3:(i+1)*3, :, :] = conv1_data / 2.0
        
        # LFS channel reduction
        self.LFS_channel_reduce = nn.Conv2d(2048, 1024, kernel_size=1, stride=1, padding=0, bias=False)
        self.LFS_bn_reduce = nn.BatchNorm2d(1024)
        
        self.relu = nn.ReLU(inplace=True)

    def load_f3net_checkpoint(self, checkpoint_path):
        """Load pretrained F3Net checkpoint"""
        print(f"Loading F3Net checkpoint from {checkpoint_path}")
        try:
            state_dict = torch.load(checkpoint_path, map_location='cpu')
            
            # The checkpoint might be from DataParallel, so we need to handle 'module.' prefix
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith('module.'):
                    k = k[7:]  # remove 'module.' prefix
                new_state_dict[k] = v
            
            # Load weights for FAD components
            fad_head_dict = {k.replace('FAD_head.', ''): v for k, v in new_state_dict.items() if k.startswith('FAD_head.')}
            if fad_head_dict:
                self.FAD_head.load_state_dict(fad_head_dict, strict=False)
                print("Loaded FAD_head weights")
            
            # Load FAD_xcep weights but skip conv1 since we've already modified it
            fad_xcep_dict = {k.replace('FAD_xcep.', ''): v for k, v in new_state_dict.items() 
                           if k.startswith('FAD_xcep.') and 'conv1' not in k}
            if fad_xcep_dict:
                self.FAD_xcep.load_state_dict(fad_xcep_dict, strict=False)
                print("Loaded FAD_xcep weights (excluding conv1)")
            
            # Load weights for LFS components
            lfs_head_dict = {k.replace('LFS_head.', ''): v for k, v in new_state_dict.items() if k.startswith('LFS_head.')}
            if lfs_head_dict:
                self.LFS_head.load_state_dict(lfs_head_dict, strict=False)
                print("Loaded LFS_head weights")
            
            # Load LFS_xcep weights but skip conv1 since we've already modified it
            lfs_xcep_dict = {k.replace('LFS_xcep.', ''): v for k, v in new_state_dict.items() 
                           if k.startswith('LFS_xcep.') and 'conv1' not in k}
            if lfs_xcep_dict:
                self.LFS_xcep.load_state_dict(lfs_xcep_dict, strict=False)
                print("Loaded LFS_xcep weights (excluding conv1)")
            
            # Try to load channel reduction layers if they exist
            fad_reduce_dict = {k.replace('FAD_channel_reduce.', ''): v for k, v in new_state_dict.items() if k.startswith('FAD_channel_reduce.')}
            if fad_reduce_dict:
                self.FAD_channel_reduce.load_state_dict(fad_reduce_dict, strict=False)
                print("Loaded FAD_channel_reduce weights")
            
            print("Successfully loaded F3Net checkpoint")
        except Exception as e:
            print(f"Warning: Failed to load F3Net checkpoint: {e}")
            print("Continuing with randomly initialized F3Net weights")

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
                        if any(x in name for x in ['S_residual', 'U_residual', 'V_residual']):
                            self.params.append(param)
                            param.requires_grad = True
                            print(f"  Training: {name}")
                        else:
                            param.requires_grad = False
                    
                    # Optionally also train the classifier head
                    if getattr(self.opt, 'train_effort_head', True):
                        print("Also training Effort classifier head")
                        for name, param in self.model_effort.named_parameters():
                            if 'head' in name:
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
            
            trainable_params = sum(p.numel() for p in self.params if p.requires_grad)
            total_params = sum(p.numel() for p in self.parameters())
            print(f"\nTotal parameters: {total_params:,}")
            print(f"Trainable parameters: {trainable_params:,}")
            print(f"Frozen parameters: {total_params - trainable_params:,}")
            print("Fixed CLIP backbone + F3Net components + fusion layers are trainable\n")
            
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

    # def extract_effort_features(self, images):
    #     """Extract features from Effort model"""
    #     if self.model_effort is None:
    #         raise RuntimeError("Effort model is not initialized but use_effort is True")
        
    #     # Effort expects 224x224 images (already at correct size)
    #     # Use the extract_features method from EffortDetector
    #     with torch.no_grad():
    #         self.model_effort.eval()
    #         features = self.model_effort.extract_features(images)
    #         if self.training:
    #             self.model_effort.train()
    #     return features  # [batch, 1024]
    def extract_effort_features(self, images):
        """Extract features from Effort model (with shuffle)"""
        if self.model_effort is None:
            raise RuntimeError("Effort model is not initialized")
        
        # EffortWithShuffle의 forward가 자동으로 shuffle 처리
        return self.model_effort(images)  # [batch, shuffle+original, 1024]

    def extract_f3net_features(self, x_f3net):
        """Extract FAD and LFS features from F3Net separately"""
        # FAD branch
        fea_FAD = self.FAD_head(x_f3net)
        fea_FAD = self.FAD_xcep.features(fea_FAD)  # [N, 2048, 9, 9]
        fea_FAD = self.FAD_channel_reduce(fea_FAD)  # [N, 1024, 9, 9]
        fea_FAD = self.FAD_bn_reduce(fea_FAD)
        fea_FAD = self.relu(fea_FAD)
        fea_FAD = F.adaptive_avg_pool2d(fea_FAD, (1, 1))
        fea_FAD = fea_FAD.view(fea_FAD.size(0), -1)  # [N, 1024]
        
        # LFS branch
        fea_LFS = self.LFS_head(x_f3net)
        fea_LFS = self.LFS_xcep.features(fea_LFS)  # [N, 2048, 9, 9]
        fea_LFS = self.LFS_channel_reduce(fea_LFS)  # [N, 1024, 9, 9]
        fea_LFS = self.LFS_bn_reduce(fea_LFS)
        fea_LFS = self.relu(fea_LFS)
        fea_LFS = F.adaptive_avg_pool2d(fea_LFS, (1, 1))
        fea_LFS = fea_LFS.view(fea_LFS.size(0), -1)  # [N, 1024]
        
        # Return FAD and LFS features separately
        return fea_FAD, fea_LFS

    def set_input(self, input):
        self.input = input[0].to(self.device)
        self.label = input[1].to(self.device).float()

    def __call__(self, x):
        """Make HybridTrainer callable for validation"""
        self.input = x
        self.forward()
        return self.output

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
            
            # # Get Effort features
            # if self.model_effort is not None:
            #     effort_features = self.extract_effort_features(self.input)
            #     if isinstance(self.effort_projection, nn.Linear):
            #         effort_features = self.effort_projection(effort_features)
            #     all_features.append(effort_features)
            # else:
            #     raise RuntimeError("use_both_clip_effort is True but Effort model is not initialized")

            # Effort features (이제 CLIP과 동일한 형태)
            effort_features = self.extract_effort_features(self.input)
            for i in range(effort_features.size(1)):
                feat = effort_features[:, i, :]
                if isinstance(self.effort_projection, nn.Linear):
                    feat = self.effort_projection(feat)
                all_features.append(feat)

        # elif self.use_effort:
        #     # Use only Effort features
        #     if self.model_effort is not None:
        #         effort_features = self.extract_effort_features(self.input)
        #         all_features.append(effort_features)
        #     else:
        #         raise RuntimeError("use_effort is True but Effort model is not initialized")
        elif self.use_effort:
            # Effort only (이제 여러 토큰)
            effort_features = self.extract_effort_features(self.input)
            for i in range(effort_features.size(1)):
                all_features.append(effort_features[:, i, :])
        else:
            # Use only CLIP features (original behavior)
            clip_features = self.extract_clip_features(self.input)
            for i in range(clip_features.size(1)):
                all_features.append(clip_features[:, i, :])
        
        # Resize input to 256x256 for F3Net
        x_f3net = F.interpolate(self.input, size=(256, 256), mode='bilinear', align_corners=False)
        
        # Get F3Net features separately
        fad_features, lfs_features = self.extract_f3net_features(x_f3net)
        
        # Project F3Net features to match primary dimension
        fad_projected = self.fad_projection(fad_features)
        lfs_projected = self.lfs_projection(lfs_features)
        
        # Add F3Net features as separate tokens
        all_features.append(fad_projected)
        all_features.append(lfs_projected)
        
        # Stack all features into a tensor
        stacked_features = torch.stack(all_features, dim=1)
        
        # Pass through hybrid attention layer
        self.output = self.hybrid_attention(stacked_features)

    def get_loss(self):
        if self.loss_fn is None:
            raise RuntimeError("Loss function not available in test mode")
        return self.loss_fn(self.output.squeeze(1), self.label)

    def optimize_parameters(self):
        if self.optimizer is None:
            raise RuntimeError("Optimizer not available in test mode")
        self.forward()
        self.loss = self.loss_fn(self.output.squeeze(1), self.label)
        self.optimizer.zero_grad()
        self.loss.backward()
        self.optimizer.step()

    def save_networks(self, save_filename):
        """Override to save all hybrid model components"""
        save_path = os.path.join(self.save_dir, save_filename)
        
        # Create a comprehensive state dict with all components
        state_dict = {
            # CLIP model components
            'clip_model': self.model.state_dict(),
            
            # F3Net components
            'FAD_head': self.FAD_head.state_dict(),
            'FAD_xcep': self.FAD_xcep.state_dict(),
            'FAD_channel_reduce': self.FAD_channel_reduce.state_dict(),
            'FAD_bn_reduce': self.FAD_bn_reduce.state_dict(),
            'LFS_head': self.LFS_head.state_dict(),
            'LFS_xcep': self.LFS_xcep.state_dict(),
            'LFS_channel_reduce': self.LFS_channel_reduce.state_dict(),
            'LFS_bn_reduce': self.LFS_bn_reduce.state_dict(),
            
            # Projection layers
            'fad_projection': self.fad_projection.state_dict(),
            'lfs_projection': self.lfs_projection.state_dict(),
            
            # Hybrid attention layer
            'hybrid_attention': self.hybrid_attention.state_dict(),
            
            # Training state
            'total_steps': self.total_steps,
            'opt': self.opt,
        }
        
        # Save Effort model if it exists
        if self.model_effort is not None:
            state_dict['effort_model'] = self.model_effort.state_dict()
        
        # Save projection layers if using both models
        if self.use_both:
            if isinstance(self.clip_projection, nn.Linear):
                state_dict['clip_projection'] = self.clip_projection.state_dict()
            if isinstance(self.effort_projection, nn.Linear):
                state_dict['effort_projection'] = self.effort_projection.state_dict()
        
        # Only save optimizer if it exists (training mode)
        if self.optimizer is not None:
            state_dict['optimizer'] = self.optimizer.state_dict()
        
        torch.save(state_dict, save_path)
        print(f"Saved hybrid model checkpoint to {save_path}")

    def load_networks(self, load_filename):
        """Load a saved hybrid model checkpoint"""
        load_path = os.path.join(self.save_dir, load_filename)
        if not os.path.exists(load_path):
            print(f"Checkpoint {load_path} not found")
            return
        
        print(f"Loading hybrid model checkpoint from {load_path}")
        state_dict = torch.load(load_path, map_location=self.device)
        
        # Load each component
        if 'clip_model' in state_dict:
            self.model.load_state_dict(state_dict['clip_model'])
        
        if 'FAD_head' in state_dict:
            self.FAD_head.load_state_dict(state_dict['FAD_head'])
        if 'FAD_xcep' in state_dict:
            self.FAD_xcep.load_state_dict(state_dict['FAD_xcep'])
        if 'FAD_channel_reduce' in state_dict:
            self.FAD_channel_reduce.load_state_dict(state_dict['FAD_channel_reduce'])
        if 'FAD_bn_reduce' in state_dict:
            self.FAD_bn_reduce.load_state_dict(state_dict['FAD_bn_reduce'])
            
        if 'LFS_head' in state_dict:
            self.LFS_head.load_state_dict(state_dict['LFS_head'])
        if 'LFS_xcep' in state_dict:
            self.LFS_xcep.load_state_dict(state_dict['LFS_xcep'])
        if 'LFS_channel_reduce' in state_dict:
            self.LFS_channel_reduce.load_state_dict(state_dict['LFS_channel_reduce'])
        if 'LFS_bn_reduce' in state_dict:
            self.LFS_bn_reduce.load_state_dict(state_dict['LFS_bn_reduce'])
            
        if 'fad_projection' in state_dict:
            self.fad_projection.load_state_dict(state_dict['fad_projection'])
        if 'lfs_projection' in state_dict:
            self.lfs_projection.load_state_dict(state_dict['lfs_projection'])
            
        if 'hybrid_attention' in state_dict:
            self.hybrid_attention.load_state_dict(state_dict['hybrid_attention'])
        
        # Load Effort model if present
        if 'effort_model' in state_dict and self.model_effort is not None:
            self.model_effort.load_state_dict(state_dict['effort_model'])
        
        # Load projection layers if using both models
        if self.use_both:
            if 'clip_projection' in state_dict and isinstance(self.clip_projection, nn.Linear):
                self.clip_projection.load_state_dict(state_dict['clip_projection'])
            if 'effort_projection' in state_dict and isinstance(self.effort_projection, nn.Linear):
                self.effort_projection.load_state_dict(state_dict['effort_projection'])
            
        if 'optimizer' in state_dict and self.optimizer is not None:
            self.optimizer.load_state_dict(state_dict['optimizer'])
            
        if 'total_steps' in state_dict:
            self.total_steps = state_dict['total_steps']
            
        print("Successfully loaded hybrid model checkpoint")

    def adjust_learning_rate(self, min_lr=1e-6):
        if self.optimizer is None:
            return False
        for param_group in self.optimizer.param_groups:
            param_group['lr'] /= 10.
            if param_group['lr'] < min_lr:
                return False
        return True