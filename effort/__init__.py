# /home/dahye/workspace/demo/power-ranger-demo/effort/__init__.py
import sys
import os

# Add paths for DeepfakeBench
current_dir = os.path.dirname(os.path.abspath(__file__))
effort_aigi_path = os.path.join(current_dir, 'Effort-AIGI-Detection')
sys.path.append(current_dir)
sys.path.append(effort_aigi_path)
sys.path.append(os.path.join(effort_aigi_path, 'DeepfakeBench'))
sys.path.append(os.path.join(effort_aigi_path, 'DeepfakeBench', 'training'))

# Try to import - don't fail if import doesn't work
try:
    from .effort_detector import EffortDetector, SVDResidualLinear, apply_svd_residual_to_self_attn
    __all__ = ['EffortDetector', 'SVDResidualLinear', 'apply_svd_residual_to_self_attn']
except ImportError as e:
    print(f"Warning: Could not import effort_detector: {e}")
    __all__ = []