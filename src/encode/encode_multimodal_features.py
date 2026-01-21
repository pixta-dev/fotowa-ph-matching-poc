"""
Multi-Modal Feature Extraction for Photography Style Clustering

This script extracts and combines multiple types of features:
1. Content/Semantic: DinoV3 embeddings (or load existing)
2. Color Style: HSV and Lab color histograms
3. Texture: Local Binary Patterns (LBP) and Gabor filters

All features are normalized and concatenated into a unified embedding.
"""

import os
import sys
import torch
import pandas as pd
from PIL import Image
import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import cv2
from skimage.feature import local_binary_pattern
from skimage.filters import gabor
from scipy.stats import entropy
import warnings
warnings.filterwarnings('ignore')

from ultralytics import YOLO

# GPU imports
try:
    import cupy as cp
    import cupy.cuda.runtime as cuda_runtime
    CUPY_AVAILABLE = True
    print(f"CuPy available. Using GPU: {cuda_runtime.getDevice()}")
except ImportError:
    print("CuPy not available. Falling back to CPU.")
    cp = np
    CUPY_AVAILABLE = False

try:
    import torch.cuda
    TORCH_CUDA_AVAILABLE = torch.cuda.is_available()
    if TORCH_CUDA_AVAILABLE:
        print(f"PyTorch CUDA available. Device count: {torch.cuda.device_count()}")
    else:
        print("PyTorch CUDA not available.")
except:
    TORCH_CUDA_AVAILABLE = False

# --- Configuration ---
ROOT_PATH = "/mnt/md0/data/sonanh/fotowa_images"
CSV_FILE_PATH = "/home/sonanhbui/projects/photographer-matching-poc/data/portfolios_with_s3_path.csv"
DEVICE = "cuda:2"

if TORCH_CUDA_AVAILABLE and "cuda" in DEVICE:
    try:
        torch.cuda.set_device(DEVICE)
        print(f"Set PyTorch device to {DEVICE}")
        if CUPY_AVAILABLE:
            device_id = int(DEVICE.split(':')[-1])
            cp.cuda.Device(device_id).use()
            print(f"Set CuPy device to {device_id}")
    except Exception as e:
        print(f"Could not set GPU device: {e}")
        DEVICE = "cpu"
else:
    DEVICE = "cpu"

BATCH_SIZE = 64  # Lower batch size since we're extracting more features
NUM_WORKERS = 8
SAVE_INTERVAL = 500  # Save progress every N images

# Feature extraction configuration
FEATURE_CONFIG = {
    'use_dinov3': True,  # Use existing DinoV3 features
    'use_color_hsv': True,  # HSV color histogram
    'use_color_lab': True,  # Lab color histogram  
    'use_lbp': True,  # Local Binary Patterns for texture
    'use_gabor': True,  # Gabor filters for texture
    'use_edge_stats': True,  # Edge detection statistics
    'use_object_position': True, # Bounding box of the main object
}

# Color histogram configuration
COLOR_CONFIG = {
    'hsv_bins': (8, 8, 8),  # H, S, V bins
    'lab_bins': (8, 8, 8),  # L, a, b bins
}

# Texture configuration
TEXTURE_CONFIG = {
    'lbp_radius': 3,
    'lbp_points': 24,
    'gabor_frequencies': [0.1, 0.2, 0.4],  # Multiple scales
    'gabor_orientations': [0, np.pi/4, np.pi/2, 3*np.pi/4],  # Multiple orientations
}

# Path setup
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
EMBEDDINGS_DIR = os.path.join(PROJECT_ROOT, "embeddings")

# Input: existing DinoV3 features (if use_dinov3=True)
DINOV3_FEATURES_PATH = os.path.join(EMBEDDINGS_DIR, "image_features_dinov3.npz")

# Output: combined multi-modal features
OUTPUT_FILE = os.path.join(EMBEDDINGS_DIR, "image_features_multimodal.npz")
# Temporary file for incremental saves (before final combination)
TEMP_OUTPUT_FILE = os.path.join(EMBEDDINGS_DIR, "image_features_multimodal_temp.npz")

# DinoV3 setup (if computing fresh)
WEIGHTS_FILE = "/home/sonanhbui/projects/photographer-matching-poc/model/dinov3_vith16plus_pretrain_lvd1689m.pth"
DINOV3_REPO_PATH = os.path.join(PROJECT_ROOT, "repos", "dinov3")


class MultiModalImageDataset(Dataset):
    """Dataset that loads images for multi-modal feature extraction."""
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        image_id, image_path = self.records[idx]
        try:
            with Image.open(image_path) as img:
                image_rgb = img.convert("RGB")
                # Convert to numpy for feature extraction
                image_np = np.array(image_rgb)
            return image_id, image_np
        except Exception as e:
            # Return None for failed images
            return None


class MultiModalFeatureExtractor:
    """Extracts multiple types of features for photography style analysis."""

    def __init__(self, config=FEATURE_CONFIG):
        self.config = config
        self.use_gpu = CUPY_AVAILABLE or TORCH_CUDA_AVAILABLE
        print("\n=== Multi-Modal Feature Extractor Configuration ===")
        for feature_type, enabled in config.items():
            status = "✓" if enabled else "✗"
            print(f"{status} {feature_type}")
        print(f"GPU acceleration: {'✓' if self.use_gpu else '✗'}")
        print("=" * 52 + "\n")

        # Load YOLO model if configured
        self.yolo_model = None
        if self.config.get('use_object_position'):
            print("Loading YOLO model...")
            self.yolo_model = YOLO('yolov8l.pt')
            print("YOLO model loaded.")

        # Pre-allocate GPU memory for common operations
        if self.use_gpu and CUPY_AVAILABLE:
            self.gpu_temp = cp.zeros((256, 256, 3), dtype=cp.uint8)
    
    def extract_main_object_position(self, image_rgb):
        """
        Detects objects using YOLO and returns the normalized bounding box 
        (center_x, center_y, width, height) of the largest object.
        """
        if not self.yolo_model:
            return np.array([0.5, 0.5, 0.0, 0.0], dtype=np.float32)

        # Run YOLO inference
        results = self.yolo_model(image_rgb, verbose=False, device=DEVICE)
        
        # Get normalized bounding boxes [x_center, y_center, width, height]
        boxes_xywhn = results[0].boxes.xywhn

        if boxes_xywhn is None or len(boxes_xywhn) == 0:
            # Return a default central point with no size if no objects are detected
            return np.array([0.5, 0.5, 0.0, 0.0], dtype=np.float32)

        boxes_cpu = boxes_xywhn.cpu().numpy()
        
        # Calculate areas (width * height)
        areas = boxes_cpu[:, 2] * boxes_cpu[:, 3]
        
        # Find the index of the largest bounding box
        main_object_idx = np.argmax(areas)
        
        # Return the normalized coordinates of the main object
        return boxes_cpu[main_object_idx].astype(np.float32)
    
    def extract_color_histogram_hsv(self, image_rgb):
        """Extract color histogram in HSV color space."""
        # Use GPU acceleration if available
        if self.use_gpu and CUPY_AVAILABLE:
            # Convert to CuPy array
            image_gpu = cp.asarray(image_rgb)
            # Convert to HSV using CuPy (if available) or fall back to CPU
            try:
                # CuPy doesn't have cv2, so we need to do color conversion manually
                # For now, fall back to CPU but move histogram computation to GPU
                image_hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
                image_hsv_gpu = cp.asarray(image_hsv)
            except:
                image_hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
                image_hsv_gpu = cp.asarray(image_hsv)

            # Compute histogram on GPU
            hist_gpu = cp.histogramdd(
                image_hsv_gpu.reshape(-1, 3),
                bins=COLOR_CONFIG['hsv_bins'],
                range=[(0, 180), (0, 256), (0, 256)]
            )[0]

            # Normalize on GPU
            hist_gpu = hist_gpu.flatten()
            hist_gpu = hist_gpu / (hist_gpu.sum() + 1e-7)

            return hist_gpu.get()  # Convert back to numpy
        else:
            # CPU fallback
            image_hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)

            hist = cv2.calcHist(
                [image_hsv],
                [0, 1, 2],  # H, S, V channels
                None,
                COLOR_CONFIG['hsv_bins'],
                [0, 180, 0, 256, 0, 256]  # HSV ranges
            )

            # Normalize histogram
            hist = hist.flatten()
            hist = hist / (hist.sum() + 1e-7)

            return hist
    
    def extract_color_histogram_lab(self, image_rgb):
        """Extract color histogram in Lab color space."""
        # Use GPU acceleration if available
        if self.use_gpu and CUPY_AVAILABLE:
            # Convert to Lab on CPU (for now)
            image_lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
            image_lab_gpu = cp.asarray(image_lab)

            # Compute histogram on GPU
            hist_gpu = cp.histogramdd(
                image_lab_gpu.reshape(-1, 3),
                bins=COLOR_CONFIG['lab_bins'],
                range=[(0, 256), (0, 256), (0, 256)]
            )[0]

            # Normalize on GPU
            hist_gpu = hist_gpu.flatten()
            hist_gpu = hist_gpu / (hist_gpu.sum() + 1e-7)

            return hist_gpu.get()  # Convert back to numpy
        else:
            # CPU fallback
            image_lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)

            hist = cv2.calcHist(
                [image_lab],
                [0, 1, 2],  # L, a, b channels
                None,
                COLOR_CONFIG['lab_bins'],
                [0, 256, 0, 256, 0, 256]  # Lab ranges (approximated to 0-255)
            )

            # Normalize histogram
            hist = hist.flatten()
            hist = hist / (hist.sum() + 1e-7)

            return hist
    
    def extract_lbp_features(self, image_rgb):
        """Extract Local Binary Pattern texture features."""
        # Convert to grayscale
        image_gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

        if self.use_gpu and TORCH_CUDA_AVAILABLE:
            # Use PyTorch for GPU acceleration
            image_tensor = torch.from_numpy(image_gray).float().cuda().unsqueeze(0).unsqueeze(0)

            # Simple GPU-based texture features (as LBP is complex to implement on GPU)
            # Use convolution-based texture features instead
            kernel = torch.ones(3, 3).cuda() / 9.0
            kernel = kernel.unsqueeze(0).unsqueeze(0)

            # Mean filter
            mean_filtered = torch.nn.functional.conv2d(image_tensor, kernel, padding=1)

            # Standard deviation via variance
            variance = torch.nn.functional.conv2d(image_tensor**2, kernel, padding=1) - mean_filtered**2
            std_filtered = torch.sqrt(torch.clamp(variance, min=0))

            # Compute histogram statistics on GPU
            mean_hist = torch.histc(mean_filtered.flatten(), bins=16, min=0, max=255)
            std_hist = torch.histc(std_filtered.flatten(), bins=16, min=0, max=50)

            # Normalize and combine
            features = torch.cat([mean_hist / mean_hist.sum(), std_hist / std_hist.sum()]).cpu().numpy()
            return features
        else:
            # CPU fallback - use scikit-image LBP
            lbp = local_binary_pattern(
                image_gray,
                P=TEXTURE_CONFIG['lbp_points'],
                R=TEXTURE_CONFIG['lbp_radius'],
                method='uniform'
            )

            # Compute histogram of LBP
            n_bins = TEXTURE_CONFIG['lbp_points'] + 2  # uniform LBP bins
            hist, _ = np.histogram(
                lbp.ravel(),
                bins=n_bins,
                range=(0, n_bins),
                density=True
            )

            return hist
    
    def extract_gabor_features(self, image_rgb):
        """Extract Gabor filter texture features at multiple scales and orientations."""
        # Convert to grayscale
        image_gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

        if self.use_gpu and TORCH_CUDA_AVAILABLE:
            # Use PyTorch for GPU-based texture analysis
            image_tensor = torch.from_numpy(image_gray).float().cuda().unsqueeze(0).unsqueeze(0)

            features = []
            for sigma in [1.0, 2.0, 4.0]:  # Different scales
                for angle in [0, np.pi/4, np.pi/2, 3*np.pi/4]:  # Different orientations
                    # Create Gabor-like kernel using Gaussian + sinusoidal
                    # Simplified version using multiple Gaussian kernels at different orientations
                    kernel_size = int(6 * sigma) + 1
                    if kernel_size % 2 == 0:
                        kernel_size += 1

                    # Create oriented Gaussian kernel
                    x = torch.arange(-kernel_size//2 + 1, kernel_size//2 + 1).cuda()
                    y = torch.arange(-kernel_size//2 + 1, kernel_size//2 + 1).cuda()
                    X, Y = torch.meshgrid(x, y, indexing='ij')

                    # Rotate coordinates
                    X_rot = X * torch.cos(torch.tensor(angle).cuda()) - Y * torch.sin(torch.tensor(angle).cuda())
                    Y_rot = X * torch.sin(torch.tensor(angle).cuda()) + Y * torch.cos(torch.tensor(angle).cuda())

                    # Gaussian kernel
                    gaussian = torch.exp(-(X_rot**2 + Y_rot**2) / (2 * sigma**2))

                    # Apply filter
                    kernel = gaussian / gaussian.sum()
                    kernel = kernel.unsqueeze(0).unsqueeze(0)

                    filtered = torch.nn.functional.conv2d(image_tensor, kernel, padding=kernel_size//2)

                    # Compute statistics
                    features.extend([
                        filtered.mean().item(),
                        filtered.std().item()
                    ])

            return np.array(features)
        else:
            # CPU fallback - use scikit-image
            features = []

            for frequency in TEXTURE_CONFIG['gabor_frequencies']:
                for theta in TEXTURE_CONFIG['gabor_orientations']:
                    # Apply Gabor filter
                    real, imag = gabor(
                        image_gray,
                        frequency=frequency,
                        theta=theta
                    )

                    # Compute statistics of the filtered image
                    magnitude = np.sqrt(real**2 + imag**2)
                    features.extend([
                        np.mean(magnitude),
                        np.std(magnitude)
                    ])

            return np.array(features)
    
    def extract_edge_statistics(self, image_rgb):
        """Extract edge detection statistics."""
        # Convert to grayscale
        image_gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

        if self.use_gpu and TORCH_CUDA_AVAILABLE:
            # Use PyTorch for GPU-based edge detection
            image_tensor = torch.from_numpy(image_gray).float().cuda().unsqueeze(0).unsqueeze(0)

            # Sobel kernels for edge detection
            sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).cuda()
            sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).cuda()

            sobel_x = sobel_x.unsqueeze(0).unsqueeze(0)
            sobel_y = sobel_y.unsqueeze(0).unsqueeze(0)

            # Apply Sobel filters
            grad_x = torch.nn.functional.conv2d(image_tensor, sobel_x, padding=1)
            grad_y = torch.nn.functional.conv2d(image_tensor, sobel_y, padding=1)

            # Compute gradient magnitude and orientation
            magnitude = torch.sqrt(grad_x**2 + grad_y**2)
            orientation = torch.atan2(grad_y, grad_x)

            # Edge density (percentage of pixels above threshold)
            threshold = magnitude.mean() + magnitude.std()
            edges = (magnitude > threshold).float()
            edge_density = edges.mean().item()

            # Orientation histogram (8 bins)
            orientation_flat = orientation.flatten()
            hist = torch.histc(orientation_flat, bins=8, min=-np.pi, max=np.pi)
            hist = hist / hist.sum()  # Normalize

            features = np.concatenate([[edge_density], hist.cpu().numpy()])

            return features
        else:
            # CPU fallback - use OpenCV
            edges = cv2.Canny(image_gray, 100, 200)

            # Compute statistics
            edge_density = np.mean(edges > 0)

            # Edge orientation histogram using Sobel
            sobelx = cv2.Sobel(image_gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(image_gray, cv2.CV_64F, 0, 1, ksize=3)
            orientation = np.arctan2(sobely, sobelx)

            # Histogram of orientations (8 bins)
            hist, _ = np.histogram(orientation, bins=8, range=(-np.pi, np.pi), density=True)

            features = np.concatenate([[edge_density], hist])

            return features
    
    def extract_features(self, image_np):
        """Extract all configured features from an image."""
        features = []

        if self.config['use_color_hsv']:
            hsv_hist = self.extract_color_histogram_hsv(image_np)
            features.append(hsv_hist)

        if self.config['use_color_lab']:
            lab_hist = self.extract_color_histogram_lab(image_np)
            features.append(lab_hist)

        if self.config['use_lbp']:
            lbp_features = self.extract_lbp_features(image_np)
            features.append(lbp_features)

        if self.config['use_gabor']:
            gabor_features = self.extract_gabor_features(image_np)
            features.append(gabor_features)

        if self.config['use_edge_stats']:
            edge_features = self.extract_edge_statistics(image_np)
            features.append(edge_features)

        # Concatenate all features using GPU if available
        if self.use_gpu and CUPY_AVAILABLE and features:
            # Convert to CuPy arrays and concatenate on GPU
            features_gpu = [cp.asarray(feat) for feat in features]
            combined_gpu = cp.concatenate(features_gpu)
            combined = combined_gpu.get().astype(np.float32)
        else:
            # CPU concatenation
            combined = np.concatenate(features).astype(np.float32)

        return combined


def load_existing_dinov3_features(features_path):
    """Load existing DinoV3 features."""
    print(f"Loading existing DinoV3 features from {features_path}...")
    data = np.load(features_path)
    ids = data['ids']
    features = data['features']
    
    # Create a dictionary for easy lookup
    feature_dict = {img_id: feat for img_id, feat in zip(ids, features)}
    print(f"Loaded {len(feature_dict)} DinoV3 feature vectors (dim={features.shape[1]})")
    
    return feature_dict


def normalize_features(features, method='l2', use_gpu=False):
    """Normalize features to balance their influence."""
    if use_gpu and CUPY_AVAILABLE:
        features_gpu = cp.asarray(features)

        if method == 'l2':
            # L2 normalization (unit norm)
            norms = cp.linalg.norm(features_gpu, axis=1, keepdims=True)
            normalized = features_gpu / (norms + 1e-7)
        elif method == 'standard':
            # Z-score normalization
            mean = cp.mean(features_gpu, axis=0)
            std = cp.std(features_gpu, axis=0)
            normalized = (features_gpu - mean) / (std + 1e-7)
        else:
            normalized = features_gpu

        return normalized.get()
    else:
        # CPU fallback
        if method == 'l2':
            # L2 normalization (unit norm)
            norms = np.linalg.norm(features, axis=1, keepdims=True)
            return features / (norms + 1e-7)
        elif method == 'standard':
            # Z-score normalization
            mean = np.mean(features, axis=0)
            std = np.std(features, axis=0)
            return (features - mean) / (std + 1e-7)
        else:
            return features


def combine_feature_groups(feature_groups, weights=None, normalization='l2', use_gpu=False):
    """
    Combine multiple feature groups with optional weighting.

    Args:
        feature_groups: List of (name, features_array) tuples
        weights: Dict of feature_name -> weight, or None for equal weighting
        normalization: 'l2', 'standard', or None
        use_gpu: Whether to use GPU acceleration
    """
    if weights is None:
        weights = {name: 1.0 for name, _ in feature_groups}

    combined_features = []

    for name, features in feature_groups:
        # Normalize each feature group separately
        if normalization:
            features_norm = normalize_features(features, method=normalization, use_gpu=use_gpu)
        else:
            features_norm = features

        # Apply weight
        weight = weights.get(name, 1.0)

        if use_gpu and CUPY_AVAILABLE:
            features_weighted = cp.asarray(features_norm) * weight
            combined_features.append(features_weighted.get())
        else:
            features_weighted = features_norm * weight
            combined_features.append(features_weighted)

        print(f"  {name}: shape={features.shape}, weight={weight}")

    # Concatenate all feature groups
    if use_gpu and CUPY_AVAILABLE:
        combined_gpu = cp.hstack([cp.asarray(feat) for feat in combined_features])
        combined = combined_gpu.get()
    else:
        combined = np.hstack(combined_features)

    return combined


def get_all_images(csv_file_path):
    """Load image paths from CSV."""
    df = pd.read_csv(csv_file_path)
    df["image_path"] = df["image_path"].apply(lambda x: os.path.join(ROOT_PATH, x))
    return df[["id", "image_path"]].to_records(index=False)


def collate_fn_filter_none(batch):
    """Filter out None values from batch."""
    batch = [b for b in batch if b is not None]
    if not batch:
        return None, None
    
    ids = [b[0] for b in batch]
    images = [b[1] for b in batch]
    return ids, images


def load_existing_features(output_path):
    """Load existing features and return IDs, visual features, and dinov3 features."""
    if not os.path.exists(output_path):
        return [], [], [], [], None
    
    print(f"Found existing features file: {output_path}. Loading...")
    try:
        data = np.load(output_path, allow_pickle=True)
        if 'ids' not in data or 'visual_features' not in data:
            print("WARNING: Existing file missing required keys. Starting fresh.")
            return [], [], [], [], None
        
        ids = data['ids'].tolist()
        visual_features = data['visual_features'].tolist()
        dinov3_features = data.get('dinov3_features', []).tolist() if 'dinov3_features' in data else []
        position_features = data.get('position_features', []).tolist() if 'position_features' in data else []
        metadata = str(data['metadata']) if 'metadata' in data else None
        
        print(f"Loaded {len(ids)} already-processed images.")
        return ids, visual_features, dinov3_features, position_features, metadata
    except Exception as e:
        print(f"WARNING: Could not load existing file ({e}). Starting fresh.")
        return [], [], [], [], None


def save_features_incremental(output_path, ids, visual_features, dinov3_features=None, position_features=None, metadata=None):
    """Save features incrementally to compressed NPZ file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    save_dict = {
        'ids': np.array(ids),
        'visual_features': np.array(visual_features, dtype=np.float32)
    }
    
    if dinov3_features:
        save_dict['dinov3_features'] = np.array(dinov3_features, dtype=np.float32)
    
    if position_features:
        save_dict['position_features'] = np.array(position_features, dtype=np.float32)

    if metadata:
        save_dict['metadata'] = metadata
    
    np.savez_compressed(output_path, **save_dict)


def save_combined_features(output_path, ids, combined_features, metadata=None, **kwargs):
    """Save final combined features and individual groups to compressed NPZ file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    save_dict = {
        'ids': np.array(ids),
        'features': np.array(combined_features, dtype=np.float32)
    }
    
    if metadata:
        save_dict['metadata'] = metadata

    # Save individual feature groups
    for key, value in kwargs.items():
        if value is not None:
            save_dict[key] = np.array(value, dtype=np.float32)
    
    np.savez_compressed(output_path, **save_dict)


def main():
    print("\n" + "="*60)
    print("  Multi-Modal Photography Style Feature Extraction")
    print("="*60 + "\n")
    
    # Load image list
    all_images = get_all_images(CSV_FILE_PATH)
    print(f"Found {len(all_images)} images in CSV.\n")
    
    # Initialize feature extractor
    extractor = MultiModalFeatureExtractor(FEATURE_CONFIG)
    
    # Load existing DinoV3 features if configured
    dinov3_dict = None
    if FEATURE_CONFIG['use_dinov3']:
        if os.path.exists(DINOV3_FEATURES_PATH):
            dinov3_dict = load_existing_dinov3_features(DINOV3_FEATURES_PATH)
        else:
            print(f"WARNING: DinoV3 features not found at {DINOV3_FEATURES_PATH}")
            print("Continuing without DinoV3 features. Set use_dinov3=False to suppress this warning.\n")
            FEATURE_CONFIG['use_dinov3'] = False
    
    # --- Resume from existing features if available ---
    image_ids, visual_features_list, dinov3_features_list, position_features_list, _ = load_existing_features(TEMP_OUTPUT_FILE)
    processed_ids = set(image_ids)
    
    # Filter out already-processed images
    unprocessed_images = [
        (img_id, path) for img_id, path in all_images if img_id not in processed_ids
    ]
    
    if not unprocessed_images:
        print("No new images to process. All images already processed!")
        print(f"Proceeding to combine {len(image_ids)} features...\n")
    else:
        print(f"Found {len(unprocessed_images)} new images to process.")
        print(f"Resuming with {len(processed_ids)} images already processed.\n")
        
        # Create dataset and dataloader for unprocessed images
        dataset = MultiModalImageDataset(records=unprocessed_images)
        data_loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            collate_fn=collate_fn_filter_none
        )
        
        # Counter for saving progress
        newly_processed_since_save = 0
        
        # Extract features
        print("Extracting features...\n")
        pbar = tqdm(data_loader, desc="Processing batches")
        
        for batch_ids, batch_images in pbar:
            if batch_ids is None:
                continue

            for img_id, image_np in zip(batch_ids, batch_images):
                try:
                    # Extract visual features (color, texture, etc.)
                    visual_feat = extractor.extract_features(image_np)

                    # Extract position features if configured
                    if FEATURE_CONFIG['use_object_position']:
                        pos_feat = extractor.extract_main_object_position(image_np)
                    
                    # Get DinoV3 features if available
                    if FEATURE_CONFIG['use_dinov3'] and dinov3_dict:
                        dinov3_feat = dinov3_dict.get(img_id)
                        if dinov3_feat is not None:
                            dinov3_features_list.append(dinov3_feat)
                            visual_features_list.append(visual_feat)
                            if FEATURE_CONFIG['use_object_position']:
                                position_features_list.append(pos_feat)
                            image_ids.append(img_id)
                            newly_processed_since_save += 1
                        else:
                            # If DinoV3 feature not found, skip this image
                            continue
                    else:
                        # No DinoV3, just add visual features
                        visual_features_list.append(visual_feat)
                        if FEATURE_CONFIG['use_object_position']:
                            position_features_list.append(pos_feat)
                        image_ids.append(img_id)
                        newly_processed_since_save += 1
                    
                    # Save progress periodically
                    if newly_processed_since_save >= SAVE_INTERVAL:
                        pbar.set_postfix_str("Saving progress...")
                        save_features_incremental(
                            TEMP_OUTPUT_FILE,
                            image_ids,
                            visual_features_list,
                            dinov3_features_list if FEATURE_CONFIG['use_dinov3'] else None,
                            position_features_list if FEATURE_CONFIG['use_object_position'] else None
                        )
                        newly_processed_since_save = 0
                        pbar.set_postfix_str(f"Saved {len(image_ids)} total features")
                
                except Exception as e:
                    print(f"\nError processing image {img_id}: {e}")
                    continue
        
        # Final save of remaining features
        if newly_processed_since_save > 0:
            print("\nSaving final batch of features...")
            save_features_incremental(
                TEMP_OUTPUT_FILE,
                image_ids,
                visual_features_list,
                dinov3_features_list if FEATURE_CONFIG['use_dinov3'] else None,
                position_features_list if FEATURE_CONFIG['use_object_position'] else None
            )
    
    print(f"\nSuccessfully extracted features for {len(image_ids)} images total.")
    
    # Combine features
    print("\n" + "="*60)
    print("  Combining Feature Groups")
    print("="*60 + "\n")

    feature_groups = []

    # Add visual features (color, texture, edge)
    visual_features_array = np.array(visual_features_list)
    feature_groups.append(('visual_style', visual_features_array))

    # Add position features if available
    if FEATURE_CONFIG['use_object_position'] and position_features_list:
        position_features_array = np.array(position_features_list)
        feature_groups.append(('composition', position_features_array))

    # Add DinoV3 features if available
    if FEATURE_CONFIG['use_dinov3'] and dinov3_features_list:
        dinov3_features_array = np.array(dinov3_features_list)
        feature_groups.append(('semantic_content', dinov3_features_array))

    # Define weights (you can adjust these based on importance)
    feature_weights = {
        'visual_style': 1.0,      # Color, texture, edge features
        'semantic_content': 1.0,  # DinoV3 semantic features
        'composition': 1.0,       # Main object position
    }

    # Check if GPU acceleration is available
    use_gpu_for_combination = CUPY_AVAILABLE or TORCH_CUDA_AVAILABLE

    # Combine with normalization
    combined_features = combine_feature_groups(
        feature_groups,
        weights=feature_weights,
        normalization='l2',  # Use L2 normalization
        use_gpu=use_gpu_for_combination
    )
    
    print(f"\nFinal combined feature dimension: {combined_features.shape[1]}")
    
    # Prepare metadata
    metadata = {
        'feature_config': str(FEATURE_CONFIG),
        'color_config': str(COLOR_CONFIG),
        'texture_config': str(TEXTURE_CONFIG),
        'feature_weights': str(feature_weights),
        'normalization': 'l2',
        'total_dimension': combined_features.shape[1],
        'visual_style_dim': visual_features_array.shape[1],
        'composition_dim': position_features_array.shape[1] if FEATURE_CONFIG['use_object_position'] and position_features_list else 0,
        'semantic_content_dim': dinov3_features_array.shape[1] if FEATURE_CONFIG['use_dinov3'] and dinov3_features_list else 0,
    }
    
    # Save combined features
    print(f"\nSaving final combined features to {OUTPUT_FILE}...")
    save_combined_features(
        OUTPUT_FILE, 
        image_ids, 
        combined_features, 
        metadata=str(metadata),
        visual_style=visual_features_array,
        composition=position_features_array if FEATURE_CONFIG['use_object_position'] and position_features_list else None,
        semantic_content=dinov3_features_array if FEATURE_CONFIG['use_dinov3'] and dinov3_features_list else None,
    )
    
    # Clean up temporary file
    if os.path.exists(TEMP_OUTPUT_FILE):
        print(f"Cleaning up temporary file: {TEMP_OUTPUT_FILE}")
        os.remove(TEMP_OUTPUT_FILE)
    
    print("\n" + "="*60)
    print("  Feature Extraction Complete!")
    print("="*60)
    print(f"\nOutput: {OUTPUT_FILE}")
    print(f"Total images: {len(image_ids)}")
    print(f"Feature dimension: {combined_features.shape[1]}")
    print("\nFeature breakdown:")
    for name, features in feature_groups:
        print(f"  - {name}: {features.shape[1]} dimensions")
    print("\n")


if __name__ == "__main__":
    main()

