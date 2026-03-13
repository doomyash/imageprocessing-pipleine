import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# ============================================================
# IMAGE PROCESSING PIPELINE
# Inspired by biomedical image preprocessing techniques
# ============================================================

def load_image(path):
    print(f"\n Loading image: {path}")
    img = cv2.imread(path)
    if img is None:
        print(" Error: Image not found. Using generated test image.")
        img = generate_test_image()
    print(f" Image loaded! Shape: {img.shape}")
    return img

def generate_test_image():
    # Generate a synthetic grayscale test image if no image provided
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    cv2.circle(img, (256, 256), 100, (255, 255, 255), -1)
    cv2.rectangle(img, (100, 100), (200, 200), (128, 128, 128), -1)
    cv2.ellipse(img, (350, 350), (80, 50), 45, 0, 360, (200, 200, 200), -1)
    return img

# ============================================================
# STEP 1 — GRAYSCALE CONVERSION
# ============================================================

def to_grayscale(img):
    print("\n Step 1: Converting to grayscale...")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f" Done! Shape: {gray.shape}")
    return gray

# ============================================================
# STEP 2 — NOISE REMOVAL
# ============================================================

def remove_noise(gray):
    print("\n Step 2: Removing noise with Gaussian blur...")
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    print(" Done!")
    return blurred

# ============================================================
# STEP 3 — EDGE DETECTION
# ============================================================

def detect_edges(blurred):
    print("\n Step 3: Detecting edges with Canny...")
    edges = cv2.Canny(blurred, threshold1=50, threshold2=150)
    edge_count = np.count_nonzero(edges)
    print(f" Done! Edge pixels detected: {edge_count}")
    return edges

# ============================================================
# STEP 4 — THRESHOLDING (OTSU'S METHOD)
# ============================================================

def apply_threshold(blurred):
    print("\n Step 4: Applying Otsu's thresholding...")
    ret, thresh = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    print(f" Done! Optimal threshold value: {ret}")
    return thresh

# ============================================================
# STEP 5 — CONTOUR DETECTION
# ============================================================

def detect_contours(thresh, original):
    print("\n Step 5: Detecting contours...")
    contours, hierarchy = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    contour_img = cv2.cvtColor(original.copy(), cv2.COLOR_BGR2RGB) \
        if len(original.shape) == 3 else cv2.cvtColor(original.copy(), cv2.COLOR_GRAY2RGB)
    cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)
    print(f" Done! Contours found: {len(contours)}")
    return contour_img, len(contours)

# ============================================================
# STEP 6 — HISTOGRAM ANALYSIS
# ============================================================

def compute_histogram(gray):
    print("\n Step 6: Computing intensity histogram...")
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    mean_intensity = np.mean(gray)
    std_intensity = np.std(gray)
    print(f" Done! Mean intensity: {mean_intensity:.2f} | Std: {std_intensity:.2f}")
    return hist, mean_intensity, std_intensity

# ============================================================
# STEP 7 — MORPHOLOGICAL OPERATIONS
# ============================================================

def morphological_ops(thresh):
    print("\n Step 7: Applying morphological operations...")
    kernel = np.ones((5, 5), np.uint8)
    dilated = cv2.dilate(thresh, kernel, iterations=1)
    eroded = cv2.erode(thresh, kernel, iterations=1)
    opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    print(" Done! Dilation, Erosion, Opening applied.")
    return dilated, eroded, opened

# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_results(original, gray, blurred, edges, thresh,
                    contour_img, hist, dilated, eroded, opened,
                    mean_intensity, std_intensity, contour_count):

    print("\n Generating comparison plot...")

    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    fig.suptitle(
        "Image Processing Pipeline — Biomedical Preprocessing Simulation\n"
        f"Mean Intensity: {mean_intensity:.2f} | Std: {std_intensity:.2f} | Contours: {contour_count}",
        fontsize=13, fontweight='bold'
    )

    # Row 1
    orig_display = cv2.cvtColor(original, cv2.COLOR_BGR2RGB) \
        if len(original.shape) == 3 else original
    axes[0][0].imshow(orig_display, cmap='gray' if len(original.shape) == 2 else None)
    axes[0][0].set_title("Original Image")
    axes[0][0].axis('off')

    axes[0][1].imshow(gray, cmap='gray')
    axes[0][1].set_title("Step 1: Grayscale")
    axes[0][1].axis('off')

    axes[0][2].imshow(blurred, cmap='gray')
    axes[0][2].set_title("Step 2: Gaussian Blur (Noise Removal)")
    axes[0][2].axis('off')

    # Row 2
    axes[1][0].imshow(edges, cmap='gray')
    axes[1][0].set_title("Step 3: Canny Edge Detection")
    axes[1][0].axis('off')

    axes[1][1].imshow(thresh, cmap='gray')
    axes[1][1].set_title("Step 4: Otsu Thresholding")
    axes[1][1].axis('off')

    axes[1][2].imshow(contour_img)
    axes[1][2].set_title(f"Step 5: Contour Detection ({contour_count} contours)")
    axes[1][2].axis('off')

    # Row 3
    axes[2][0].plot(hist, color='steelblue')
    axes[2][0].set_title("Step 6: Intensity Histogram")
    axes[2][0].set_xlabel("Pixel Intensity")
    axes[2][0].set_ylabel("Frequency")

    axes[2][1].imshow(dilated, cmap='gray')
    axes[2][1].set_title("Step 7a: Dilation")
    axes[2][1].axis('off')

    axes[2][2].imshow(opened, cmap='gray')
    axes[2][2].set_title("Step 7b: Morphological Opening")
    axes[2][2].axis('off')

    plt.tight_layout()
    plt.savefig("pipeline_output.png", dpi=150, bbox_inches='tight')
    print(" Saved output to pipeline_output.png")
    plt.show()

# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary(mean_intensity, std_intensity, contour_count):
    print("\n" + "="*60)
    print(" PIPELINE SUMMARY")
    print("="*60)
    print(f" Mean Pixel Intensity : {mean_intensity:.2f}")
    print(f" Std Deviation        : {std_intensity:.2f}")
    print(f" Contours Detected    : {contour_count}")
    print(f" Output saved         : pipeline_output.png")
    print("="*60)

# ============================================================
# MAIN
# ============================================================

print("="*60)
print("  BIOMEDICAL IMAGE PROCESSING PIPELINE")
print("  OpenCV + NumPy | Inspired by CV Research")
print("="*60)

# Change this to any image path you have
# If no image found, a synthetic test image is generated
IMAGE_PATH = r"C:\Users\yashmeet\opencv\media\mad.jpeg"

original = load_image(IMAGE_PATH)
gray = to_grayscale(original)
blurred = remove_noise(gray)
edges = detect_edges(blurred)
thresh = apply_threshold(blurred)
contour_img, contour_count = detect_contours(thresh, original)
hist, mean_intensity, std_intensity = compute_histogram(gray)
dilated, eroded, opened = morphological_ops(thresh)

display_results(
    original, gray, blurred, edges, thresh,
    contour_img, hist, dilated, eroded, opened,
    mean_intensity, std_intensity, contour_count
)

print_summary(mean_intensity, std_intensity, contour_count)