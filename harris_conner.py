
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.colors import TwoSlopeNorm
from tqdm import tqdm
import tkinter as tk
from tkinter import filedialog
import os


# ==========================================
# 1. SELECT TARGET IMAGE
# ==========================================

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)

image_path = filedialog.askopenfilename(
    title="Select Image for Harris Corner Detection",
    filetypes=[
        ("Image Files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
        ("All Files", "*.*")
    ]
)

root.destroy()

if not image_path:
    print("No image selected.")
    raise SystemExit

print("\nSelected image:", os.path.basename(image_path))


# ==========================================
# 2. DEFAULT PARAMETERS
# ==========================================

DEFAULT_K = 0.04
DEFAULT_THRESHOLD = 0.01
DEFAULT_WINDOW = 5
DEFAULT_RADIUS = 1
DEFAULT_NMS = 3

MAX_IMAGE_SIZE = 1200


# ==========================================
# 3. INITIAL IMAGE PROCESSING
# ==========================================

with tqdm(
    total=6,
    desc="Image Processing",
    unit="step"
) as progress:

    # Step 1: Load image

    progress.set_description("1. Loading image")

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to load selected image.")

    # Resize large images for real-time performance

    height, width = image.shape[:2]

    if max(height, width) > MAX_IMAGE_SIZE:

        scale = MAX_IMAGE_SIZE / max(height, width)

        image = cv2.resize(
            image,
            (
                max(1, int(width * scale)),
                max(1, int(height * scale))
            ),
            interpolation=cv2.INTER_AREA
        )

    original = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    progress.update(1)


    # Step 2: Grayscale conversion

    progress.set_description("2. Grayscale conversion")

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray_float = gray.astype(np.float32) / 255.0

    progress.update(1)


    # Step 3: Gaussian smoothing

    progress.set_description("3. Gaussian smoothing")

    blurred = cv2.GaussianBlur(
        gray_float,
        (5, 5),
        1.0
    )

    progress.update(1)


    # Step 4: Sobel gradients

    progress.set_description("4. Sobel gradients")

    Ix = cv2.Sobel(
        blurred,
        cv2.CV_32F,
        1, 0,
        ksize=3
    )

    Iy = cv2.Sobel(
        blurred,
        cv2.CV_32F,
        0, 1,
        ksize=3
    )

    gradient_magnitude = np.sqrt(Ix**2 + Iy**2)

    progress.update(1)


    # Step 5: Gradient products

    progress.set_description("5. Gradient products")

    Ix2 = Ix**2
    Iy2 = Iy**2
    Ixy = Ix * Iy

    progress.update(1)


    # Step 6: Complete preprocessing

    progress.set_description("6. Preparing visualization")

    progress.update(1)


# ==========================================
# 4. HARRIS CORNER DETECTION FUNCTION
# ==========================================

def harris_detection(k, threshold_ratio,
                     window_size, radius, nms_size):

    window_size = int(window_size)
    radius = int(radius)
    nms_size = int(nms_size)

    # Ensure odd kernel sizes

    if window_size % 2 == 0:
        window_size += 1

    if nms_size % 2 == 0:
        nms_size += 1


    # Structure tensor components

    Sxx = cv2.GaussianBlur(
        Ix2,
        (window_size, window_size),
        0
    )

    Syy = cv2.GaussianBlur(
        Iy2,
        (window_size, window_size),
        0
    )

    Sxy = cv2.GaussianBlur(
        Ixy,
        (window_size, window_size),
        0
    )


    # Harris response

    determinant = (Sxx * Syy) - (Sxy**2)

    trace = Sxx + Syy

    R = determinant - k * (trace**2)


    # Thresholding

    max_response = np.max(R)

    if max_response > 0:

        threshold = threshold_ratio * max_response

        threshold_mask = R > threshold


        # Non-maximum suppression

        kernel = np.ones(
            (nms_size, nms_size),
            dtype=np.uint8
        )

        local_max = cv2.dilate(R, kernel)

        corner_mask = threshold_mask & (R == local_max)


        # Remove border points

        border = max(window_size // 2, nms_size // 2, 2)

        corner_mask[:border, :] = False
        corner_mask[-border:, :] = False
        corner_mask[:, :border] = False
        corner_mask[:, -border:] = False

    else:

        threshold = 0

        threshold_mask = np.zeros(
            R.shape,
            dtype=bool
        )

        corner_mask = np.zeros(
            R.shape,
            dtype=bool
        )


    # Get corner coordinates

    corners = np.argwhere(corner_mask)


    # Create corner mask for visualization

    point_mask = np.zeros(
        gray.shape,
        dtype=np.uint8
    )

    point_mask[corner_mask] = 255

    if radius > 0:

        point_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (radius * 2 + 1, radius * 2 + 1)
        )

        point_mask = cv2.dilate(
            point_mask,
            point_kernel
        )


    # RGB image with red corner points

    harris_rgb = original.copy()

    harris_rgb[point_mask > 0] = [255, 0, 0]


    # Black background with red corner points

    corners_only = np.zeros_like(original)

    corners_only[point_mask > 0] = [255, 0, 0]


    return {
        "Sxx": Sxx,
        "Syy": Syy,
        "Sxy": Sxy,
        "R": R,
        "threshold": threshold,
        "threshold_mask": threshold_mask,
        "corner_mask": corner_mask,
        "corners": corners,
        "harris_rgb": harris_rgb,
        "corners_only": corners_only
    }


# ==========================================
# 5. INITIAL HARRIS DETECTION
# ==========================================

with tqdm(
    total=1,
    desc="Harris Corner Detection"
) as progress:

    result = harris_detection(
        DEFAULT_K,
        DEFAULT_THRESHOLD,
        DEFAULT_WINDOW,
        DEFAULT_RADIUS,
        DEFAULT_NMS
    )

    progress.update(1)

print("Initial detected corners:", len(result["corners"]))


# ==========================================
# 6. INTERMEDIATE PROCESSING WINDOW
# ==========================================

fig_steps, axes_steps = plt.subplots(
    4, 4,
    figsize=(14, 10)
)

fig_steps.suptitle(
    "Harris Corner Detection - Processing Stages",
    fontsize=17,
    fontweight="bold"
)

stages = [

    (original, "1. Original Image", None),

    (gray, "2. Grayscale", "gray"),

    (blurred, "3. Gaussian Blur", "gray"),

    (Ix, "4. Horizontal Gradient Ix", "gray"),

    (Iy, "5. Vertical Gradient Iy", "gray"),

    (gradient_magnitude, "6. Gradient Magnitude", "gray"),

    (Ix2, "7. Ix Squared", "gray"),

    (Iy2, "8. Iy Squared", "gray"),

    (Ixy, "9. Ix × Iy", "coolwarm"),

    (result["Sxx"], "10. Smoothed Ix²", "gray"),

    (result["Syy"], "11. Smoothed Iy²", "gray"),

    (result["Sxy"], "12. Smoothed IxIy", "coolwarm"),

    (result["R"], "13. Harris Response", "coolwarm"),

    (result["threshold_mask"], "14. Threshold Mask", "gray"),

    (result["corner_mask"], "15. Corner Mask", "gray"),

    (result["harris_rgb"], "16. Final Result", None)

]

stage_artists = []

for ax, (data, title, cmap) in zip(
    axes_steps.flat,
    stages
):

    artist = ax.imshow(data, cmap=cmap)

    if data.dtype == bool:
        artist.set_clim(0, 1)

    ax.set_title(title, fontsize=9)
    ax.axis("off")

    stage_artists.append(artist)

fig_steps.tight_layout(rect=[0, 0, 1, 0.95])


# ==========================================
# 7. HISTOGRAM FUNCTION
# ==========================================

def calculate_histograms(rgb_image):

    histograms = []

    for channel in range(3):

        hist = cv2.calcHist(
            [rgb_image],
            [channel],
            None,
            [256],
            [0, 256]
        ).flatten()

        histograms.append(hist)

    return histograms


def create_histogram(ax, rgb_image, title):

    colors = ["red", "green", "blue"]

    histograms = calculate_histograms(rgb_image)

    lines = []

    for color, hist in zip(colors, histograms):

        line, = ax.plot(
            np.arange(256),
            hist,
            color=color,
            linewidth=1,
            alpha=0.8,
            label=color.upper()
        )

        lines.append(line)

    ax.set_title(title, fontsize=10)

    ax.set_xlim(0, 255)

    # Logarithmic scale makes small corner
    # frequencies visible beside black pixels

    ax.set_yscale("symlog", linthresh=1)

    ax.set_xlabel("Pixel Intensity", fontsize=9)
    ax.set_ylabel("Pixel Count", fontsize=9)

    ax.grid(alpha=0.2)
    ax.legend(fontsize=7, loc="upper right")

    return lines


def update_histogram(ax, lines, rgb_image):

    histograms = calculate_histograms(rgb_image)

    for line, hist in zip(lines, histograms):
        line.set_ydata(hist)

    ax.relim()
    ax.autoscale_view(
        scalex=False,
        scaley=True
    )


# ==========================================
# 8. FINAL INTERACTIVE WINDOW
# ==========================================

fig = plt.figure(figsize=(17, 8))

fig.suptitle(
    "Interactive Harris Corner Detection",
    fontsize=19,
    fontweight="bold"
)

gs = fig.add_gridspec(
    2, 4,
    width_ratios=[1, 1, 1, 0.85],
    height_ratios=[3, 1.4],
    left=0.04,
    right=0.97,
    top=0.88,
    bottom=0.12,
    wspace=0.32,
    hspace=0.30
)


# ------------------------------------------
# Original RGB Image
# ------------------------------------------

ax_original = fig.add_subplot(gs[0, 0])

ax_original.imshow(original)

ax_original.set_title(
    "Original RGB Image",
    fontsize=12
)

ax_original.axis("off")


# ------------------------------------------
# Harris RGB Image
# ------------------------------------------

ax_harris = fig.add_subplot(gs[0, 1])

harris_display = ax_harris.imshow(
    result["harris_rgb"]
)

ax_harris.set_title(
    f"Harris RGB\n"
    f"Corners: {len(result['corners'])}",
    fontsize=12
)

ax_harris.axis("off")


# ------------------------------------------
# Corners on Black Background
# ------------------------------------------

ax_black = fig.add_subplot(gs[0, 2])

black_display = ax_black.imshow(
    result["corners_only"]
)

ax_black.set_title(
    "Corner Points Only",
    fontsize=12
)

ax_black.axis("off")


# ==========================================
# 9. HISTOGRAMS BELOW EACH IMAGE
# ==========================================

ax_hist_original = fig.add_subplot(gs[1, 0])

original_lines = create_histogram(
    ax_hist_original,
    original,
    "Original RGB Histogram"
)


ax_hist_harris = fig.add_subplot(gs[1, 1])

harris_lines = create_histogram(
    ax_hist_harris,
    result["harris_rgb"],
    "Harris RGB Histogram"
)


ax_hist_black = fig.add_subplot(gs[1, 2])

black_lines = create_histogram(
    ax_hist_black,
    result["corners_only"],
    "Corner Points Histogram"
)


# ==========================================
# 10. RIGHT-SIDE CONTROL PANEL
# ==========================================

ax_panel = fig.add_subplot(gs[:, 3])

ax_panel.axis("off")

panel = ax_panel.get_position()

slider_left = panel.x0 + 0.015
slider_width = panel.width - 0.055

panel_top = panel.y1

fig.text(
    panel.x0,
    panel_top + 0.025,
    "Detection Controls",
    fontsize=13,
    fontweight="bold"
)


def create_slider(label, offset, minimum,
                  maximum, initial, step, fmt):

    y = panel_top - offset

    fig.text(
        slider_left,
        y + 0.037,
        label,
        fontsize=10
    )

    ax = fig.add_axes([
        slider_left,
        y,
        slider_width,
        0.025
    ])

    return Slider(
        ax=ax,
        label="",
        valmin=minimum,
        valmax=maximum,
        valinit=initial,
        valstep=step,
        valfmt=fmt
    )


# Threshold slider

threshold_slider = create_slider(
    "Corner Threshold",
    0.10,
    0.001,
    0.20,
    DEFAULT_THRESHOLD,
    0.001,
    "%1.3f"
)


# Harris k slider

k_slider = create_slider(
    "Harris Sensitivity (k)",
    0.20,
    0.01,
    0.10,
    DEFAULT_K,
    0.001,
    "%1.3f"
)


# Gaussian window slider

window_slider = create_slider(
    "Structure Tensor Window",
    0.30,
    3,
    15,
    DEFAULT_WINDOW,
    2,
    "%1.0f"
)


# Corner radius slider

radius_slider = create_slider(
    "Corner Point Radius",
    0.40,
    0,
    4,
    DEFAULT_RADIUS,
    1,
    "%1.0f"
)


# Non-maximum suppression slider

nms_slider = create_slider(
    "Corner Suppression Window",
    0.50,
    3,
    21,
    DEFAULT_NMS,
    2,
    "%1.0f"
)


# ==========================================
# 11. LIVE INFORMATION DISPLAY
# ==========================================

info_text = fig.text(
    slider_left,
    panel_top - 0.64,
    "",
    fontsize=10,
    linespacing=1.6
)


def update_information(result):

    info_text.set_text(
        f"Detected corners: {len(result['corners'])}\n"
        f"Threshold ratio: {threshold_slider.val:.3f}\n"
        f"Harris k: {k_slider.val:.3f}\n"
        f"Point radius: {int(radius_slider.val)} px"
    )


update_information(result)


# ==========================================
# 12. REAL-TIME UPDATE FUNCTION
# ==========================================

def update(val=None):

    new_result = harris_detection(
        k_slider.val,
        threshold_slider.val,
        window_slider.val,
        radius_slider.val,
        nms_slider.val
    )


    # Update RGB Harris image

    harris_display.set_data(
        new_result["harris_rgb"]
    )


    # Update black background image

    black_display.set_data(
        new_result["corners_only"]
    )


    # Update detected corner count

    ax_harris.set_title(
        f"Harris RGB\n"
        f"Corners: {len(new_result['corners'])}",
        fontsize=12
    )


    # Update RGB Harris histogram

    update_histogram(
        ax_hist_harris,
        harris_lines,
        new_result["harris_rgb"]
    )


    # Update black background histogram

    update_histogram(
        ax_hist_black,
        black_lines,
        new_result["corners_only"]
    )


    # Update intermediate processing stages

    updated_stages = {
        9: new_result["Sxx"],
        10: new_result["Syy"],
        11: new_result["Sxy"],
        12: new_result["R"],
        13: new_result["threshold_mask"],
        14: new_result["corner_mask"],
        15: new_result["harris_rgb"]
    }

    if plt.fignum_exists(fig_steps.number):

        for index, data in updated_stages.items():

            stage_artists[index].set_data(data)

            if data.ndim == 2:

                if data.dtype == bool:

                    stage_artists[index].set_clim(0, 1)

                else:

                    minimum = float(np.min(data))
                    maximum = float(np.max(data))

                    if maximum == minimum:
                        maximum = minimum + 1e-10

                    stage_artists[index].set_clim(
                        minimum,
                        maximum
                    )

        fig_steps.canvas.draw_idle()


    # Update information

    update_information(new_result)

    fig.canvas.draw_idle()


# Connect all sliders to the update function

all_sliders = [
    threshold_slider,
    k_slider,
    window_slider,
    radius_slider,
    nms_slider
]

for slider in all_sliders:
    slider.on_changed(update)


# ==========================================
# 13. RESET BUTTON
# ==========================================

ax_reset = fig.add_axes([
    slider_left,
    0.14,
    slider_width,
    0.045
])

reset_button = Button(
    ax_reset,
    "Reset Parameters"
)


def reset(event):

    # Avoid repeated processing during reset

    for slider in all_sliders:
        slider.eventson = False
        slider.reset()
        slider.eventson = True

    update()


reset_button.on_clicked(reset)


# ==========================================
# 14. DISPLAY ALL WINDOWS
# ==========================================

print("\nProcessing completed successfully.")
print("Use the sliders to adjust corner detection.")
print("Images and histograms will update automatically.")

plt.show()
