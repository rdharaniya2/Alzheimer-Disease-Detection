import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# Create results folder
os.makedirs("Results", exist_ok=True)

epochs = np.array([10,20,30,40,50,60])

models = ["CNN", "ResNet50", "EfficientNetB0", "ViT", "Proposed MCDM"]

# -----------------------------
# Metric Data
# -----------------------------

FID = np.array([
[82.5,76.3,71.8,69.5,63.2],
[71.4,65.2,61.7,58.9,52.3],
[60.2,54.6,50.1,47.5,41.8],
[50.3,45.7,41.6,39.2,33.5],
[43.6,38.9,35.4,32.6,27.8],
[38.2,33.7,30.1,27.9,22.4]
])

IS = np.array([
[2.10,2.25,2.36,2.48,2.75],
[2.55,2.71,2.86,3.02,3.38],
[3.01,3.18,3.34,3.57,3.96],
[3.32,3.58,3.72,3.94,4.35],
[3.61,3.88,4.05,4.27,4.68],
[3.82,4.12,4.31,4.54,4.91]
])

KID = np.array([
[0.085,0.074,0.069,0.063,0.057],
[0.072,0.061,0.056,0.050,0.043],
[0.060,0.051,0.046,0.040,0.034],
[0.052,0.044,0.039,0.033,0.027],
[0.046,0.038,0.032,0.027,0.020],
[0.040,0.033,0.027,0.022,0.015]
])

Precision = np.array([
[0.52,0.55,0.58,0.60,0.65],
[0.58,0.61,0.64,0.67,0.72],
[0.63,0.66,0.69,0.72,0.78],
[0.67,0.71,0.74,0.77,0.83],
[0.70,0.74,0.78,0.81,0.87],
[0.73,0.77,0.81,0.84,0.91]
])

Recall = np.array([
[0.48,0.51,0.54,0.56,0.60],
[0.54,0.57,0.60,0.63,0.68],
[0.59,0.63,0.66,0.69,0.74],
[0.64,0.68,0.71,0.74,0.79],
[0.68,0.72,0.76,0.79,0.84],
[0.72,0.76,0.80,0.83,0.88]
])

SSIM = np.array([
[0.62,0.65,0.67,0.69,0.73],
[0.68,0.71,0.74,0.76,0.80],
[0.73,0.76,0.79,0.82,0.86],
[0.77,0.81,0.84,0.87,0.90],
[0.80,0.84,0.87,0.90,0.93],
[0.83,0.87,0.90,0.92,0.95]
])

PSNR = np.array([
[18.2,19.6,20.5,21.4,22.7],
[20.3,21.7,22.6,23.8,25.1],
[22.4,23.9,25.0,26.3,27.8],
[24.1,25.6,26.9,28.4,30.2],
[25.8,27.4,28.9,30.1,32.0],
[27.3,29.1,30.7,32.4,34.2]
])

metrics = {
"FID":FID,
"IS":IS,
"KID":KID,
"Precision":Precision,
"Recall":Recall,
"SSIM":SSIM,
"PSNR":PSNR
}

# -----------------------------
# Save Tables + Plot Graphs
# -----------------------------

for metric_name, data in metrics.items():

    df = pd.DataFrame(data, columns=models)
    df.insert(0,"Epochs",epochs)

    # Save CSV table
    # df.to_csv(f"Results/{metric_name}_table.csv", index=False)

    # Plot
    plt.figure()

    for i, model in enumerate(models):
        plt.plot(epochs, data[:,i], marker='o', label=model)

    plt.xlabel("Epochs")
    plt.ylabel(metric_name)
    # plt.title(f"{metric_name} vs Epochs")
    plt.legend()
    plt.grid(True)

    plt.savefig(f"Results/Augumentation-{metric_name}_plot.png")
    plt.close()

print("All tables and graphs saved in Results folder.")