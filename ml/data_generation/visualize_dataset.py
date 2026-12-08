
"""
Visualize the synthetic smartphone motion dataset.

This script displays:
1. The six sensor channels over time for one recording.
2. The action labels associated with those sensor measurements.
3. The distribution of action classes in the processed dataset.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SENSOR_CHANNELS,
    SAMPLE_RATE,
)


def visualize_recording(recording_id=0):
    """
    Display sensor measurements and action labels
    for one raw recording.
    """

    # Build the filename for the selected recording.
    file_path = RAW_DATA_DIR / f"recording_{recording_id:03d}.csv"

    if not file_path.exists():
        print(f"Recording not found: {file_path}")
        return

    # Load the raw sensor measurements.
    df = pd.read_csv(file_path)

    # Generate a time axis using the configured sampling rate.
    time = np.arange(len(df)) / SAMPLE_RATE

    # Create one subplot for each sensor channel and one for labels.
    fig, axes = plt.subplots(
        7,
        1,
        figsize=(15, 12),
        sharex=True
    )

    fig.suptitle(
        f"Synthetic Sensor Recording {recording_id}",
        fontsize=16
    )

    # Plot the six sensor channels.
    for i, channel in enumerate(SENSOR_CHANNELS):
        axes[i].plot(time, df[channel], linewidth=0.8)
        axes[i].set_ylabel(channel)
        axes[i].grid(True, alpha=0.3)

    # Convert action names into numerical values for visualization.
    unique_labels = sorted(df["label"].unique())

    label_to_number = {
        label: index
        for index, label in enumerate(unique_labels)
    }

    numerical_labels = df["label"].map(label_to_number)

    # Plot the action labels.
    axes[6].step(
        time,
        numerical_labels,
        where="post"
    )

    axes[6].set_yticks(range(len(unique_labels)))
    axes[6].set_yticklabels(unique_labels)
    axes[6].set_ylabel("Action")
    axes[6].set_xlabel("Time (seconds)")
    axes[6].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def visualize_class_distribution():
    """
    Display the number of windows belonging to each action.
    """

    file_path = PROCESSED_DATA_DIR / "motion_dataset.npz"

    if not file_path.exists():
        print(f"Processed dataset not found: {file_path}")
        return

    # Load the processed dataset.
    dataset = np.load(file_path)

    labels = dataset["y"]

    # Count the number of windows for each action.
    classes, counts = np.unique(labels, return_counts=True)

    # Display the distribution as a bar chart.
    plt.figure(figsize=(10, 5))

    plt.bar(classes, counts)

    plt.title("Synthetic Dataset - Class Distribution")
    plt.xlabel("Action")
    plt.ylabel("Number of Windows")
    plt.xticks(rotation=30)
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()

    # Print exact counts in the terminal.
    print("\nClass distribution:")

    for action, count in zip(classes, counts):
        percentage = (count / len(labels)) * 100

        print(
            f"{action:15s}: "
            f"{count:4d} windows "
            f"({percentage:.2f}%)"
        )


def main():
    print("Visualizing synthetic dataset...")

    # First, inspect one complete recording.
    visualize_recording(recording_id=0)

    # Then, inspect the distribution of all training windows.
    visualize_class_distribution()


if __name__ == "__main__":
    main()
