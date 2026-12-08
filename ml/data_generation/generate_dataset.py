import numpy as np
import pandas as pd

from config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SENSOR_CHANNELS,
    WINDOW_SIZE,
    WINDOW_STEP,
    NUMBER_OF_RECORDINGS,
    RECORDING_DURATION,
    RANDOM_SEED,
    SAVE_RAW_CSV,
    SAVE_PROCESSED_NPZ,
    SAVE_PROCESSED_CSV,
)

from sensor_simulator import SensorSimulator


def extract_windows(sensor_data, labels):
    """Extract overlapping windows from a continuous recording."""

    windows = []
    window_labels = []

    for start in range(
        0,
        len(sensor_data) - WINDOW_SIZE + 1,
        WINDOW_STEP,
    ):
        end = start + WINDOW_SIZE

        window = sensor_data[start:end]
        labels_in_window = labels[start:end]

        # Assign the most frequent label in the window.
        unique_labels, counts = np.unique(
            labels_in_window,
            return_counts=True,
        )

        window_label = unique_labels[np.argmax(counts)]

        windows.append(window)
        window_labels.append(window_label)

    return (
        np.asarray(windows, dtype=np.float32),
        np.asarray(window_labels),
    )


def save_raw_recording(sensor_data, labels, recording_id):
    """Save one continuous recording as CSV."""

    dataframe = pd.DataFrame(
        sensor_data,
        columns=SENSOR_CHANNELS,
    )

    dataframe["label"] = labels

    output_file = RAW_DATA_DIR / f"recording_{recording_id:03d}.csv"

    dataframe.to_csv(output_file, index=False)


def save_processed_dataset(X, y):
    """Save the complete windowed dataset."""

    # Save NumPy format, preserving the 3D data structure.
    if SAVE_PROCESSED_NPZ:
        np.savez_compressed(
            PROCESSED_DATA_DIR / "motion_dataset.npz",
            X=X,
            y=y,
            channels=np.asarray(SENSOR_CHANNELS),
        )

    # Save a flattened CSV version for easy inspection.
    if SAVE_PROCESSED_CSV:
        flattened = X.reshape(X.shape[0], -1)

        columns = [
            f"sample_{sample}_{channel}"
            for sample in range(WINDOW_SIZE)
            for channel in SENSOR_CHANNELS
        ]

        dataframe = pd.DataFrame(
            flattened,
            columns=columns,
        )

        dataframe["label"] = y

        dataframe.to_csv(
            PROCESSED_DATA_DIR / "motion_dataset.csv",
            index=False,
        )


def main():
    print("Starting synthetic dataset generation...")

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    all_windows = []
    all_labels = []

    for recording_id in range(NUMBER_OF_RECORDINGS):

        print(
            f"Recording {recording_id + 1}/"
            f"{NUMBER_OF_RECORDINGS}"
        )

        simulator = SensorSimulator(
            seed=RANDOM_SEED + recording_id,
        )

        # Generate one continuous recording.
        sensor_data, labels = simulator.generate_recording(
            duration=RECORDING_DURATION,
        )

        # Save the original continuous recording.
        if SAVE_RAW_CSV:
            save_raw_recording(
                sensor_data,
                labels,
                recording_id,
            )

        # Extract overlapping training windows.
        windows, window_labels = extract_windows(
            sensor_data,
            labels,
        )

        all_windows.append(windows)
        all_labels.append(window_labels)

    # Combine all recordings.
    X = np.concatenate(all_windows, axis=0)
    y = np.concatenate(all_labels, axis=0)

    # Save the processed dataset.
    save_processed_dataset(X, y)

    # Display a summary.
    print("\nDataset generation completed!")
    print("----------------------------------")
    print(f"Recordings: {NUMBER_OF_RECORDINGS}")
    print(f"Windows:    {len(X)}")
    print(f"Input shape: {X.shape}")
    print(f"Labels shape: {y.shape}")

    print("\nClass distribution:")

    unique_labels, counts = np.unique(y, return_counts=True)

    for action, count in zip(unique_labels, counts):
        print(f"{action:15s}: {count}")

    print("\nOutput directories:")
    print(f"Raw:       {RAW_DATA_DIR}")
    print(f"Processed: {PROCESSED_DATA_DIR}")


if __name__ == "__main__":
    main()
