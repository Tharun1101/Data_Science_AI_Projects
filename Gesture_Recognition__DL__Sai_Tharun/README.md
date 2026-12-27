# Gesture Recognition from short video clips

A deep learning course project that classifies five hand gestures, intended for controlling a smart TV without a remote.

## Problem

Each clip has 30 frames. The model must pick one of five gestures: thumbs up, thumbs down, left swipe, right swipe or stop. Since the target is a TV with a webcam, model size matters as well as accuracy.

## Architecture

The selected model is a CNN-LSTM: a small CNN reads each frame and an LSTM reads the sequence.

```mermaid
flowchart TD
    A[30-frame clip] --> B[Sample 18 frames<br/>resize to 120x120<br/>scale to 0-1]
    B --> C[5 convolution blocks per frame<br/>16, 32, 64, 128, 256 filters]
    C --> D[Flatten each frame]
    D --> E[LSTM, 128 units]
    E --> F[Dense, 128 units, with dropout]
    F --> G[Softmax over 5 gestures]
```

Training adds a shifted and cropped copy of each clip.

## Results

From the summary table in the notebook:

| Model | Training accuracy | Validation accuracy | Parameters |
|---|---|---|---|
| Best Conv3D without augmentation | 0.99 | 0.81 | 1,117,061 |
| **CNN-LSTM (selected)** | 0.93 | **0.85** | 1,657,445 |
| MobileNet + GRU, fine-tuned | 0.98 | 0.93 | 3,692,869 |

MobileNet with GRU scored highest, at more than twice the parameters. The saved cell outputs do not include the training logs behind this table. The CNN-LSTM's 0.85 also appears in the saved model's file name.

## Setup

These steps come from reading the code and have not been re-run.

1. The dataset is not in this repository. TODO: say where it comes from and whether it may be shared.
2. In Google Drive, create `Project data/` with `train/`, `val/`, `train.csv` and `val.csv`.
3. Open `Gesture_Recognition_Sai_Tharun.ipynb` in Google Colab with a GPU. It uses TensorFlow, Keras, OpenCV, NumPy, scikit-image, imageio and Matplotlib.
4. Run the setup cells, then the model you want.

The trained CNN-LSTM is included as `model-00020-0.19649-0.93514-0.45695-0.85000.keras`. The notebook's final cells load a different file that is not here, so change that path before testing.

## Demo

TODO: GIF or frames of each gesture with the predicted label.

TODO: screenshot of the training and validation curves.

## What I learned / limitations

**What the experiments showed**

- Early Conv3D models overfitted badly.
- Adding dropout to the convolution layers lowered validation accuracy.
- Heavier augmentation did not improve accuracy much.
- Transfer learning helped only once the MobileNet weights were also trained.

**Limitations**

- The augmentation shifts every frame by a different random amount, which adds false motion to a task that depends on motion.
- Frames are read in `os.listdir` order without sorting, so their time order is not guaranteed.
- Models were chosen on the validation set and there is no separate test set.
- Accuracy is not broken down by gesture.
- It has not been run on a live webcam.

**What I learned**

TODO: two or three points in your own words that you can explain in an interview.
