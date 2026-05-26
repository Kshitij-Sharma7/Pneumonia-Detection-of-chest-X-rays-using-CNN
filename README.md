# Detection of Pneumonia with Chest X-Ray Using CNN

## About the Project
This project proposes a Convolutional Neural Network (CNN) model trained from scratch to classify and detect the presence of pneumonia from a collection of chest X-ray images. 

The risk of pneumonia is immense, especially in developing nations where medical resources and personnel are scarce. An accurate and fast automated diagnosis can guarantee timely access to treatment and save much-needed time and money. Unlike other methods that rely solely on transfer learning, this model is built from scratch to extract features from a given chest X-ray image and determine if a patient is infected.

## Dataset
The dataset used for this image classification task consists of Chest X-Ray images categorized into two classes:
*   **Normal**
*   **Pneumonia (Opacity)**

The dataset is organized into `train`, `test`, and `val` folders. It is extracted directly from Kaggle using the Kaggle API (`pcbreviglieri/pneumonia-xray-images`).

## Methodology

### Data Augmentation
To artificially increase the size of the training dataset and improve the model's ability to predict new images, Image Augmentation techniques were performed using `tensorflow.keras.preprocessing.image.ImageDataGenerator`. The training set was modified with parameters such as rescaling, shear, zoom, and horizontal flipping.

### Model Architecture
The deep learning model is a Sequential Convolutional Neural Network (CNN) built using TensorFlow/Keras. The architecture includes:
*   **4 Convolutional Blocks:** Each block consists of a `Conv2D` layer (with ReLU activation) and a `MaxPooling2D` layer for feature extraction.
*   **Flatten Layer:** To convert the 2D feature maps into a 1D vector.
*   **Dense Layers:** Two hidden Dense layers (128 and 64 units) with ReLU activation, followed by a final output Dense layer (1 unit) with a Sigmoid activation function for binary classification.

### Training Details
*   **Optimizer:** Adam
*   **Loss Function:** Binary Crossentropy
*   **Callbacks:** `EarlyStopping` (to halt training when validation loss stops improving) and `ReduceLROnPlateau` (to reduce learning rate when a metric has stopped improving).
*   **Class Weights:** Computed to handle any imbalances in the training dataset.

## Results and Performance
The model achieved a **91% accuracy** on the Test dataset. 

**Classification Report summary:**
*   **Normal:** Precision: 0.95 | Recall: 0.81 | F1-Score: 0.87
*   **Pneumonia:** Precision: 0.90 | Recall: 0.97 | F1-Score: 0.93

## How to Run

1.  **Clone the repository**
2.  **Install Dependencies:** Ensure you have Python installed along with TensorFlow, Keras, Matplotlib, Scikit-learn, and Pandas.
3.  **Kaggle API:** Ensure your `kaggle.json` file is correctly placed in `~/.kaggle/` to download the dataset.
4.  **Run the Notebook:** Execute the cells in the provided Jupyter Notebook (`Copy of DL project part 2.ipynb`) sequentially to download the data, train the model, and evaluate its performance.

You can also test the model with your own chest X-ray images by pointing the `src_path` variable to your image file.

## Authors
*   Ajay Patel 
*   Kshitij Sharma 
*   Prasansa Bhagat

*(BMS College of Engineering, Bangalore - Department of Electronics and Telecommunication Engineering)*