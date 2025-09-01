import os
import numpy as np
import mne
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
import tensorflow as tf

# --- Configuration ---
DATA_DIR = 'C:\\Users\\itska\\Code\\neuroscribe\\Back-end\\Imagined_speech_EEG_edf\\Char'
NUM_CHANNELS = 39
TARGET_TIMESTEPS = 1536 

# --- 1. Data Loading and Preprocessing ---
def load_data(data_dir):
    """
    Loads EEG data, handling variable lengths by padding or truncating.
    """
    all_files = [f for f in os.listdir(data_dir) if f.endswith('.edf')]
    data = []
    labels = []
    
    print(f"Found {len(all_files)} EDF files to load.")

    for file_name in all_files:
        label = file_name.split('_')[-1].split('.')[0]
        file_path = os.path.join(data_dir, file_name)
        
        try:
            raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
            trial_data = raw.get_data().T

            if trial_data.shape[1] != NUM_CHANNELS:
                print(f"Skipping file with incorrect channel count: {file_name}")
                continue

            current_timesteps = trial_data.shape[0]
            if current_timesteps > TARGET_TIMESTEPS:
                processed_data = trial_data[:TARGET_TIMESTEPS, :]
            elif current_timesteps < TARGET_TIMESTEPS:
                pad_width = TARGET_TIMESTEPS - current_timesteps
                processed_data = np.pad(trial_data, ((0, pad_width), (0, 0)), 'constant')
            else:
                processed_data = trial_data
            
            data.append(processed_data)
            labels.append(label)

        except Exception as e:
            print(f"Error reading {file_name} with MNE: {e}")
            
    return np.array(data), np.array(labels)

print("Loading and standardizing data from EDF files using MNE...")
X, y = load_data(DATA_DIR)

if X.shape[0] == 0:
    print("\nCRITICAL ERROR: No data was loaded.")
else:
    print(f"Data loaded successfully. Shape of X: {X.shape}, Shape of y: {y.shape}")

    # --- 2. Label Encoding ---
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    num_classes = len(np.unique(y_encoded))

    # --- 3. Data Splitting ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # --- 4. Data Scaling ---
    scaler = StandardScaler()
    X_train_reshaped = X_train.reshape(-1, NUM_CHANNELS)
    X_test_reshaped = X_test.reshape(-1, NUM_CHANNELS)
    scaler.fit(X_train_reshaped)
    X_train_scaled_reshaped = scaler.transform(X_train_reshaped)
    X_test_scaled_reshaped = scaler.transform(X_test_reshaped)
    X_train_scaled = X_train_scaled_reshaped.reshape(X_train.shape)
    X_test_scaled = X_test_scaled_reshaped.reshape(X_test.shape)
    print(f"Data preprocessed. Training data shape: {X_train_scaled.shape}")
    print(f"Number of classes: {num_classes}")

    # --- 5. Model Architecture Definition ---
    model = Sequential([
        Conv1D(filters=64, kernel_size=5, activation='relu', input_shape=(TARGET_TIMESTEPS, NUM_CHANNELS), kernel_regularizer=l2(0.01)),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.5),
        
        Conv1D(filters=128, kernel_size=5, activation='relu', kernel_regularizer=l2(0.01)),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.5),

        # Simplified LSTM layer to reduce overfitting
        LSTM(80, return_sequences=False, kernel_regularizer=l2(0.01)),
        Dropout(0.5),
        
        Dense(100, activation='relu', kernel_regularizer=l2(0.01)),
        Dropout(0.5),
        
        Dense(num_classes, activation='softmax')
    ])

    # --- 6. Model Compilation ---
    # Define an Adam optimizer with a lower learning rate
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
    
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()
    
    # --- 7. Callbacks for Smart Training ---
    # Stop training when validation loss doesn't improve
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=20, # Increased patience to allow more time for improvement
        restore_best_weights=True
    )
    # Reduce learning rate when validation loss plateaus
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2, # Reduce LR by a factor of 5
        patience=10, # Reduce after 10 epochs of no improvement
        min_lr=0.00001 # Set a minimum learning rate
    )

    # --- 8. Model Training ---
    print("\n--- Starting Model Training ---")
    history = model.fit(
        X_train_scaled,
        y_train,
        epochs=200, # Set a high number, EarlyStopping will find the optimal point
        batch_size=32,
        validation_split=0.2,
        verbose=1,
        callbacks=[early_stopping, reduce_lr] # Add both callbacks
    )
    print("--- Model Training Finished ---\n")

    # --- 9. Model Evaluation ---
    print("--- Evaluating Model on Test Data ---")
    loss, accuracy = model.evaluate(X_test_scaled, y_test, verbose=1)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    print(f"Test Loss: {loss:.4f}")

    # --- 10. Save the Trained Model ---
    model.save('neuroscribe_model.h5')
    print("\nModel saved successfully as 'neuroscribe_model.h5'")

