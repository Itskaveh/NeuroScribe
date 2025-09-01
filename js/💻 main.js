// --- Configuration ---
const statusElement = document.getElementById('status');
const typedTextElement = document.getElementById('typed-text');
const keyboardContainer = document.getElementById('keyboard');

// This must match the labels your Python model was trained on, in the correct order.
// You can get this order from the `label_encoder.classes_` attribute in your Python script.
// For this dataset, the alphabetical order is usually correct.
const LABELS = ['A', 'C', 'F', 'H', 'J', 'M', 'P', 'S', 'T', 'Y'];

const keysLayout = [
    'Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P',
    'A', 'S', 'D', 'F', 'G', 'H', 'J', 'K', 'L',
    'Z', 'X', 'C', 'V', 'B', 'N', 'M', ' '
];

let model = null;

// --- 1. Load the AI Model ---
async function loadModel() {
    console.log("Loading model...");
    statusElement.textContent = "Loading AI Model...";
    try {
        // Path to the converted model.json file
        model = await tf.loadLayersModel('./model/model.json');
        console.log("Model loaded successfully.");
        statusElement.textContent = "Model Loaded. Press Spacebar to Type.";
        // Optional: Warm up the model to make the first prediction faster
        tf.tidy(() => {
            model.predict(tf.zeros([1, 1536, 39]));
        });
    } catch (error) {
        console.error("Error loading model:", error);
        statusElement.textContent = "Error loading AI Model. See console for details.";
    }
}

// --- 2. Create and Preprocess Simulated EEG Data ---
function getSimulatedEEG() {
    // In a real application, this would come from a BCI device.
    // For now, we generate random data with the correct shape.
    // Shape: [timesteps, channels] -> [1536, 39]
    return tf.tidy(() => {
        // Generate random data that looks vaguely like scaled EEG data
        const randomData = tf.randomNormal([1536, 39]);
        const scaledData = randomData.mul(tf.scalar(50)); // Scale to a more realistic range
        return scaledData;
    });
}

// --- 3. Make a Prediction ---
async function predictCharacter() {
    if (!model) {
        console.log("Model not loaded yet.");
        return;
    }

    // Get a new sample of simulated EEG data
    const eegData = getSimulatedEEG();

    // The model expects a "batch" of data, so we add one dimension
    // Shape: [1, timesteps, channels]
    const inputTensor = eegData.expandDims(0);

    // Run the prediction
    const prediction = await model.predict(inputTensor);

    // Get the index of the highest probability
    const predictedIndex = prediction.argMax(1).dataSync()[0];
    
    // Get the character label corresponding to that index
    const predictedChar = LABELS[predictedIndex];

    console.log(`Prediction: ${predictedChar}`);
    
    // Clean up tensors to free memory
    eegData.dispose();
    inputTensor.dispose();
    prediction.dispose();

    return predictedChar;
}

// --- 4. Update UI ---
function createKeyboard() {
    keysLayout.forEach(key => {
        const keyElement = document.createElement('button');
        keyElement.textContent = key === ' ' ? 'Space' : key;
        keyElement.id = `key-${key}`;
        keyElement.className = 'keyboard-key bg-gray-700 p-2 md:p-4 rounded-lg text-xl font-semibold';
        if (key === ' ') {
            keyElement.classList.add('col-span-4');
        }
        keyboardContainer.appendChild(keyElement);
    });
}

async function handleBCIInput() {
    statusElement.textContent = "Thinking...";
    
    const predictedChar = await predictCharacter();
    
    if (predictedChar) {
        typedTextElement.textContent += predictedChar;
        
        // Briefly highlight the predicted key
        const keyElement = document.getElementById(`key-${predictedChar}`);
        if (keyElement) {
            keyElement.classList.add('active');
            setTimeout(() => {
                keyElement.classList.remove('active');
            }, 300);
        }
    }
    statusElement.textContent = "Model Ready. Press Spacebar to Type.";
}


// --- 5. Event Listeners ---
document.addEventListener('keydown', (event) => {
    if (event.code === 'Space') {
        event.preventDefault(); 
        handleBCIInput();
    }
});

// --- Initial Setup ---
createKeyboard();
loadModel(); // Start loading the model as soon as the script runs