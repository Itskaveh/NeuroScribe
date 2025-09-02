#Strip TF-DF import manually
#If you want to stay on Windows + new TFJS, you can edit the library so it doesn’t import TF-DF.
#Open this file in your venv:c:\Code\neuroscribe\.venv\lib\site-packages\tensorflowjs\converters\tf_saved_model_conversion_v2.py
#Find the line: import tensorflow_decision_forests
#Comment it out
#Save the file

import tensorflow as tf
import tensorflowjs as tfjs

model = tf.keras.models.load_model("neuroscribe_model.h5")
tfjs.converters.save_keras_model(model, "./model")