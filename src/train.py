import os
import tensorflow as tf
from model import create_model_nn, create_model_cnn


# Load and preprocess the data

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize to [0,1] range
x_train, x_test = x_train / 255.0, x_test / 255.0

# Prepare CNN input (add channel dimension)
x_train_cnn = x_train.reshape(-1, 28, 28, 1)
x_test_cnn = x_test.reshape(-1, 28, 28, 1)

# Create folder for saving models if it doesn't exist
os.makedirs("../saved_model", exist_ok=True)

# Train the Fully Connected NN

print("\n🧠 Training Fully Connected Neural Network...\n")

model_nn = create_model_nn()
model_nn.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model_nn.fit(
    x_train, y_train,
    epochs=5,
    validation_data=(x_test, y_test),
    verbose=2
)

test_loss_nn, test_acc_nn = model_nn.evaluate(x_test, y_test, verbose=0)
model_nn.save("../saved_model/mnist_model_nn.keras")
print("Saved NN model to '../saved_model/mnist_model_nn.keras'\n")


# Train the Convolutional NN

print("\n Training Convolutional Neural Network (CNN)...\n")

model_cnn = create_model_cnn()
model_cnn.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model_cnn.fit(
    x_train_cnn, y_train,
    epochs=5,
    validation_data=(x_test_cnn, y_test),
    verbose=2
)

test_loss_cnn, test_acc_cnn = model_cnn.evaluate(x_test_cnn, y_test, verbose=0)
model_cnn.save("../saved_model/mnist_model_cnn.keras")
print("Saved CNN model to '../saved_model/mnist_model_cnn.keras'\n")

# ===============================
# 4️⃣ Summary
# ===============================
print("Training complete!")
print(f"NN Accuracy:  {test_acc_nn:.4f}")
print(f"CNN Accuracy: {test_acc_cnn:.4f}")
