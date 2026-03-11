import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("cattle_breed_model.h5")

# Add your actual 41 cattle breeds here
class_names = ['Alambadi', 'Amritmahal', 'Ayrshire', 'Banni', 'Bargur', 'Bhadawari', 'Brown_Swiss', 'Dangi', 'Deoni', 'Gir', 'Guernsey', 'Hallikar', 'Hariana', 'Holstein_Friesian', 'Jaffrabadi', 'Jersey', 'Kangayam', 'Kankrej', 'Kasargod', 'Kenkatha', 'Kherigarh', 'Khillari', 'Krishna_Valley', 'Malnad_gidda', 'Mehsana', 'Murrah', 'Nagori', 'Nagpuri', 'Nili_Ravi', 'Nimari', 'Ongole', 'Pulikulam', 'Rathi', 'Red_Dane', 'Red_Sindhi', 'Sahiwal', 'Surti', 'Tharparkar', 'Toda', 'Umblachery', 'Vechur'
]

# Title of the app
st.title("🐄 Cow Breed Recognition System")

st.write("Upload an image of a cow and the AI model will predict its breed.")

# Upload image
uploaded_file = st.file_uploader("Upload Cow Image", type=["jpg","png","jpeg"])

if uploaded_file is not None:

    # Open image
    img = Image.open(uploaded_file).convert("RGB")

    # Display uploaded image
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Resize image
    img = img.resize((224,224))

    # Convert to array
    img_arr = np.array(img)

    # Normalize
    img_arr = img_arr / 255.0

    # Add batch dimension
    img_arr = np.expand_dims(img_arr, axis=0)

    # Prediction
    pred = model.predict(img_arr)

    # Get predicted breed
    predicted_index = np.argmax(pred)
    predicted_breed = class_names[predicted_index]
    confidence = pred[0][predicted_index] * 100

    # Show results
    st.success(f"Predicted Breed: {predicted_breed}")
    st.write(f"Confidence: {confidence:.2f}%")