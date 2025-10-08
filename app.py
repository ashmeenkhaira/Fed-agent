import streamlit as st

# Add a title for your application
st.title("Medical Report Generator")

# Add a brief description
st.write("Upload a chest X-ray image and the model will generate a medical report.")

# Add a file uploader
uploaded_file = st.file_uploader("Choose a chest X-ray image...", type=["png", "jpg", "jpeg"])
from PIL import Image

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image.', use_column_width=True)

    # Add a button to generate the report
    generate_button = st.button("Generate Report")

    # Placeholder for the generated report
    report_placeholder = st.empty()
import torch
from transformers import (
    VisionEncoderDecoderModel,
    ViTImageProcessor,
    GPT2Tokenizer
)

# --- Load Model Components ---
@st.cache_resource # Cache the model to avoid reloading on each interaction
def load_model():
    model_path = './vit-gpt2-medical-report-generator'
    try:
        model = VisionEncoderDecoderModel.from_pretrained(model_path)
        processor = ViTImageProcessor.from_pretrained(model_path)
        tokenizer = GPT2Tokenizer.from_pretrained(model_path)
        # Set pad token for tokenizer if it's GPT2
        if tokenizer.pad_token is None:
             tokenizer.pad_token = tokenizer.eos_token
             model.config.decoder.pad_token_id = tokenizer.pad_token_id
             model.config.pad_token_id = tokenizer.pad_token_id
        return model, processor, tokenizer
    except Exception as e:
        st.error(f"Error loading model components: {e}")
        return None, None, None

model, processor, tokenizer = load_model()

if model is not None and generate_button:
    with st.spinner("Generating report..."):
        try:
            # Prepare the image for the model
            pixel_values = processor(images=image.convert("RGB"), return_tensors="pt").pixel_values

            # Generate the report
            output_ids = model.generate(
                pixel_values,
                max_length=256, # Set maximum length for the generated text
                num_beams=4,      # Use beam search for better quality
                early_stopping=True,
                no_repeat_ngram_size=2, # Prevent repeating ngrams
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                bos_token_id=tokenizer.bos_token_id,
            )

            # Decode the generated tokens into text
            generated_report = tokenizer.decode(output_ids[0], skip_special_tokens=True)

            # Display the generated report
            report_placeholder.subheader("Generated Medical Report:")
            report_placeholder.write(generated_report)

        except Exception as e:
            report_placeholder.error(f"An error occurred during report generation: {e}")
import torch
from transformers import (
    VisionEncoderDecoderModel,
    ViTImageProcessor,
    GPT2Tokenizer
)
import os # Import os module

# --- Load Model Components ---
@st.cache_resource # Cache the model to avoid reloading on each interaction
def load_model():
    # IMPORTANT: Update this path to point to the SPECIFIC CHECKPOINT folder
    # where your model files (model.safetensors, config.json etc.) are located.
    model_path = '/content/vit-gpt2-medical-report-generator/checkpoint-375' # <--- UPDATE THIS PATH

    # Check if the model directory exists
    if not os.path.exists(model_path):
        st.error(f"Model directory not found at: '{model_path}'. Please check the path.")
        return None, None, None

    try:
        model = VisionEncoderDecoderModel.from_pretrained(model_path)
        processor = ViTImageProcessor.from_pretrained(model_path)
        tokenizer = GPT2Tokenizer.from_pretrained(model_path)
        # Set pad token for tokenizer if it's GPT2
        if tokenizer.pad_token is None:
             tokenizer.pad_token = tokenizer.eos_token
             model.config.decoder.pad_token_id = tokenizer.pad_token_id
             model.config.pad_token_id = tokenizer.pad_token_id
        return model, processor, tokenizer
    except Exception as e:
        st.error(f"Error loading model components from '{model_path}': {e}")
        return None, None, None

model, processor, tokenizer = load_model()

if model is not None and generate_button:
    with st.spinner("Generating report..."):
        try:
            # Prepare the image for the model
            pixel_values = processor(images=image.convert("RGB"), return_tensors="pt").pixel_values

            # Generate the report
            output_ids = model.generate(
                pixel_values,
                max_length=256, # Set maximum length for the generated text
                num_beams=4,      # Use beam search for better quality
                early_stopping=True,
                no_repeat_ngram_size=2, # Prevent repeating ngrams
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                bos_token_id=tokenizer.bos_token_id,
            )

            # Decode the generated tokens into text
            generated_report = tokenizer.decode(output_ids[0], skip_special_tokens=True)

            # Display the generated report
            report_placeholder.subheader("Generated Medical Report:")
            report_placeholder.write(generated_report)

        except Exception as e:
            report_placeholder.error(f"An error occurred during report generation: {e}")
import torch
from transformers import (
    VisionEncoderDecoderModel,
    ViTImageProcessor,
    GPT2Tokenizer
)
import os # Import os module

# --- Load Model Components ---
@st.cache_resource # Cache the model to avoid reloading on each interaction
def load_model():
    # IMPORTANT: Update this path to point to the SPECIFIC CHECKPOINT folder
    # where your model files (model.safetensors, config.json etc.) are located.
    model_path = '/content/vit-gpt2-medical-report-generator/checkpoint-375' # <--- UPDATE THIS PATH

    # Check if the model directory exists
    if not os.path.exists(model_path):
        st.error(f"Model directory not found at: '{model_path}'. Please check the path.")
        return None, None, None

    try:
        model = VisionEncoderDecoderModel.from_pretrained(model_path)
        processor = ViTImageProcessor.from_pretrained(model_path)
        tokenizer = GPT2Tokenizer.from_pretrained(model_path)
        # Set pad token for tokenizer if it's GPT2
        if tokenizer.pad_token is None:
             tokenizer.pad_token = tokenizer.eos_token
             model.config.decoder.pad_token_id = tokenizer.pad_token_id
             model.config.pad_token_id = tokenizer.pad_token_id
        return model, processor, tokenizer
    except Exception as e:
        st.error(f"Error loading model components from '{model_path}': {e}")
        return None, None, None

model, processor, tokenizer = load_model()

if model is not None and generate_button:
    with st.spinner("Generating report..."):
        try:
            # Prepare the image for the model
            pixel_values = processor(images=image.convert("RGB"), return_tensors="pt").pixel_values

            # Generate the report
            output_ids = model.generate(
                pixel_values,
                max_length=256, # Set maximum length for the generated text
                num_beams=4,      # Use beam search for better quality
                early_stopping=True,
                no_repeat_ngram_size=2, # Prevent repeating ngrams
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                bos_token_id=tokenizer.bos_token_id,
            )

            # Decode the generated tokens into text
            generated_report = tokenizer.decode(output_ids[0], skip_special_tokens=True)

            # Display the generated report
            report_placeholder.subheader("Generated Medical Report:")
            report_placeholder.write(generated_report)

        except Exception as e:
            report_placeholder.error(f"An error occurred during report generation: {e}")
