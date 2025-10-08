import streamlit as st
from PIL import Image
import torch
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, GPT2Tokenizer
import os # Import os module

# --- Configuration ---
# IMPORTANT: This path MUST point to the SPECIFIC CHECKPOINT folder
# (e.g., 'checkpoint-375') where your model files (model.safetensors, config.json etc.)
# are located after training.
#
# If your app.py is in the 'med_agent' folder, and your checkpoint is in:
# med_agent/vit-gpt2-medical-report-generator/checkpoint-375/
# then the relative path below is correct.
#
# If you are running this in a Google Colab notebook, the path might be different,
# e.g., '/content/vit-gpt2-medical-report-generator/checkpoint-375'.
# Verify your exact directory structure!
MODEL_DIR = '/content/med_agent/vit-gpt2-medical-report-generator/checkpoint-375' # <--- VERIFY THIS PATH CAREFULLY

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- 1. Load Model Components (Core Model) ---
@st.cache_resource # Cache the model to avoid reloading on each interaction
def load_model_components():
    """Loads the fine-tuned model, processor, and tokenizer from the saved directory."""

    # Check if the model directory exists
    if not os.path.exists(MODEL_DIR) or not os.path.isdir(MODEL_DIR):
        st.error(f"Model directory not found at: '{MODEL_DIR}'. "
                 "Please ensure the path is correct and contains your model files.")
        return None, None, None

    # Check if essential files exist within the specified MODEL_DIR
    # This helps catch issues if the folder is empty or not a valid model folder
    if not os.path.exists(os.path.join(MODEL_DIR, 'config.json')) or \
       not (os.path.exists(os.path.join(MODEL_DIR, 'model.safetensors')) or \
            os.path.exists(os.path.join(MODEL_DIR, 'pytorch_model.bin'))):
        st.error(f"Essential model files (config.json, model.safetensors/pytorch_model.bin) "
                 f"not found in '{MODEL_DIR}'. "
                 "Ensure this folder is the correct checkpoint directory for the trained model.")
        return None, None, None

    try:
        model = VisionEncoderDecoderModel.from_pretrained(MODEL_DIR).to(DEVICE)
        processor = ViTImageProcessor.from_pretrained(MODEL_DIR)
        tokenizer = GPT2Tokenizer.from_pretrained(MODEL_DIR)

        # Set pad token for tokenizer if it's GPT2, and update model config
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.config.decoder.pad_token_id = tokenizer.pad_token_id
        model.config.pad_token_id = tokenizer.pad_token_id

        st.success("✅ AI Model Loaded Successfully!")
        return model, processor, tokenizer
    except Exception as e:
        st.error(f"Failed to load model from '{MODEL_DIR}'. Error: {e}")
        st.warning("Ensure all required files are in the specified directory and libraries are installed.")
        return None, None, None

# Load the model components once at startup
model, processor, tokenizer = load_model_components()

# --- 2. Define the Inference Function for the Core Model ---
def generate_report_from_image(image):
    """Generates a medical report from an image using the live model."""
    if model is None or processor is None or tokenizer is None:
        return "Model components are not loaded. Cannot generate report."

    with st.spinner('🔬 Core model is analyzing the image...'):
        try:
            pixel_values = processor(images=image.convert("RGB"), return_tensors="pt").pixel_values.to(DEVICE)
            generated_ids = model.generate(
                pixel_values,
                max_length=256,
                num_beams=4,
                length_penalty=2.0,
                early_stopping=True,
                no_repeat_ngram_size=2, # Prevent repeating ngrams
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                bos_token_id=tokenizer.bos_token_id,
            )
            preds = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            report = [pred.strip() for pred in preds]
            return report[0] if report else "Could not generate a report."
        except Exception as e:
            st.error(f"An error occurred during report generation: {e}")
            return f"Error during generation: {e}"


# --- 3. Define the Agentic Layer Functions ---
# The agent's knowledge base (its second "tool")
KNOWLEDGE_BASE = {
    "pleural effusion": "A buildup of fluid in the pleural space, an area between the layers of tissue that line the lungs and the chest cavity.",
    "pneumothorax": "A collapsed lung, which occurs when air leaks into the space between your lung and chest wall.",
    "cardiomegaly": "An enlarged heart, which is usually a sign of an underlying condition.",
    "consolidation": "A region of lung tissue that has filled with liquid instead of air, often a sign of pneumonia.",
    "opacity": "An area on an X-ray that appears whiter, suggesting it is denser than normal tissue."
}

def run_diagnostic_agent_workflow(image):
    """The main agentic workflow."""
    # Step 1: Use the live model to generate a draft report.
    draft_report_text = generate_report_from_image(image)

    # Step 2: Reason and extract keywords from the generated text.
    with st.spinner('🤖 Agent is cross-referencing its knowledge base...'):
        findings_text = draft_report_text.lower()
        extracted_keywords = [key for key in KNOWLEDGE_BASE if key in findings_text]

    # Step 3: Use the knowledge base to enrich the report.
    agent_notes = {key.title(): KNOWLEDGE_BASE[key] for key in extracted_keywords}

    return draft_report_text, agent_notes

# --- 4. Streamlit User Interface ---
st.set_page_config(layout="wide", page_title="AI Medical Diagnostic Agent")
st.title("🩺 AI Medical Diagnostic Agent")

if model is None or processor is None or tokenizer is None:
    st.info("Please resolve the model loading issues displayed above to proceed.")
else:
    st.markdown("Upload a chest X-ray to generate a draft report and see the AI agent provide additional clinical context.")

    col1, col2 = st.columns([1, 1.2]) # Adjust column width ratio

    with col1:
        st.header("1. Upload X-Ray")
        uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])

        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption='Uploaded Chest X-Ray', use_column_width=True)

            # The button should trigger the full agentic workflow
            if st.button('🚀 Run Diagnostic Agent', use_container_width=True):
                report, notes = run_diagnostic_agent_workflow(image)
                # Store results in session state to display them in the other column
                st.session_state['report'] = report
                st.session_state['notes'] = notes
                st.session_state['run_complete'] = True
        else:
            # Clear previous results if no file is uploaded
            if 'run_complete' in st.session_state:
                del st.session_state['run_complete']

    with col2:
        st.header("2. Agent's Analysis")
        # Display results only if the workflow has been run
        if 'run_complete' in st.session_state and st.session_state['run_complete']:
            st.subheader("📝 Draft Report (from AI Model)")
            st.info(st.session_state['report'])

            st.subheader("🤖 Agent's Clinical Notes")
            if st.session_state['notes']:
                for term, definition in st.session_state['notes'].items():
                    st.success(f"**{term}:** {definition}")
            else:
                st.success("No key clinical terms were identified for enrichment.")
        else:
            st.info("Upload an X-ray and click 'Run Diagnostic Agent' to see the analysis here.")
