# app.py
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

if not st.runtime.exists():
    print("Run this app with: streamlit run app.py")
    raise SystemExit(0)

st.set_page_config(page_title="Medical QA Assistant", page_icon="🩺")
st.title("🩺 Fine-tuned Medical QA Assistant")

@st.cache_resource
def load_model():
    base_model_name = "unsloth/meta-llama-3.1-8b-instruct-bnb-4bit"
    peft_model_name = "Himanshu-Vishwakarma-HF/Llama-3.1-8B-MedicalQA-LoRA" # Replace with your repo
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    # Attach the LoRA adapters on top of the base model.
    model = PeftModel.from_pretrained(base_model, peft_model_name)
    return model, tokenizer

try:
    model, tokenizer = load_model()
except Exception as exc:
    st.error(
        "Model startup failed. Run this app with `streamlit run app.py`, and verify that the base model and LoRA adapter are reachable from Hugging Face."
    )
    st.exception(exc)
    st.stop()

# Set up simple session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a medical question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Build prompt template context
    full_prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
    inputs = tokenizer(full_prompt, return_tensors="pt").to("cuda" if torch.cuda.is_available() else "cpu")
    
    with st.chat_message("assistant"):
        with st.spinner("Analyzing medical text..."):
            outputs = model.generate(**inputs, max_new_tokens=256)
            response = tokenizer.decode(outputs[0], skip_special_tokens=True).split("assistant")[-1].strip()
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})