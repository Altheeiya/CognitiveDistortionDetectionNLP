import re
import numpy as np
import torch
import torch.nn as nn
import streamlit as st
from transformers import AutoTokenizer, AutoModel

# Konfigurasi Model
MODEL_NAME = "indobenchmark/indobert-base-p1"
MAX_LEN = 256
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Arsitektur Model yang sama persis dengan di notebook
class IndoBERTClassifier(nn.Module):
    def __init__(self, num_classes, dropout=0.3):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL_NAME)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = output.last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(pooled))

@st.cache_resource
def load_models():
    # Load tokenizer dan encoder
    try:
        tokenizer = AutoTokenizer.from_pretrained("tokenizer/")
    except:
        # Fallback jika folder tokenizer tidak ditemukan
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        
    class_names = np.load("label_encoder_classes.npy", allow_pickle=True).tolist()

    # Load Model 1 (Binary)
    model1 = IndoBERTClassifier(num_classes=2)
    # Gunakan strict=False untuk menghindari error "module." prefix jika dilatih dengan DataParallel
    state_dict1 = torch.load("model1_binary.pt", map_location=device, weights_only=True)
    state_dict1 = {k.replace('module.', ''): v for k, v in state_dict1.items()}
    model1.load_state_dict(state_dict1, strict=False)
    model1.to(device).eval()

    # Load Model 2 (Multi-Class)
    model2 = IndoBERTClassifier(num_classes=len(class_names))
    state_dict2 = torch.load("model2_multiclass_best.pt", map_location=device, weights_only=True)
    state_dict2 = {k.replace('module.', ''): v for k, v in state_dict2.items()}
    model2.load_state_dict(state_dict2, strict=False)
    model2.to(device).eval()

    return tokenizer, model1, model2, class_names

def predict(text, tokenizer, model1, model2, class_names):
    text = re.sub(r'\$', '', text).strip()
    enc = tokenizer(text, max_length=MAX_LEN, padding="max_length",
                    truncation=True, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    # Prediksi Binary
    with torch.no_grad():
        out1 = model1(input_ids, attention_mask)
        probs1 = torch.softmax(out1, dim=1).cpu().numpy()[0]
        binary_pred = out1.argmax(dim=1).item()

    if binary_pred == 0:
        return "No Distortion", probs1[0] * 100, None, None

    # Prediksi Multi-Class
    with torch.no_grad():
        out2 = model2(input_ids, attention_mask)
        probs2 = torch.softmax(out2, dim=1).cpu().numpy()[0]
        multi_pred = out2.argmax(dim=1).item()

    return "Distortion", probs1[1] * 100, class_names[multi_pred], probs2[multi_pred] * 100

# UI Streamlit Simple & Clean
st.set_page_config(page_title="Deteksi Distorsi Kognitif", layout="centered")

st.title("Sistem Deteksi Distorsi Kognitif")
st.write("Aplikasi ini menggunakan IndoBERT untuk mendeteksi distorsi kognitif pada teks berbahasa Indonesia.")

# Load models
tokenizer, model1, model2, class_names = load_models()

text_input = st.text_area("Masukkan teks di sini:", height=150)

if st.button("Deteksi Teks"):
    if text_input.strip() == "":
        st.warning("Teks tidak boleh kosong.")
    else:
        with st.spinner("Memproses..."):
            binary_res, bin_conf, category_res, cat_conf = predict(text_input, tokenizer, model1, model2, class_names)
            
            st.markdown("---")
            st.subheader("Hasil Prediksi Model")
            
            # Tampilkan deteksi utama
            st.markdown(f"**Deteksi Utama:** {binary_res}")
            st.markdown(f"**Akurasi Keyakinan (Confidence):** {bin_conf:.2f}%")
            
            # Tampilkan sub-kategori jika terdeteksi distorsi
            if category_res is not None:
                st.markdown(f"**Kategori Distorsi:** {category_res}")
                st.markdown(f"**Akurasi Kategori:** {cat_conf:.2f}%")
