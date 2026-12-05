import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

BASE = Path(__file__).parent
MODEL_PATH = BASE / "car_logo_model.keras"
CLASS_PATH = BASE / "class_names.json"
IMG_SIZE = (224, 224)
LOW_CONF = 0.60  # ต่ำกว่านี้แสดงคำเตือน

st.set_page_config(page_title="Car Brand Logo Classifier", page_icon="🚗")


@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_PATH, encoding="utf-8") as f:
        class_names = json.load(f)
    return model, class_names


model, class_names = load_assets()

st.title("🚗 Car Brand Logo Classifier")
st.write("อัปโหลดภาพ **โลโก้ยี่ห้อรถ** เพื่อทำนายยี่ห้อ (Deep Learning: Transfer Learning)")
st.caption("รองรับเฉพาะภาพโลโก้ ไม่ใช่ภาพตัวรถทั้งคัน")

uploaded = st.file_uploader("เลือกไฟล์ภาพ", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="ภาพที่อัปโหลด", use_container_width=True)

    x = np.expand_dims(np.array(img.resize(IMG_SIZE), dtype="float32"), axis=0)  # โมเดลมี Rescaling ในตัว
    with st.spinner("กำลังทำนาย..."):
        probs = model.predict(x, verbose=0)[0]

    order = np.argsort(-probs)
    top_idx, top_conf = int(order[0]), float(probs[order[0]])

    st.subheader("ผลการจำแนก")
    st.metric("ยี่ห้อที่ทำนาย", class_names[top_idx], f"ความเชื่อมั่น {top_conf:.1%}")

    if top_conf < LOW_CONF:
        st.warning("ความเชื่อมั่นต่ำ ภาพอาจไม่ใช่โลโก้ที่โมเดลรู้จัก หรือภาพไม่ชัด กรุณาตรวจสอบผลลัพธ์ด้วยตนเอง")

    st.write("Top-5 ความน่าจะเป็น")
    for i in order[:5]:
        st.progress(float(probs[i]), text=f"{class_names[int(i)]}: {probs[i]:.1%}")

with st.expander("ข้อจำกัดของระบบ (Responsible AI)"):
    st.markdown(
        "- โมเดลรู้จักเฉพาะยี่ห้อที่อยู่ใน Dataset เท่านั้น ภาพนอก class จะถูกทายเป็นยี่ห้อใดยี่ห้อหนึ่งเสมอ\n"
        "- ภาพเบลอ มืด หรือมีมุมมองผิดปกติอาจทำให้ทายผิด\n"
        "- ผลลัพธ์เป็นเพียงการทำนายของโมเดล ควรตรวจสอบซ้ำก่อนนำไปใช้จริง"
    )
