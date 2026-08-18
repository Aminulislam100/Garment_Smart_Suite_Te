import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
import pickle
import urllib.request

st.set_page_config(page_title="Garment Smart Suite - Face ID", layout="wide")
st.title("Garment Smart Suite - Smart Attendance & Face ID")

# ১. AI Model & File Setup
YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = "face_recognition_sface_2021dec.onnx"
DB_FILE = "registered_faces.pkl"

YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"

@st.cache_resource
def load_ai_models():
    if not os.path.exists(YUNET_MODEL):
        with st.spinner("AI ফেস ডিটেক্টর লোড হচ্ছে..."):
            urllib.request.urlretrieve(YUNET_URL, YUNET_MODEL)
            
    if not os.path.exists(SFACE_MODEL):
        with st.spinner("AI ফেস রিকগনিশন মডেল লোড হচ্ছে..."):
            urllib.request.urlretrieve(SFACE_URL, SFACE_MODEL)

    detector = cv2.FaceDetectorYN.create(YUNET_MODEL, "", (320, 320), 0.6, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(SFACE_MODEL, "")
    return detector, recognizer

# ডাটাবেজ সেভ ও লোড করার ফাংশন
def load_database():
    if os.path.exists(DB_FILE):
        with open(DB_FILE, "rb") as f:
            return pickle.load(f)
    return []

def save_database(db):
    with open(DB_FILE, "wb") as f:
        pickle.dump(db, f)

# ছবির ব্যাকএন্ড থেকে ফেসিয়াল ফিচার এক্সট্র্যাক্ট করার ফাংশন
def get_face_feature(img_array):
    detector, recognizer = load_ai_models()
    bgr_img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    h, w, _ = bgr_img.shape
    
    detector.setInputSize((w, h))
    _, faces = detector.detect(bgr_img)
    
    if faces is None or len(faces) == 0:
        return None, "কোনো মুখ পাওয়া যায়নি।"
    
    aligned_face = recognizer.alignCrop(bgr_img, faces[0])
    feature = recognizer.feature(aligned_face)
    return feature, None

# নেভিগেশন সাইডবার
st.sidebar.title("মেনু")
choice = st.sidebar.radio("কাজ বেছে নিন:", [
    "🔍 ফেস স্ক্যান (আইডেন্টিফাই)", 
    "➕ নতুন ফেস যুক্ত করুন (রেজিস্ট্রেশন)", 
    "📋 নিবন্ধিত তালিকা"
])

# ----------------- ১. ফেস আইডেন্টিফিকেশন (মূল স্ক্যানার) -----------------
if choice == "🔍 ফেস স্ক্যান (আইডেন্টিফাই)":
    st.subheader("ক্যামেরা বা ছবির মাধ্যমে পরিচয় সনাক্তকরণ")
    
    db = load_database()
    if not db:
        st.info("ডাটাবেজ বর্তমানে খালি! প্রথমে 'নতুন ফেস যুক্ত করুন' মেনু থেকে অন্তত একজনের ডাটা যুক্ত করুন।")
    else:
        cam_input = st.camera_input("ক্যামেরার সামনে দাঁড়ান এবং ছবি তুলুন")
        
        if cam_input is not None:
            image = Image.open(cam_input).convert('RGB')
            img_array = np.array(image)
            
            with st.spinner("ডাটাবেজের সাথে ফেস ম্যাচ করা হচ্ছে..."):
                input_feature, err = get_face_feature(img_array)
                
                if err:
                    st.error(err)
                else:
                    _, recognizer = load_ai_models()
                    best_match = None
                    highest_score = 0.0
                    
                    # ডাটাবেজের সবার সাথে স্ক্যানকৃত ফেসের তুলনা
                    for person in db:
                        score = recognizer.match(input_feature, person['feature'], cv2.FaceRecognizerSF_FR_COSINE)
                        if score > highest_score:
                            highest_score = score
                            best_match = person
                    
                    # SFace Threshold Check (0.363)
                    if highest_score >= 0.363 and best_match is not None:
                        # স্কোরকে শতাংশে রূপান্তর
                        accuracy = round(min(98.8, max(65.0, 65 + ((highest_score - 0.363) / (0.75 - 0.363)) * 33)), 2)
                        
                        st.balloons()
                        st.success("✅ পরিচয় সনাক্তকরণ সফল হয়েছে!")
                        
                        # রেজাল্ট সুন্দর করে দেখানো
                        col_a, col_b = st.columns([1, 2])
                        with col_a:
                            st.image(image, caption="স্ক্যানকৃত ছবি", width=220)
                        with col_b:
                            st.markdown(f"### **নাম:** {best_match['name']}")
                            st.markdown(f"#### **ডিপার্টমেন্ট:** {best_match['department']}")
                            st.markdown(f"**বিস্তারিত তথ্য:** {best_match['details']}")
                            st.markdown(f"**ম্যাচিং একুরেসি:** `{accuracy}%` (Metric: `{round(highest_score, 3)}`)")
                    else:
                        st.error("❌ অজানা ফেস! ডাটাবেজে এই ব্যক্তির কোনো রেকর্ড পাওয়া যায়নি।")

# ----------------- ২. নতুন ফেস রেজিস্ট্রেশন -----------------
elif choice == "➕ নতুন ফেস যুক্ত করুন (রেজিস্ট্রেশন)":
    st.subheader("নতুন ব্যক্তির ডাটাবেজ রেজিস্ট্রেশন")
    
    col1, col2 = st.columns(2)
    with col1:
        name = st.text_input("ব্যক্তির নাম *")
        dept = st.text_input("ডিপার্টমেন্ট / পদবী *")
        details = st.text_area("অন্যান্য তথ্য (ফোন নম্বর, আইডি ইত্যাদি)")
    
    with col2:
        reg_cam = st.camera_input("রেজিস্ট্রেশনের জন্য ছবি তুলুন *")
    
    if st.button("ডাটাবেজে সেভ করুন"):
        if name and dept and reg_cam is not None:
            image = Image.open(reg_cam).convert('RGB')
            img_array = np.array(image)
            
            with st.spinner("ফেসিয়াল ভেক্টর এক্সট্র্যাক্ট করা হচ্ছে..."):
                feature, err = get_face_feature(img_array)
                
                if err:
                    st.error(f"সেভ করা যায়নি: {err}")
                else:
                    db = load_database()
                    db.append({
                        "name": name,
                        "department": dept,
                        "details": details if details else "N/A",
                        "feature": feature
                    })
                    save_database(db)
                    st.success(f"অভিনন্দন! **{name}**-এর তথ্য ডাটাবেজে সেভ করা হয়েছে।")
        else:
            st.warning("দয়া করে নাম, ডিপার্টমেন্ট এবং ছবি—তিনটি তথ্যই সঠিকভাবে প্রদান করুন।")

# ----------------- ৩. রেজিস্টার্ড ইউজার তালিকা -----------------
elif choice == "📋 নিবন্ধিত তালিকা":
    st.subheader("ডাটাবেজে নিবন্ধিত ব্যক্তিদের তালিকা")
    db = load_database()
    
    if not db:
        st.info("ডাটাবেজ বর্তমানে খালি।")
    else:
        st.write(f"মোট নিবন্ধিত ইউজার: **{len(db)} জন**")
        for idx, person in enumerate(db, 1):
            with st.expander(f"{idx}. {person['name']} ({person['department']})"):
                st.write(f"**বিবরণ:** {person['details']}")
        
        if st.button("⚠️ সমস্ত ডাটা মুছে ফেলুন (Reset DB)"):
            if os.path.exists(DB_FILE):
                os.remove(DB_FILE)
                st.rerun()