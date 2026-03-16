import streamlit as st
from ultralytics import YOLO
from PIL import Image
import os
import glob

# 1. Automatically find the latest trained model
def find_latest_model():
    path_pattern = "C:/Coconut_Project/runs/detect/*/weights/best.pt"
    files = glob.glob(path_pattern)
    return max(files, key=os.path.getctime) if files else None

model_path = find_latest_model()

if not model_path:
    st.error("❌ best.pt not found! Please run train_and_detect.py first.")
    st.stop()

model = YOLO(model_path)

# 2. Complete Disease Knowledge Base
disease_info = {
    "LEAF ROT": {
        "Cause": "Fungal pathogens like Pestalotiopsis palmarum. Thrives in high humidity.",
        "Solution": "Improve drainage and apply 1% Bordeaux mixture to the crown."
    },
    "LEAF_SPOT": {
        "Cause": "Caused by the fungal pathogen Cercospora. It spreads quickly in warm, moist environments.",
        "Solution": "Remove and destroy infected leaves. Apply a recommended fungicide like Carbendazim spray to the foliage."
    },
    "FLACCIDITY": {
        "Cause": "Often a symptom of Root Wilt disease caused by Phytoplasma, leading to the drooping or bending of leaflets.",
        "Solution": "Apply balanced fertilizers (NPK) and add green manure. Management focuses on improving palm vigor and soil health."
    },
    "LEAFLETS": {
        "Cause": "Commonly refers to physiological drying or localized necrosis due to extreme heat or nutrient deficiencies.",
        "Solution": "Ensure regular irrigation schedules and provide micronutrient supplements like Boron and Magnesium to the soil."
    },
    "PESTDAMAGE": {
        "Cause": "Caused by pests such as the Rhinoceros Beetle or Red Palm Weevil feeding on the crown and soft tissues.",
        "Solution": "Place pheromone traps and apply Neem seed kernel extract (5%) to the leaf axils to prevent pest entry."
    },
    "YELLOWING": {
        "Cause": "Typically caused by Nitrogen or Potassium deficiency, or waterlogging in the root zone during monsoon.",
        "Solution": "Apply 500g of Muriate of Potash per palm and improve field drainage to prevent root suffocation."
    }
}

# 3. Web Platform UI Layout
st.set_page_config(page_title="Coconut Disease Platform", layout="wide")
st.title("🥥 Coconut Leaf Disease Identification Platform")

st.sidebar.header("Settings")
# Lower confidence helps find small spots
conf_threshold = st.sidebar.slider("Sensitivity (Confidence)", 0.0, 1.0, 0.15)
uploaded_file = st.sidebar.file_uploader("Upload Leaf Image", type=['jpg', 'png', 'jpeg'])

if uploaded_file:
    img = Image.open(uploaded_file)
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original Image")
        # Updated to width='stretch' for latest Streamlit version
        st.image(img, width='stretch')

    # 4. RUN AI DETECTION
    results = model.predict(source=img, conf=conf_threshold)
    
    with col2:
        st.subheader("AI Detection Result")
        # Draw the highlighted boxes
        res_plotted = results[0].plot() 
        st.image(res_plotted, channels="BGR", width='stretch')

    # 5. Show Cause and Solution
    if len(results[0].boxes) > 0:
        # Loop through every detected box to show info
        for box in results[0].boxes:
            class_id = int(box.cls[0])
            label = model.names[class_id].upper() # Match dictionary keys
            
            st.write("---")
            st.markdown(f"### Detected Disease: :red[{label}]")
            
            if label in disease_info:
                st.warning(f"**[Cause]** \n {disease_info[label]['Cause']}")
                st.success(f"**[Solution]** \n {disease_info[label]['Solution']}")
            else:
                st.info("Additional agricultural data for this category is currently being updated.")
    else:
        st.error("AI found no defects. Try moving the Sensitivity slider to 0.05.")