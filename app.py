
import streamlit as st
from PIL import Image
from classifier import predict_image

st.set_page_config(
    page_title="WasteWise AI",
    page_icon="♻️",
    layout="wide"
)

st.title("♻️ WasteWise AI")
st.subheader("Smart Waste Classification System")

st.write(
    "Upload an image of waste and let AI identify "
    "its category and suggest the correct disposal method."
)

st.divider()

disposal_tips = {
    "cardboard": "Keep cardboard clean and dry. Flatten boxes and send them for recycling.",
    "glass": "Separate glass items and send them to an appropriate glass recycling facility.",
    "metal": "Separate metal cans and scrap for metal recycling.",
    "paper": "Keep paper clean and dry. Recycle it through paper collection services.",
    "plastic": "Clean and dry plastic containers. Separate them according to local recycling guidelines.",
    "trash": "Dispose of non-recyclable waste through the appropriate municipal waste collection system."
}

uploaded_file = st.file_uploader(
    "Upload a waste image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Uploaded Waste Image",
            use_container_width=True
        )

    with col2:
        st.subheader("AI Classification")

        with st.spinner("Analyzing your image..."):
            try:
                predicted_class, confidence = predict_image(image)

                st.success("Classification completed!")

                st.metric(
                    "Predicted Category",
                    predicted_class.capitalize()
                )

                st.metric(
                    "Confidence Score",
                    f"{confidence:.2f}%"
                )

                st.subheader("Disposal Recommendation")

                st.info(disposal_tips.get(
                    predicted_class.lower(),
                    "Follow your local waste disposal guidelines."
                ))

            except Exception as e:
                st.error(f"Prediction failed: {e}")

st.divider()

st.markdown(
    "### 🌱 Our Mission\n"
    "Promoting responsible waste management "
    "and sustainable consumption through Artificial Intelligence."
)

st.caption(
    "WasteWise AI | SDG 12 – Responsible Consumption and Production"
)
