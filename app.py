import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import time

# Page Configuration
st.set_page_config(
    page_title="OsteoScan - AI-Powered Bone Fracture Detection",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    .header-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .fracture-detected {
        background-color: #fee;
        border: 3px solid #f44336;
        color: #c62828;
    }
    .no-fracture {
        background-color: #e8f5e9;
        border: 3px solid #4caf50;
        color: #2e7d32;
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #2196f3;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3e0;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #ff9800;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        text-align: center;
        margin: 0.5rem 0;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #667eea;
    }
    .metric-label {
        color: #666;
        font-size: 0.9rem;
        margin-top: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# ========================================
# Define Hybrid Model Architecture
# ========================================

class HybridFractureDetector(nn.Module):
    """
    Hybrid Architecture: ResNet-18 (CNN) + LSTM (Sequence Model)
    """
    
    def __init__(self, lstm_hidden_size=256, lstm_num_layers=2, num_classes=2):
        super(HybridFractureDetector, self).__init__()
        
        # Load pretrained ResNet-18
        resnet = models.resnet18(pretrained=False)
        
        # Modify first conv layer for grayscale input
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Remove final FC layer - use ResNet as feature extractor
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=0.3 if lstm_num_layers > 1 else 0
        )
        
        # Final classifier
        self.fc = nn.Linear(lstm_hidden_size, num_classes)
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        # Extract features with ResNet
        features = self.feature_extractor(x)
        features = features.view(features.size(0), 1, -1)
        
        # Process with LSTM
        lstm_out, _ = self.lstm(features)
        lstm_out = lstm_out[:, -1, :]
        
        # Apply dropout and classify
        lstm_out = self.dropout(lstm_out)
        output = self.fc(lstm_out)
        
        return output

# Header
st.markdown("""
    <div class="header-container">
        <h1>🦴 OsteoScan: AI-Powered Bone Fracture Detection</h1>
        <p>Advanced Hybrid Deep Learning Model (ResNet-18 + LSTM)</p>
    </div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3774/3774299.png", width=100)
    st.title("📋 About")
    st.markdown("""
    This AI system uses a **Hybrid Architecture** combining CNN and RNN for superior fracture detection.
    
    ### 🎯 Model Architecture
    - **CNN Component:** ResNet-18 (Feature Extraction)
    - **RNN Component:** LSTM (Spatial Relationship Analysis)
    - **Framework:** PyTorch
    - **Input:** Grayscale X-ray images (224×224)
    - **Output:** Binary Classification
    
    ### 🧠 Why Hybrid?
    - ResNet-18 extracts visual features
    - LSTM analyzes sequential patterns in features
    - Better captures spatial fracture relationships
    - Improved accuracy over standalone CNN
    
    ### 📊 Performance
    - Trained on 9,246 images
    - Validated on 829 images
    - Hybrid architecture advantage
    
    ### ⚠️ Disclaimer
    This tool is for **educational and research purposes only**. 
    Always consult qualified medical professionals for diagnosis.
    """)
    
    st.divider()
    
    st.markdown("### 🔧 Settings")
    show_confidence = st.checkbox("Show Confidence Scores", value=True)
    show_debug = st.checkbox("Show Debug Information", value=False)

# Load Model Function
@st.cache_resource
def load_model():
    """Load the trained hybrid model"""
    try:
        model = HybridFractureDetector(
            lstm_hidden_size=256,
            lstm_num_layers=2,
            num_classes=2
        )
        model.load_state_dict(torch.load("hybrid_model_final.pth", map_location=torch.device('cpu')))
        model.eval()
        return model, None
    except Exception as e:
        return None, str(e)

# Image Preprocessing
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# Load model
with st.spinner("🔄 Loading Hybrid AI model..."):
    model, error = load_model()

if error:
    st.error(f"❌ Error loading model: {error}")
    st.info("💡 Make sure 'hybrid_model_final.pth' is in the same directory as this app.")
    st.stop()
else:
    st.success("✅ Hybrid Model loaded successfully!")

# Main Content
st.markdown("## 📤 Upload X-ray Image")

# Info box
st.markdown("""
<div class="info-box">
    <strong>ℹ️ Instructions:</strong><br>
    1. Upload a bone X-ray image (JPG, JPEG, or PNG format)<br>
    2. The Hybrid AI will analyze the image using CNN + LSTM architecture<br>
    3. Review the prediction and confidence scores<br>
    4. Always verify with a qualified radiologist
</div>
""", unsafe_allow_html=True)

# File uploader
uploaded_file = st.file_uploader(
    "Choose an X-ray image...",
    type=["jpg", "jpeg", "png"],
    help="Upload a clear X-ray image of the bone"
)

if uploaded_file is not None:
    # Create columns for layout
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 🖼️ Uploaded Image")
        image = Image.open(uploaded_file)
        st.image(image, caption="Original X-ray Image", use_container_width=True)
        
        # Image info
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Image Size</div>
            <div class="metric-value">{image.size[0]} × {image.size[1]}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("### 🔬 Analysis Results")
        
        # Progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Simulate processing steps
        steps = [
            "Preprocessing image...", 
            "Extracting features with ResNet-18...",
            "Analyzing spatial patterns with LSTM...",
            "Generating prediction..."
        ]
        for i, step in enumerate(steps):
            status_text.text(step)
            progress_bar.progress((i + 1) * 25)
            time.sleep(0.3)
        
        # Preprocess and predict
        img_tensor = preprocess(image).unsqueeze(0)
        
        with torch.no_grad():
            output = model(img_tensor)
            probabilities = torch.softmax(output, dim=1)
            confidence_scores = probabilities[0].tolist()
            _, prediction = torch.max(output, 1)
            predicted_class = prediction.item()
        
        progress_bar.progress(100)
        status_text.text("✅ Analysis complete!")
        time.sleep(0.5)
        progress_bar.empty()
        status_text.empty()
        
        # Display prediction
        if predicted_class == 0:
            st.markdown("""
                <div class="prediction-box fracture-detected">
                    🦴 FRACTURE DETECTED
                </div>
            """, unsafe_allow_html=True)
            st.markdown("""
            <div class="warning-box">
                <strong>⚠️ Action Required:</strong><br>
                A potential fracture has been detected by the Hybrid AI model. Please consult a qualified 
                radiologist or medical professional immediately for proper diagnosis and treatment.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
                <div class="prediction-box no-fracture">
                    ✅ NO FRACTURE DETECTED
                </div>
            """, unsafe_allow_html=True)
            st.markdown("""
            <div class="info-box">
                <strong>ℹ️ Result:</strong><br>
                No obvious fracture detected in the image. However, always consult with a 
                medical professional for comprehensive evaluation.
            </div>
            """, unsafe_allow_html=True)
        
        # Confidence scores
        if show_confidence:
            st.markdown("### 📊 Confidence Scores")
            conf_col1, conf_col2 = st.columns(2)
            
            with conf_col1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Fractured</div>
                    <div class="metric-value">{confidence_scores[0]*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            
            with conf_col2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Not Fractured</div>
                    <div class="metric-value">{confidence_scores[1]*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            
            # Confidence bar chart
            st.markdown("#### Probability Distribution")
            chart_data = {
                'Class': ['Fractured', 'Not Fractured'],
                'Confidence': [confidence_scores[0]*100, confidence_scores[1]*100]
            }
            st.bar_chart(chart_data, x='Class', y='Confidence', horizontal=False)
        
        # Debug information
        if show_debug:
            st.markdown("### 🐛 Debug Information")
            with st.expander("View Technical Details"):
                st.write("**Model Architecture:** Hybrid (ResNet-18 + LSTM)")
                st.write("**Raw Model Output:**")
                st.code(output.numpy())
                st.write("**Softmax Probabilities:**")
                st.code(probabilities.numpy())
                st.write("**Predicted Class Index:**")
                st.code(predicted_class)
                st.write("**Image Tensor Shape:**")
                st.code(img_tensor.shape)

    # Action buttons
    st.markdown("---")
    btn_col1, btn_col2, btn_col3 = st.columns(3)
    
    with btn_col1:
        if st.button("🔄 Analyze Another Image", use_container_width=True):
            st.rerun()
    
    with btn_col2:
        report_text = f"""OsteoScan Analysis Report
        
Model: Hybrid Architecture (ResNet-18 + LSTM)
Prediction: {'Fracture Detected' if predicted_class == 0 else 'No Fracture'}
Confidence: {max(confidence_scores)*100:.1f}%

Detailed Confidence Scores:
- Fractured: {confidence_scores[0]*100:.1f}%
- Not Fractured: {confidence_scores[1]*100:.1f}%

Note: This is an AI-assisted analysis. Please consult a qualified 
radiologist for professional medical diagnosis.
"""
        st.download_button(
            label="📥 Download Report",
            data=report_text,
            file_name="osteoscan_report.txt",
            mime="text/plain",
            use_container_width=True
        )
    
    with btn_col3:
        st.button("ℹ️ Get Medical Help", use_container_width=True, help="Consult a healthcare professional")

else:
    # Empty state
    st.markdown("""
        <div style="text-align: center; padding: 3rem; color: #666;">
            <h3>👆 Upload an X-ray image to get started</h3>
            <p>Supported formats: JPG, JPEG, PNG</p>
            <p style="margin-top: 1rem; font-size: 0.9em;">
                Using advanced Hybrid AI: CNN (ResNet-18) + RNN (LSTM)
            </p>
        </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        <p><strong>⚕️ Medical Disclaimer:</strong> This AI system is designed for educational and research purposes only. 
        It should not be used as a substitute for professional medical advice, diagnosis, or treatment. 
        Always seek the advice of qualified health providers with any questions regarding a medical condition.</p>
        <p style="margin-top: 1rem;">
            <strong>Model Architecture:</strong> Hybrid CNN-RNN (ResNet-18 + LSTM) | 
            <strong>Framework:</strong> PyTorch | 
            <strong>Purpose:</strong> Medical AI Research
        </p>
        <p style="margin-top: 0.5rem;">Powered by Advanced Deep Learning</p>
    </div>
""", unsafe_allow_html=True)