# 🌿 CropCare – Hybrid Plant Disease Detection

An AI-powered web application that detects **plant diseases from leaf images** and provides **smart farming recommendations** using **Deep Learning** and **Generative AI**.

This project combines the power of **EfficientNet-B0** and **ResNet18** in a hybrid architecture to improve prediction accuracy and assist farmers with practical disease prevention and treatment suggestions.

---

# 🚀 Features

✅ Detect plant diseases from uploaded leaf images
✅ Hybrid Deep Learning Model (**EfficientNet-B0 + ResNet18**)
✅ AI-generated prevention and treatment recommendations
✅ Multi-language support (**English + Hindi**)
✅ Disease prediction confidence score
✅ Detection history storage using SQLite
✅ Interactive analytics dashboard with Plotly
✅ Simple and user-friendly Streamlit interface

---

# 🧠 Tech Stack

| Technology           | Purpose                    |
| -------------------- | -------------------------- |
| Python               | Core Programming           |
| Streamlit            | Web Application UI         |
| PyTorch              | Deep Learning Framework    |
| EfficientNet-B0      | Feature Extraction         |
| ResNet18             | Disease Classification     |
| SQLite               | Database Storage           |
| Hugging Face Llama 3 | AI Farming Recommendations |
| Plotly & Pandas      | Visualization & Analytics  |

---

# 📂 Project Structure

```bash
CropCare/
│
├── app.py
├── CustomModelCode.ipynb
├── requirements.txt
├── hybrid_plant_disease_full_checkpoint.pth
├── crop_history.db
├── .env
└── README.md
```

---

# ⚙️ Installation & Setup

## 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/Hybrid-Plant-Disease-Detection.git
cd Hybrid-Plant-Disease-Detection
```

---

## 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 3️⃣ Add Hugging Face Token

Create a `.env` file in the root directory:

```env
HF_TOKEN=your_huggingface_token
```

---

## 4️⃣ Run the Application

```bash
streamlit run app.py
```

---

# 🔍 How It Works

```text
Upload Leaf Image
        ↓
Image Preprocessing
        ↓
Hybrid Deep Learning Model
(EfficientNet-B0 + ResNet18)
        ↓
Disease Prediction
        ↓
Confidence Score
        ↓
AI-Based Farming Advice
```

---

# 📊 Model Information

The hybrid model combines:

* **EfficientNet-B0** for efficient feature extraction
* **ResNet18** for robust classification
* Fusion layer for improved prediction performance

The model is trained on plant leaf disease datasets to identify multiple crop diseases accurately.

---

# 🌐 AI Farming Assistant

After disease detection, the application uses **Hugging Face Llama 3** to generate:

* Disease explanation
* Prevention methods
* Treatment suggestions
* Farming best practices

Supported Languages:

* English
* Hindi

---

# 📸 Application Preview

## Upload Leaf Image

* Upload plant leaf images for disease detection

## Prediction Dashboard

* Disease name
* Confidence score
* Visualization charts

## AI Recommendations

* Smart treatment suggestions
* Preventive farming advice

---

# 📦 Requirements

Some major dependencies used:

```txt
streamlit
torch
torchvision
pandas
plotly
sqlite3
python-dotenv
requests
```

Install all dependencies using:

```bash
pip install -r requirements.txt
```

---

# 🔮 Future Improvements

* 🌱 Support more crop varieties
* 📱 Mobile application integration
* ☁️ Cloud deployment
* 📈 Real-time disease monitoring
* 🌍 Multi-language expansion

---

# 👨‍💻 Author

**Ansh Bansal**
B.Tech CSE Student | AI & Full Stack Enthusiast

---

# ⭐ Support

If you like this project:

⭐ Star the repository
🍴 Fork the project
📢 Share with others

---
