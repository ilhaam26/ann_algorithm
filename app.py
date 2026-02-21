from flask import Flask, request, jsonify
import numpy as np
from tensorflow.keras.models import load_model
import joblib
import os

app = Flask(__name__)

# Memuat model dan scaler saat server menyala
model = load_model('model_baterai_ann.h5')
scaler = joblib.load('scaler_baterai.pkl')

@app.route('/')
def home():
    return "API ANN Baterai Solar Aktif!"

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        # Menangkap data JSON dari Laravel
        data = request.get_json()
        
        if not data or 'voltage' not in data:
            return jsonify({"error": "Data 'voltage' wajib dikirim"}), 400

        voltage = float(data['voltage'])

        # Menyiapkan data untuk ANN
        live_data = np.array([[voltage]])
        live_data_scaled = scaler.transform(live_data)
        
        # Prediksi
        prediction = model.predict(live_data_scaled)[0][0]
        
        # Berdasarkan training: angka > 0.5 berarti TETAP (1), angka <= 0.5 berarti PINDAH (0)
        decision = "TETAP" if prediction > 0.5 else "PINDAH"

        return jsonify({
            "status": "success",
            "voltage_received": voltage,
            "decision": decision,
            "confidence_score": float(prediction)
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Konfigurasi port untuk server Cloud
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)