import json
import datetime
import re
import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.corpus import stopwords

# Descargar recursos de NLTK si no están disponibles
nltk.download('stopwords', quiet=True)
spanish_stopwords = set(stopwords.words('spanish'))

# Ruta local al modelo (ajusta si tu estructura es diferente)
ruta_modelo = './fine_tuned_beto'

# Detectar dispositivo: GPU si disponible, sino CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Usando dispositivo: {device}")

# Cargar modelo, tokenizer y label_encoder
model = AutoModelForSequenceClassification.from_pretrained(ruta_modelo).to(device)
tokenizer = AutoTokenizer.from_pretrained(ruta_modelo)
with open(f'{ruta_modelo}/label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

# Función para extraer frases clave con más detalles
def extract_key_phrases(text, top_n=5):
    # Limpieza básica del texto
    text = re.sub(r'[^\w\s]', '', text.lower())
    words = text.split()

    # Filtrar stopwords y palabras cortas
    filtered_words = [word for word in words if word not in spanish_stopwords and len(word) > 2]

    # Si hay suficientes palabras, usar TF-IDF para encontrar las más relevantes con scores
    if len(filtered_words) > 1:
        vectorizer = TfidfVectorizer(max_features=top_n, ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform([text])
        feature_names = vectorizer.get_feature_names_out()
        scores = tfidf_matrix.toarray().flatten()
        # Ordenar por score descendente
        sorted_indices = np.argsort(scores)[::-1]
        key_phrases = [
            {"phrase": feature_names[i], "tfidf_score": round(float(scores[i]), 4)}
            for i in sorted_indices if scores[i] > 0
        ]
        return key_phrases[:top_n]
    else:
        # Si el texto es muy corto, devolver palabras significativas sin scores
        return [{"phrase": word, "tfidf_score": 1.0} for word in filtered_words[:top_n]] if filtered_words else []

# Función de inferencia con formato JSON más detallado
def classify_dialogue(text):
    # Tokenizar el texto
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128).to(device)

    # Inferencia
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits

    # Calcular todas las probabilidades usando softmax
    probabilities = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
    all_emotions = label_encoder.classes_
    emotion_probs = {emotion: round(float(prob), 4) for emotion, prob in zip(all_emotions, probabilities)}

    # Emoción predicha principal
    predicted_class = np.argmax(probabilities)
    emotion = all_emotions[predicted_class]
    intensity = float(np.max(probabilities))

    # Top 3 emociones alternativas
    top_indices = np.argsort(probabilities)[::-1][:3]
    top_emotions = [
        {"emotion": all_emotions[i], "intensity": round(float(probabilities[i]), 4)}
        for i in top_indices
    ]

    # Extraer frases clave
    key_phrases = extract_key_phrases(text)

    # Detalles adicionales
    text_length = len(text)
    word_count = len(text.split())
    timestamp = datetime.datetime.now().isoformat()

    # Formato de salida JSON detallado
    output = {
        "text": text,
        "text_emotions": {
            "primary_emotion": emotion,
            "primary_intensity": round(intensity, 4),
            "all_probabilities": emotion_probs,
            "top_emotions": top_emotions,
            "key_phrases": key_phrases,
            "text_length": text_length,
            "word_count": word_count,
            "timestamp": timestamp
        }
    }
    return output

# Interfaz CLI simple
def main():
    print("Bienvenido al clasificador de emociones. Escribe un texto y presiona Enter para clasificar.")
    print("Escribe 'salir' para terminar.")
    
    while True:
        texto = input("\nIngresa el texto: ").strip()
        if texto.lower() == 'salir':
            print("Saliendo...")
            break
        if not texto:
            print("Por favor, ingresa un texto válido.")
            continue
        
        result = classify_dialogue(texto)
        print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()