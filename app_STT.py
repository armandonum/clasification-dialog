import json
import datetime
import re
import numpy as np
import os
import sys
import tkinter as tk
from tkinter import scrolledtext
import threading
import speech_recognition as sr
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.corpus import stopwords

# Descargar recursos de NLTK
try:
    nltk.download('stopwords', quiet=True)
    spanish_stopwords = set(stopwords.words('spanish'))
except:
    spanish_stopwords = set()

# Ruta local al modelo
ruta_modelo = os.path.abspath('./fine_tuned_beto')

# Verificar archivos necesarios
archivos_requeridos = ['config.json', 'model.safetensors', 'tokenizer_config.json', 'vocab.txt', 'label_encoder.pkl']
archivos_faltantes = [f for f in archivos_requeridos if not os.path.exists(os.path.join(ruta_modelo, f))]

if archivos_faltantes:
    print(f"❌ Archivos faltantes: {archivos_faltantes}")
    sys.exit(1)

# Detectar dispositivo
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️  Usando dispositivo: {device}")

# Cargar modelo y tokenizer
try:
    print("📥 Cargando modelo...")
    model = AutoModelForSequenceClassification.from_pretrained(ruta_modelo).to(device)
    print("📥 Cargando tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(ruta_modelo)
    print("📥 Cargando label encoder...")
    with open(os.path.join(ruta_modelo, 'label_encoder.pkl'), 'rb') as f:
        label_encoder = pickle.load(f)
    print(f"✅ Modelo cargado exitosamente!")
    print(f"   Emociones disponibles: {label_encoder.classes_}")
except Exception as e:
    print(f"❌ Error al cargar: {e}")
    sys.exit(1)

# Función para extraer frases clave
def extract_key_phrases(text, top_n=5):
    text = re.sub(r'[^\w\s]', '', text.lower())
    words = text.split()
    filtered_words = [word for word in words if word not in spanish_stopwords and len(word) > 2]
    
    if len(filtered_words) > 1:
        vectorizer = TfidfVectorizer(max_features=top_n, ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform([text])
        feature_names = vectorizer.get_feature_names_out()
        scores = tfidf_matrix.toarray().flatten()
        sorted_indices = np.argsort(scores)[::-1]
        return [
            {"phrase": feature_names[i], "tfidf_score": round(float(scores[i]), 4)}
            for i in sorted_indices if scores[i] > 0
        ][:top_n]
    else:
        return [{"phrase": word, "tfidf_score": 1.0} for word in filtered_words[:top_n]] if filtered_words else []

# Función de clasificación de emociones
def classify_dialogue(text):
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    
    probabilities = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
    all_emotions = label_encoder.classes_
    emotion_probs = {emotion: round(float(prob), 4) for emotion, prob in zip(all_emotions, probabilities)}
    
    predicted_class = np.argmax(probabilities)
    emotion = all_emotions[predicted_class]
    intensity = float(np.max(probabilities))
    
    top_indices = np.argsort(probabilities)[::-1][:3]
    top_emotions = [
        {"emotion": all_emotions[i], "intensity": round(float(probabilities[i]), 4)}
        for i in top_indices
    ]
    
    key_phrases = extract_key_phrases(text)
    text_length = len(text)
    word_count = len(text.split())
    timestamp = datetime.datetime.now().isoformat()
    
    return {
        "text": text,
        "text_emotions": {
            "primary_emotion": emotion,
            "primary_intensity": round(intensity, 4),
            "top_emotions": top_emotions,
            "key_phrases": key_phrases,
            "text_length": text_length,
            "word_count": word_count,
            "timestamp": timestamp
        }
    }

class EmotionClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Transcriptor de Voz y Clasificador de Emociones")
        self.root.geometry("800x600")
        self.root.configure(bg='#2c3e50')
        
        self.reconocedor = sr.Recognizer()
        self.microfono = sr.Microphone()
        self.transcribiendo = False
        
        # Configuración del reconocedor
        self.reconocedor.energy_threshold = 4000
        self.reconocedor.dynamic_energy_threshold = True
        self.reconocedor.pause_threshold = 0.8
        
        self.crear_interfaz()
        
    def crear_interfaz(self):
        # Título
        tk.Label(self.root, text="🎤 Transcriptor de Voz y Clasificador de Emociones", 
                 font=("Arial", 20, "bold"), bg='#2c3e50', fg='white').pack(pady=20)
        
        # Frame para áreas de texto
        frame_texto = tk.Frame(self.root, bg='#2c3e50')
        frame_texto.pack(padx=20, pady=10, fill=tk.BOTH, expand=True)
        
        # Área de texto para transcripción
        tk.Label(frame_texto, text="Texto Transcrito:", font=("Arial", 12, "bold"), bg='#2c3e50', fg='white').pack(anchor='w')
        self.texto_transcrito = scrolledtext.ScrolledText(
            frame_texto, wrap=tk.WORD, width=80, height=8,
            font=("Arial", 11), bg='#ecf0f1', fg='#2c3e50'
        )
        self.texto_transcrito.pack(padx=5, pady=5, fill=tk.BOTH, expand=True)
        
        # Área de texto para resultados de clasificación
        tk.Label(frame_texto, text="Resultados de Clasificación:", font=("Arial", 12, "bold"), bg='#2c3e50', fg='white').pack(anchor='w')
        self.texto_resultados = scrolledtext.ScrolledText(
            frame_texto, wrap=tk.WORD, width=80, height=8,
            font=("Arial", 11), bg='#ecf0f1', fg='#2c3e50'
        )
        self.texto_resultados.pack(padx=5, pady=5, fill=tk.BOTH, expand=True)
        
        # Frame para botones
        frame_botones = tk.Frame(self.root, bg='#2c3e50')
        frame_botones.pack(pady=20)
        
        # Botón Iniciar Transcripción
        self.boton_iniciar = tk.Button(
            frame_botones, text="▶ Iniciar Transcripción",
            command=self.iniciar_transcripcion,
            font=("Arial", 12, "bold"), bg='#27ae60', fg='white',
            padx=20, pady=10, relief=tk.RAISED, cursor="hand2"
        )
        self.boton_iniciar.grid(row=0, column=0, padx=10)
        
        # Botón Detener
        self.boton_detener = tk.Button(
            frame_botones, text="⏹ Detener",
            command=self.detener_transcripcion,
            font=("Arial", 12, "bold"), bg='#e74c3c', fg='white',
            padx=20, pady=10, relief=tk.RAISED, cursor="hand2",
            state=tk.DISABLED
        )
        self.boton_detener.grid(row=0, column=1, padx=10)
        
        # Botón Clasificar
        self.boton_clasificar = tk.Button(
            frame_botones, text="🔍 Clasificar Emociones",
            command=self.clasificar_texto,
            font=("Arial", 12, "bold"), bg='#3498db', fg='white',
            padx=20, pady=10, relief=tk.RAISED, cursor="hand2"
        )
        self.boton_clasificar.grid(row=0, column=2, padx=10)
        
        # Botón Limpiar
        self.boton_limpiar = tk.Button(
            frame_botones, text="🗑 Limpiar",
            command=self.limpiar_texto,
            font=("Arial", 12, "bold"), bg='#95a5a6', fg='white',
            padx=20, pady=10, relief=tk.RAISED, cursor="hand2"
        )
        self.boton_limpiar.grid(row=0, column=3, padx=10)
        
        # Etiqueta de estado
        self.estado = tk.Label(
            self.root, text="Listo para transcribir",
            font=("Arial", 10), bg='#2c3e50', fg='#95a5a6'
        )
        self.estado.pack(pady=5)
        
    def iniciar_transcripcion(self):
        self.transcribiendo = True
        self.boton_iniciar.config(state=tk.DISABLED)
        self.boton_detener.config(state=tk.NORMAL)
        self.boton_clasificar.config(state=tk.NORMAL)
        self.estado.config(text="🔴 Escuchando...", fg='#e74c3c')
        
        thread = threading.Thread(target=self.transcribir, daemon=True)
        thread.start()
        
    def detener_transcripcion(self):
        self.transcribiendo = False
        self.boton_iniciar.config(state=tk.NORMAL)
        self.boton_detener.config(state=tk.DISABLED)
        self.estado.config(text="Transcripción detenida", fg='#95a5a6')
        
        # Clasificar automáticamente el texto transcrito al detener
        self.clasificar_texto()
        
    def transcribir(self):
        with self.microfono as source:
            self.estado.config(text="⚙ Ajustando al ruido ambiente...")
            self.reconocedor.adjust_for_ambient_noise(source, duration=1)
            self.estado.config(text="🔴 Escuchando...", fg='#e74c3c')
            
            while self.transcribiendo:
                try:
                    audio = self.reconocedor.listen(source, timeout=5, phrase_time_limit=15)
                    texto = self.reconocedor.recognize_google(audio, language='es-ES')
                    self.texto_transcrito.insert(tk.END, texto + " ")
                    self.texto_transcrito.see(tk.END)
                except sr.WaitTimeoutError:
                    continue
                except sr.UnknownValueError:
                    continue
                except sr.RequestError as e:
                    self.texto_transcrito.insert(tk.END, f"\n[Error de conexión: {e}]\n")
                    self.detener_transcripcion()
                    break
                except Exception as e:
                    self.texto_transcrito.insert(tk.END, f"\n[Error: {e}]\n")
                    continue
                    
    def clasificar_texto(self):
        texto = self.texto_transcrito.get(1.0, tk.END).strip()
        if not texto:
            self.texto_resultados.delete(1.0, tk.END)
            self.texto_resultados.insert(tk.END, "⚠️ No hay texto para clasificar.")
            return
        
        self.estado.config(text="🤖 Clasificando emociones...", fg='#3498db')
        try:
            result = classify_dialogue(texto)
            self.texto_resultados.delete(1.0, tk.END)
            self.texto_resultados.insert(tk.END, json.dumps(result, ensure_ascii=False, indent=2))
            self.estado.config(text="✅ Clasificación completada", fg='#27ae60')
        except Exception as e:
            self.texto_resultados.delete(1.0, tk.END)
            self.texto_resultados.insert(tk.END, f"❌ Error al clasificar: {e}")
            self.estado.config(text="❌ Error en clasificación", fg='#e74c3c')
            
    def limpiar_texto(self):
        self.texto_transcrito.delete(1.0, tk.END)
        self.texto_resultados.delete(1.0, tk.END)
        self.estado.config(text="Texto limpiado - Listo para transcribir", fg='#95a5a6')

if __name__ == "__main__":
    root = tk.Tk()
    app = EmotionClassifierApp(root)
    root.mainloop()