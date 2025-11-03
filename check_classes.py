import pickle
import os

ruta_modelo = './fine_tuned_beto'
try:
    with open(os.path.join(ruta_modelo, 'label_encoder.pkl'), 'rb') as f:
        label_encoder = pickle.load(f)
    print("✅ Clases de emociones encontradas:")
    print(label_encoder.classes_)
    print(f"Total de clases: {len(label_encoder.classes_)}")
except Exception as e:
    print(f"❌ Error cargando label_encoder: {e}")