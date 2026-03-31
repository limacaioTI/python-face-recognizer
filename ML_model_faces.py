import face_recognition
import cv2
import os
import numpy as np
from sklearn import svm

# Probabilidade mínima para aceitar o rótulo; abaixo disso → "Desconhecido"
CONFIDENCE_MIN = 0.45


def predicao_com_confianca(clf, encoding):
    probs = clf.predict_proba([encoding])[0]
    i = int(np.argmax(probs))
    confidence = float(probs[i])
    if probs[i] < CONFIDENCE_MIN:
        return "Desconhecido", confidence
    return clf.classes_[i], confidence


# Listas para armazenar os dados de treino
encodings = []
names = []

# 1. Definir o diretório de treino (Caminho relativo)
train_path = "train_dir"

# Verifica se a pasta existe para não dar erro
if not os.path.exists(train_path):
    print(f"Erro: A pasta '{train_path}' não foi encontrada!")
    exit()

# Listar SOMENTE as pastas das pessoas (ignorando arquivos na raiz, como .DS_Store e JPGs)
train_dir = [
    f
    for f in os.listdir(train_path)
    if not f.startswith('.') and os.path.isdir(os.path.join(train_path, f))
]

print("Treinando o modelo... Isso pode demorar dependendo do número de fotos.")

# Loop por cada pessoa
for person in train_dir:
    person_folder = os.path.join(train_path, person)
    pix = [
        f
        for f in os.listdir(person_folder)
        if not f.startswith('.') and os.path.isfile(os.path.join(person_folder, f))
    ]

    for person_img in pix:
        img_path = os.path.join(person_folder, person_img)
        
        # Carregar imagem
        face = face_recognition.load_image_file(img_path)
        face_bounding_boxes = face_recognition.face_locations(face)

        # Só treina se houver exatamente UM rosto na foto
        if len(face_bounding_boxes) == 1:
            # Correção para o Mac (Array Contíguo)
            face_enc = face_recognition.face_encodings(face)[0]
            encodings.append(face_enc)
            names.append(person)
            print(f"✅ {person}: {person_img} processada.")
        else:
            print(f"⚠️ {person}/{person_img} pulada (0 ou + de 1 rosto encontrado).")

# 2. Criar e treinar o classificador SVC
if len(encodings) > 0:
    clf = svm.SVC(gamma='scale', probability=True)
    clf.fit(encodings, names)
    print("--- Treinamento Concluído! ---")
else:
    print("Nenhum dado de treino encontrado. Abortando.")
    exit()

# 3. (Opcional) Testar em uma imagem estática
# A sua imagem está em `train_dir/elenco-friends.jpg`
test_filename = os.path.join(train_path, "elenco-friends2.jpeg")
if os.path.exists(test_filename):
    test_image = face_recognition.load_image_file(test_filename)
    face_locations = face_recognition.face_locations(test_image)
    print(f"Rostos detectados na imagem de teste: {len(face_locations)}")

    # Garante que cada encoding corresponde à mesma face_location detectada
    test_encodings = face_recognition.face_encodings(
        test_image, face_locations, model="large"
    )
    test_face_labels = []
    for enc in test_encodings:
        name, conf = predicao_com_confianca(clf, enc)
        label = f"{name} ({conf * 100:.1f}%)"
        test_face_labels.append(label)
        print(f"👤 Encontrado: {label}")

    # Desenha caixas + nomes e salva uma nova imagem de saída
    test_image_bgr = cv2.cvtColor(test_image, cv2.COLOR_RGB2BGR)
    for (top, right, bottom, left), label in zip(face_locations, test_face_labels):
        color = (0, 0, 255) if label.startswith("Desconhecido") else (0, 255, 0)
        cv2.rectangle(test_image_bgr, (left, top), (right, bottom), color, 2)
        cv2.rectangle(
            test_image_bgr, (left, bottom - 30), (right, bottom), color, cv2.FILLED
        )
        cv2.putText(
            test_image_bgr,
            label,
            (left + 6, bottom - 8),
            cv2.FONT_HERSHEY_DUPLEX,
            0.6,
            (255, 255, 255),
            1,
        )

    output_filename = os.path.join(train_path, "elenco-friends-resultado.jpg")
    cv2.imwrite(output_filename, test_image_bgr)
    print(f"🖼️ Imagem de resultado salva em: {output_filename}")
else:
    print(f"(Opcional) '{test_filename}' não encontrado — pulando teste em arquivo.")

# 4. Webcam ao vivo (classificação com o SVM treinado)
print("\nWebcam: pressione 'q' para sair.")

video_capture = cv2.VideoCapture(0)
process_this_frame = True
face_locations = []
face_labels = []

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    if process_this_frame:
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = np.ascontiguousarray(
            cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        )
        face_locations = face_recognition.face_locations(rgb_small_frame)
        encodings_frame = face_recognition.face_encodings(
            rgb_small_frame, face_locations, model="large"
        )
        face_labels = []
        for enc in encodings_frame:
            name, conf = predicao_com_confianca(clf, enc)
            face_labels.append(f"{name} ({conf * 100:.1f}%)")

    process_this_frame = not process_this_frame

    for (top, right, bottom, left), label in zip(face_locations, face_labels):
        top, right, bottom, left = top * 4, right * 4, bottom * 4, left * 4
        color = (0, 0, 255) if label.startswith("Desconhecido") else (0, 255, 0)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.rectangle(
            frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED
        )
        cv2.putText(
            frame,
            label,
            (left + 6, bottom - 6),
            cv2.FONT_HERSHEY_DUPLEX,
            0.8,
            (255, 255, 255),
            1,
        )

    cv2.imshow("SVM + Webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video_capture.release()
cv2.destroyAllWindows()