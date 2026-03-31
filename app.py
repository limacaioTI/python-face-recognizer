import face_recognition # Importa a biblioteca, não o nome do arquivo

# Carrega as imagens das pastas corretas
known_image = face_recognition.load_image_file("faces/Messi.jpg")
unknown_image = face_recognition.load_image_file("faces/Cristiano Ronaldo.jpg")

# Gera os encodings (mapeamento numérico do rosto)
messi_encoding = face_recognition.face_encodings(known_image)[0]
unknown_encoding = face_recognition.face_encodings(unknown_image)[0]

# Compara os rostos
results = face_recognition.compare_faces([messi_encoding], unknown_encoding)

# Exibe o resultado de forma legível
if results[0]:
    print("Resultado: É o Messi!")
else:
    print("Resultado: Não é o Messi.")