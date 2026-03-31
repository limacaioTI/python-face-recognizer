# Reconhecimento facial

Projeto simples em Python que compara uma foto **desconhecida** com uma foto **de referência** (Messi) usando a biblioteca [`face_recognition`](https://github.com/ageitgey/face_recognition).

## O que faz

1. Carrega duas imagens da pasta `faces/`.
2. Gera os *encodings* faciais de cada uma.
3. Compara e imprime se o rosto desconhecido corresponde ao de referência.

## Pré-requisitos

- Python 3 (recomendado 3.10+)
- No macOS/Linux, `dlib` costuma exigir ferramentas de build (por exemplo, CMake e um compilador C++). Siga a [documentação do dlib](http://dlib.net/) ou do `face_recognition` se a instalação falhar.

## Instalação

```bash
cd "Face Recognition"
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Estrutura esperada

Coloque as imagens em `faces/`:

| Arquivo       | Uso                          |
|---------------|------------------------------|
| `Messi.jpg`   | Rosto conhecido (referência) |
| `unknown.jpg` | Rosto a ser comparado        |

Os nomes estão fixos no código (`app.py`).

## Como executar

```bash
python app.py
```

Saída possível:

- `Resultado: É o Messi!` — comparação positiva  
- `Resultado: Não é o Messi.` — comparação negativa  

## Dependências principais

- `face_recognition` — API de alto nível para encodings e comparação  
- `dlib` — backend usado pela biblioteca  
- `opencv-python`, `numpy` — suporte a imagens e arrays  

---

*Nota: `pathlib` na lista de requirements é da biblioteca padrão do Python; não precisa ser instalada via pip.*
