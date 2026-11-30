# 1. Image de base (OS Ubuntu + Python + PyTorch + CUDA 12.1)
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

# 2. Variables d'environnement pour un comportement propre de Python
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 3. Définition du dossier de travail interne au conteneur
WORKDIR /app

# 4. Installation des outils système Linux minimaux
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# 5. Copie et installation des dépendances Python (en profitant du cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 6. Copie du code source du projet
COPY src/ ./src/

# 7. Documentation du port réseau utilisé par Jupyter Lab
EXPOSE 8888

# 8. Commande par défaut au démarrage du conteneur
CMD ["bash"]
