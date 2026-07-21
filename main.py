import os
import json
from typing import List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# 1. Création UNIQUE de l'application FastAPI
app = FastAPI(title="Backend Price Tag IA - Groq Gratuit")

# 2. Configuration CORS (Indispensable pour React)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Client Groq API
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# 📥 Modèles Pydantic
class ProduitInput(BaseModel):
    reference: str = Field(..., example="12000 BTU")
    categorie: str = Field(..., example="Climatiseur")
    marque: str = Field(..., example="Midea")

class EtiquetteResponse(BaseModel):
    marque: str
    reference: str
    categorie: str
    designation: str
    dimensions: str
    caracteristiques: List[str]


# ------------------------------------------------------------------------------
# 🟢 4. ROUTE GET SIMPLE POUR TESTER LE BACKEND DEPUIS TON FRONTEND
# ------------------------------------------------------------------------------
@app.get("/")
async def test_connexion():
    return {
        "status": "online",
        "message": "Le serveur FastAPI Price Tag est opérationnel et connecté !"
    }


# ------------------------------------------------------------------------------
# 🟡 5. ROUTE POST POUR LA GÉNÉRATION D'ÉTIQUETTES
# ------------------------------------------------------------------------------
@app.post("/api/generer-etiquette", response_model=EtiquetteResponse)
async def generer_etiquette(produit: ProduitInput):
    
    prompt = f"""
    Produit à analyser :
    - Marque : '{produit.marque}'
    - Référence : '{produit.reference}'
    - Catégorie : '{produit.categorie}'

    Extrais les informations techniques et réponds UNIQUEMENT avec un objet JSON strict :
    {{
        "designation": "Nom commercial complet et propre du produit",
        "dimensions": "Dimensions du produit",
        "caracteristiques": [
            "Caractéristique 1",
            "Caractéristique 2",
            "Caractéristique 3",
            "Caractéristique 4"
        ]
    }}

    CONSIGNES STRICTES DE FORMATAGE :
    1. FORMAT DES DIMENSIONS (OBLIGATOIREMENT EN CM) :
       - Tu DOIS utiliser STRICTEMENT la syntaxe : '[Hauteur]H*[Largeur]L*[Profondeur]P cm'.
       - Exemple pour produit classique : '120H*3L*30P cm'
       - Exemple pour climatiseur (2 unités) : 'Int: 29H*80L*20P cm | Ext: 54H*72L*26P cm'
       - Ne rajoute AUCUN espace entre le chiffre et les lettres H, L, P (écris '120H*3L*30P cm', pas '120 H * 3 L').
    
    2. CARACTÉRISTIQUES :
       - Fournis EXACTEMENT 4 caractéristiques techniques.
       - Chaque caractéristique doit être TRÈS BRÈVE (2 à 5 mots maximum par point).
    """

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "Tu es un expert en fiches techniques qui répond uniquement en JSON strict."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1
        )
        
        raw_text = response.choices[0].message.content
        data_ia = json.loads(raw_text)

        return EtiquetteResponse(
            marque=produit.marque,
            reference=produit.reference,
            categorie=produit.categorie,
            designation=data_ia.get("designation", f"{produit.marque} {produit.reference}"),
            dimensions=data_ia.get("dimensions", "N/A"),
            caracteristiques=data_ia.get("caracteristiques", [])
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur API Groq : {str(e)}")