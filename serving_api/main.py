from fastapi import FastAPI, Depends, HTTPException, Header
from pydantic import BaseModel
from typing import Optional

app = FastAPI(title="Gold Serving API (RBAC)")

# Mock role lookup (replace with JWT decoding in Phase 2)
MOCK_TOKENS = {
    "admin-token": {"role": "admin", "store_nbr": None},
    "manager-token": {"role": "store_manager", "store_nbr": 1},
    "analyst-token": {"role": "analyst", "store_nbr": None},
}

def get_current_user(x_api_token: str = Header(...)):
    user = MOCK_TOKENS.get(x_api_token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid token")
    return user

class AnalystProjection(BaseModel):
    date: str
    store_nbr: int
    family: str
    predicted_sales: float

class AdminProjection(AnalystProjection):
    model_version: str
    confidence_score: float

@app.get("/gold/predictions")
def get_predictions(user: dict = Depends(get_current_user)):
    # Placeholder Gold records (replace with Cosmos DB Gold query)
    gold_docs = [
        {"date": "2017-08-16", "store_nbr": 1, "family": "GROCERY I", "predicted_sales": 2450.5, "model_version": "v1.0", "confidence_score": 0.92},
        {"date": "2017-08-16", "store_nbr": 2, "family": "GROCERY I", "predicted_sales": 1890.0, "model_version": "v1.0", "confidence_score": 0.89},
    ]

    if user["role"] == "store_manager":
        gold_docs = [d for d in gold_docs if d["store_nbr"] == user["store_nbr"]]

    if user["role"] == "admin":
        return [AdminProjection(**d) for d in gold_docs]
    return [AnalystProjection(**d) for d in gold_docs]