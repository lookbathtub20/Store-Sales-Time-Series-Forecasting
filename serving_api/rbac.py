import hashlib
import os
from datetime import datetime, timedelta, timezone
import jwt
from azure.cosmos import CosmosClient, PartitionKey
from dotenv import load_dotenv
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

load_dotenv()

JWT_SECRET = os.getenv("JWT_SECRET", "storesales-super-secret-key")
JWT_ALGORITHM = "HS256"
TOKEN_EXPIRE_MINUTES = 120

security = HTTPBearer()

# Connect to Cosmos DB Users Container
cosmos_client = CosmosClient(
    os.environ["COSMOS_ENDPOINT"],
    os.environ["COSMOS_KEY"],
    connection_verify=False,
)
db = cosmos_client.create_database_if_not_exists(id=os.environ["COSMOS_DATABASE"])
users_container = db.create_container_if_not_exists(
    id=os.getenv("COSMOS_USERS_CONTAINER", "users"),
    partition_key=PartitionKey(path="/role"),
)


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def seed_default_users():
    """Creates default owner and employee accounts in Cosmos DB if they don't exist."""
    defaults = [
        {"id": "owner1", "username": "owner1", "password_hash": hash_password("owner123"), "role": "owner"},
        {"id": "emp1", "username": "emp1", "password_hash": hash_password("emp123"), "role": "employee"},
    ]
    for user in defaults:
        users_container.upsert_item(user)


def authenticate_user(username: str, password: str) -> dict:
    items = list(
        users_container.query_items(
            query="SELECT * FROM c WHERE c.username = @u",
            parameters=[{"name": "@u", "value": username}],
            enable_cross_partition_query=True,
        )
    )
    if not items or items[0]["password_hash"] != hash_password(password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )
    return items[0]


def create_access_token(username: str, role: str) -> str:
    payload = {
        "sub": username,
        "role": role,
        "exp": datetime.now(timezone.utc) + timedelta(minutes=TOKEN_EXPIRE_MINUTES),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> dict:
    token = credentials.credentials
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return {"username": payload["sub"], "role": payload["role"]}
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")


def require_role(allowed_roles: list[str]):
    def role_checker(user: dict = Depends(get_current_user)) -> dict:
        if user["role"] not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user['role']}' is not authorized. Allowed: {allowed_roles}",
            )
        return user
    return role_checker