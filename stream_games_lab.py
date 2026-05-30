from typing import Any, List, Optional

from datasets import load_dataset
from pgvector.sqlalchemy import Vector
from sentence_transformers import SentenceTransformer
from sqlalchemy import Boolean, Engine, Float, Integer, String, Text, create_engine, select
from sqlalchemy.engine import URL
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from tqdm import tqdm

# Konfiguracja
N = 4000  # lab: 40000
CHECKPOINT = "distiluse-base-multilingual-cased-v2"
REBUILD_TABLE = True
RUN_INSERT = True

# db creation
db_url = URL.create(
    drivername="postgresql+psycopg",
    username="postgres",
    password="password",
    host="localhost",
    port=5555,
    database="similarity_search_service_db",
)
# Engine + table creation
engine = create_engine(db_url)


# Schema model
class Base(DeclarativeBase):
    __abstract__ = True


class Games(Base):
    __tablename__ = "games"
    __table_args__ = {"extend_existing": True}

    # the vector size produced by the model taken from documentation https://huggingface.co/sentence-transformers/distiluse-base-multilingual-cased-v2
    VECTOR_LENGTH = 512 # check the model output dimensionality 

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(256))
    description: Mapped[str] = mapped_column(Text)
    windows: Mapped[bool] = mapped_column(Boolean)
    linux: Mapped[bool] = mapped_column(Boolean)
    mac: Mapped[bool] = mapped_column(Boolean)
    price: Mapped[float] = mapped_column(Float)
    game_description_embedding: Mapped[List[float]] = mapped_column(
        Vector(VECTOR_LENGTH)
    )


def init_schema():
    if REBUILD_TABLE:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)


# Dataset
def load_steam_dataset(n: int = N):
    raw = load_dataset("FronkonGames/steam-games-dataset")
    print(raw["train"].features)
    # get columns names and types
    columns = raw["train"].features
    print(columns)
    columns_to_keep = ["name", "windows", "linux", "mac", "detailed_description", "supported_languages", "price"]
    dataset = raw["train"].select_columns(columns_to_keep).select(range(N))
    return dataset


# Embeddingi
model = SentenceTransformer(CHECKPOINT)


def generate_embeddings(text: str) -> list[float]:
    return model.encode(text).tolist()


def insert_games(engine, dataset):
    with tqdm(total=len(dataset)) as pbar:
        for i, game in enumerate(dataset):
            game_description = game["detailed_description"] or ""
            game_embedding = generate_embeddings(game_description)
            name, windows, linux, mac, price = game["name"], game["windows"], game["linux"], game["mac"], game["price"]
            # keep rows with the required fields; windows/linux/mac are platform flags (True/False),
            # # not missing-data signals — don't gate the insert on them or you discard most of the dataset
            if name and game_description and price is not None:
                game = Games(
                   name=game["name"], 
                   description=game_description,
                   windows=game["windows"], 
                   linux=game["linux"], 
                   mac=game["mac"], 
                   price=game["price"], 
                   game_description_embedding=game_embedding
                   )
                with Session(engine) as session:
                    session.add(game)
                    session.commit()
            pbar.update(1)


# Searching
def find_game(
    engine: Engine, 
    game_description: str, 
    windows: Optional[bool] = None, 
    linux: Optional[bool] = None,
    mac: Optional[bool] = None,
    price: Optional[int] = None
):
    with Session(engine) as session:
        game_embedding = generate_embeddings(game_description)# generate game embedding
    
        query = (
            select(Games)
            .order_by(Games.game_description_embedding.cosine_distance(game_embedding))
        )
        
        if price:
            query = query.filter(Games.price <= price)
        if windows:
            query = query.filter(Games.windows == True)
        if linux:
            query = query.filter(Games.linux == True)
        if mac:
            query = query.filter(Games.mac == True)
        
        result = session.execute(query, execution_options={"prebuffer_rows": True})
        game = result.scalars().first()
        
        return game

def print_game(label: str, game: Games):
    print(f"\n   {label}   ")
    print(f"Game: {game.name}")
    print(f"Price: {game.price}")
    print(f"Description: {game.description[:300]}...")


def main() -> None:
    init_schema()
    dataset = load_steam_dataset()
    print(f"Number of records in dataset: {len(dataset)}")

    if RUN_INSERT:
        print("Inserting into database...")
        insert_games(engine, dataset)

    game = find_game(
        engine,
        "This is a game about a hero who saves the world",
        price=10,
    )
    print_game("Hero + price<=10", game)

    game = find_game(
        engine,
        game_description="Home decorating",
        price=20,
    )
    print_game("Home decorating + price<=20", game)

    game = find_game(
        engine,
        game_description="Home decorating",
        mac=True,
        price=5,
    )
    print_game("Home decorating + mac + price<=5", game)


if __name__ == "__main__":
    main()