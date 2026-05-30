from typing import List

import numpy as np
from pgvector.sqlalchemy import Vector
from sqlalchemy import Engine, Integer, String, create_engine, select
from sqlalchemy.engine import URL
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

# db creation
db_url = URL.create(
    drivername="postgresql+psycopg",
    username="postgres",
    password="password",
    host="localhost",
    port=5555,
    database="similarity_search_service_db",
)


# Schema model
# Create the base class for the table definition
class Base(DeclarativeBase):
    __abstract__ = True


# Create the table definition
class Images(Base):
    __tablename__ = "images"
    VECTOR_LENGTH = 512

    # primary key
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    # image path - we will use it to store the path to the image file, after similarity search we can use it to retrieve the image and display it
    image_path: Mapped[str] = mapped_column(String(256))
    # image embedding - we will store the image embedding in this column, the image embedding is a list of 512 floats this is the output of the sentence transformer model
    image_embedding: Mapped[List[float]] = mapped_column(Vector(VECTOR_LENGTH))


# Engine + table creation
engine = create_engine(db_url)


def create_tables():
    Base.metadata.create_all(engine)


# Insert data
# reusable function to insert data into the table
def insert_image(engine: Engine, image_path: str, image_embedding: list[float]):
    with Session(engine) as session:
        # create the image object
        image = Images(image_path=image_path, image_embedding=image_embedding)
        # add the image object to the session
        session.add(image)
        # commit the transaction
        session.commit()


# insert some data into the table
def seed_test_data(engine: Engine, N: int = 100) -> None:
    for i in range(N):
        insert_image(
            engine,
            image_path=f"image_{i}.jpg",
            image_embedding=np.random.rand(Images.VECTOR_LENGTH).tolist(),
        )

# select first image from the table
def get_first_image(engine: Engine) -> Images | None:
    with Session(engine) as session:
        return session.query(Images).first()


# Note: pgvector exposes *distances*, not similarities (lower = more similar).
# To rank, sort ascending by `cosine_distance`. To filter by a similarity threshold,
# use `1 - cosine_distance > threshold`.
# order the K images by ascending cosine distance to the first image (smallest distance = most similar)

# Similarity search
# order the K images by ascending cosine distance to the first image (smallest distance = most similar)
def find_k_images(engine: Engine, k: int, original_image: Images) -> list[Images]:
    with Session(engine) as session:
        # execution_options={"prebuffer_rows": True} is used to prebuffer the rows, this is useful when we want to fetch the rows in chunks and return them after session is closed
        result = session.execute(
            select(Images)
            .order_by(Images.image_embedding.cosine_distance(original_image.image_embedding))
            .limit(k),
            execution_options={"prebuffer_rows": True}
        ).scalars().all()
        return result


# find images with similarity to the original above the threshold (similarity = 1 - cosine_distance)
def find_images_with_similarity_score_greater_than(engine: Engine, similarity_score: float, original_image: Images) -> list[Images]:
    with Session(engine) as session:
        result = session.execute(
            select(Images)
            .filter((1 - Images.image_embedding.cosine_distance(original_image.image_embedding)) > similarity_score),
            execution_options={"prebuffer_rows": True}
        ).scalars().all()
        return result


# Check if it's working 
def main() -> None:
    create_tables()
    seed_test_data(engine)
    image = get_first_image(engine)
    k = 10
    similar_images = find_k_images(engine, k, image)
    high_similarity = find_images_with_similarity_score_greater_than(
        engine, similarity_score=0.5, original_image=image
    )

    print(f"Obraz referencyjny: id={image.id}, path={image.image_path}")
    print(f"Top {k} najbliższych (cosine distance, rosnąco):")
    for rank, img in enumerate(similar_images, start=1):
        print(f"{rank}. id={img.id}, path={img.image_path}")
    print(f"Z podobieństwem > 0.5: {len(high_similarity)} wyników")


if __name__ == "__main__":
    main()