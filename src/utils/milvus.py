from pymilvus import connections, utility, FieldSchema, CollectionSchema, DataType, Collection
import requests
import numpy as np
from io import BytesIO

clip_api_url = "http://192.168.100.141:1415"

class MilvusSearch:
    def __init__(self):
        # Temporary Milvus connection details
        self.MILVUS_HOST = "localhost"
        self.MILVUS_PORT = "19530"
        self.COLLECTION_NAME = "fotowa_ph_images"
        self.BATCH_SIZE = 1000

        print(f"Connecting to Milvus at {self.MILVUS_HOST}:{self.MILVUS_PORT}...")
        connections.connect("default", host=self.MILVUS_HOST, port=self.MILVUS_PORT)
        print("Connected to Milvus.")
        
        if utility.has_collection(self.COLLECTION_NAME):
            self.collection = Collection(name=self.COLLECTION_NAME)
            print(f"Loading collection '{self.COLLECTION_NAME}'...")
            self.collection.load()
            print("Collection loaded.")
        else:
            self.collection = None
            print(f"Warning: Collection '{self.COLLECTION_NAME}' does not exist.")

    def encode_text(self, text):
        response = requests.post(f"{clip_api_url}/encode/text", json={"text": text})
        response.raise_for_status()  # Raise an exception for bad status codes
        result = response.json()
        if "embedding" not in result:
            raise ValueError(f"API response missing 'embedding' key. Response: {result}")
        return result["embedding"]

    def get_vectors_by_ids(self, ids: list):
        if not self.collection:
            raise ValueError("Milvus collection is not available.")
        
        if not ids:
            return {}

        # Milvus expects a string list for the 'in' operator
        ids_str = ", ".join(map(str, ids))
        results = self.collection.query(
            expr=f"id in [{ids_str}]",
            output_fields=["id", "vector"]
        )
        
        return {res["id"]: res["vector"] for res in results}

    def encode_image(self, image):
        # For BytesIO objects, provide a filename for proper multipart encoding
        if isinstance(image, BytesIO):
            image.seek(0)  # Reset stream position to the beginning before reading
            files = {"file": ("image.png", image, "image/png")}
        else:
            files = {"file": image}
        response = requests.post(f"{clip_api_url}/encode/image", files=files)
        response.raise_for_status()  # Raise an exception for bad status codes
        result = response.json()
        if "embedding" not in result:
            raise ValueError(f"API response missing 'embedding' key. Response: {result}")
        return result["embedding"]

    def text_search(self, query_semantic, top_k=10, genre=None):
        if not self.collection:
            raise ValueError("Milvus collection is not available.")

        text_vector = self.encode_text(query_semantic)
        
        search_params = {
            "metric_type": "COSINE",
            "params": {"nprobe": 10},
        }
        
        expr = None
        if genre and genre != "All":
            expr = f"genre == '{genre}'"
            
        results = self.collection.search(
            data=[text_vector],
            anns_field="vector",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=["id"]
        )
        return results

    def image_search(self, image_content, top_k=10, genre=None):
        if not self.collection:
            raise ValueError("Milvus collection is not available.")
            
        image_vector = self.encode_image(image_content)

        search_params = {
            "metric_type": "COSINE",
            "params": {"nprobe": 10},
        }
        
        expr = None
        if genre and genre != "All":
            expr = f"genre == '{genre}'"
            
        results = self.collection.search(
            data=[image_vector],
            anns_field="vector",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=["id"]
        )
        return results

    def hybrid_search(self, query_semantic, image_content, top_k=10, genre=None, expr=None):
        if not self.collection:
            raise ValueError("Milvus collection is not available.")

        text_vector = self.encode_text(query_semantic)
        image_vector = self.encode_image(image_content)

        search_params = {
            "metric_type": "COSINE",
            "params": {"nprobe": 10},
        }

        # Build the expression
        expressions = []
        if genre and genre != "All":
            expressions.append(f"genre == '{genre}'")
        if expr:
            expressions.append(expr)
        
        final_expr = " and ".join(expressions) if expressions else None

        # Combine text vector and image vector with weighted sum to keep the same dimension
        # Both vectors should have the same dimension (from CLIP embeddings)
        text_vector = np.array(text_vector)
        image_vector = np.array(image_vector)
        combined_vector = text_vector * 0.1 + image_vector * 0.9

        results = self.collection.search(
            data=[combined_vector],
            anns_field="vector",
            param=search_params,
            limit=top_k,
            expr=final_expr,
            output_fields=["id"]
        )
        return results

    def create_collection(self, collection_name, dim):
        """Creates a Milvus collection if it does not exist."""
        if utility.has_collection(collection_name):
            print(f"Collection '{collection_name}' already exists.")
            return Collection(collection_name)

        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="genre", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dim)
        ]
        schema = CollectionSchema(fields, "Fotowa photographer images")
        collection = Collection(collection_name, schema)
        print(f"Collection '{collection_name}' created.")
        return collection

    def create_index(self, collection):
        """Creates an index on the vector field if it does not exist."""
        if len(collection.indexes) == 0:
            index_params = {
                "metric_type": "COSINE",
                "index_type": "IVF_PQ",
                "params": {"nlist": 1024, "m": 16, "nbits": 8}
            }
            collection.create_index(field_name="vector", index_params=index_params)
            print("Index created on 'vector' field.")
        else:
            print("Index already exists.")



if __name__ == "__main__":
    milvus_search = MilvusSearch()
    results = milvus_search.text_search("cat")
    print(results)