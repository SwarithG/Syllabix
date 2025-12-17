from qdrant_client import QdrantClient, models

# 1. Connect to your local Qdrant instance (default ports)
# If using a local file path for storage instead of a server, use:
# client = QdrantClient(path="/path/to/qdrant_storage")
client = QdrantClient(url="http://localhost:6333") 

collection_name = "syllabus"

# 2. Delete the collection if it exists
print(f"Deleting collection '{collection_name}' if it exists...")
try:
    client.delete_collection(collection_name=collection_name)
    print(f"Collection '{collection_name}' deleted.")
except Exception as e:
    print(f"Collection '{collection_name}' did not exist or an error occurred: {e}")

# 3. Recreate the empty collection with the desired configuration
# You need to specify vector parameters, e.g., size and distance metric
# Replace with your specific configuration
print(f"Recreating collection '{collection_name}'...")
client.create_collection(
    collection_name=collection_name,
    vectors_config=models.VectorParams(size=768, distance=models.Distance.COSINE),
)
print(f"Collection '{collection_name}' created empty.")
