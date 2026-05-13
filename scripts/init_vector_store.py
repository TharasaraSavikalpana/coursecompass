import sys
import os

# Add project root to path
sys.path.append(os.getcwd())

from recommender.utils import load_courses
from utils.vector_store import VectorStore

def main():
    print("Initializing Vector Store...")
    courses = load_courses()
    vs = VectorStore()
    vs.build_index(courses)
    print("Vector Store initialized successfully!")

if __name__ == "__main__":
    main()
