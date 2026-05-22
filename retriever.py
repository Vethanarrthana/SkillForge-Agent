import os
import chromadb
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

CHROMA_PATH = os.path.join(os.getcwd(), "chroma_db")

class ResumeRetriever:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        print(f"ChromaDB initialized at {CHROMA_PATH}")
        print(f"Loading SentenceTransformer model '{model_name}'...")
        self.embed_model = SentenceTransformer(model_name)
        print("SentenceTransformer loaded successfully.")
        
    def parse_pdf(self, file_path):
        """Extract text from the uploaded PDF resume file."""
        if not file_path or not os.path.exists(file_path):
            print(f"Invalid file path for PDF: {file_path}")
            return ""
        try:
            reader = PdfReader(file_path)
            text = ""
            for i, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            extracted = text.strip()
            print(f"Extracted {len(extracted)} characters from PDF resume.")
            return extracted
        except Exception as e:
            print(f"Error parsing PDF {file_path}: {e}")
            return ""

    def index_resume(self, text, session_id):
        """Chunk the resume text and index it into a unique session collection."""
        if not text:
            print("No text content provided to index.")
            return False
            
        try:
            collection_name = f"resume_{session_id}"
            
            # Clean existing collection for this session
            try:
                self.chroma_client.delete_collection(name=collection_name)
                print(f"Deleted existing Chroma collection: {collection_name}")
            except Exception:
                pass
                
            collection = self.chroma_client.create_collection(name=collection_name)
            
            # Split text using RecursiveCharacterTextSplitter
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=80,
                length_function=len
            )
            chunks = text_splitter.split_text(text)
            
            if not chunks:
                print("Text splitter yielded zero chunks.")
                return False
                
            print(f"Split resume into {len(chunks)} chunks. Indexing into vector database...")
            
            # Embed chunks
            embeddings = [self.embed_model.encode(chunk).tolist() for chunk in chunks]
            ids = [f"chunk_{i}" for i in range(len(chunks))]
            metadatas = [{"source": "resume", "session": session_id} for _ in chunks]
            
            collection.add(
                documents=chunks,
                embeddings=embeddings,
                ids=ids,
                metadatas=metadatas
            )
            print(f"Successfully indexed resume collection: {collection_name}")
            return True
        except Exception as e:
            print(f"Error indexing resume: {e}")
            return False

    def retrieve_context(self, query, session_id, top_k=3):
        """Search ChromaDB for the most relevant resume sections related to a query."""
        try:
            collection_name = f"resume_{session_id}"
            try:
                collection = self.chroma_client.get_collection(name=collection_name)
            except Exception:
                # No collection exists for this session (resume not uploaded)
                return []
                
            query_embedding = self.embed_model.encode(query).tolist()
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )
            
            if results and 'documents' in results and results['documents']:
                documents = results['documents'][0]
                print(f"Retrieved {len(documents)} context chunks for query: '{query}'")
                return documents
            return []
        except Exception as e:
            print(f"Error retrieving context from ChromaDB: {e}")
            return []
