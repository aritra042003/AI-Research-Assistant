# ==========================================
# AI Research Assistant using Gemini + LangChain + Gradio
# ==========================================
import os
import gradio as gr
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA
from tavily import TavilyClient

# Initialize Gemini LLM
genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

# Initialize embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Initialize Tavily for live web search
tavily = TavilyClient(api_key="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")

# Create/Load Vector Store (for PDF embeddings)
vector_dir = "chroma_db"
os.makedirs(vector_dir, exist_ok=True)

def process_pdf(pdf_file):
    """Load, split, and embed PDF content."""
    loader = PyPDFLoader(pdf_file.name)
    pages = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(pages)
    vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory=vector_dir)
    vectorstore.persist()
    return "✅ PDF processed and added to knowledge base!"

def research_agent(topic):
    """Perform web research + PDF knowledge retrieval + summarization."""
    # 1. Live Web Search
    web_results = tavily.search(topic, max_results=3)
    web_summary = "\n".join([r["content"] for r in web_results["results"]])

    # 2. Retrieve from local PDFs (if any)
    try:
        vectorstore = Chroma(persist_directory=vector_dir, embedding_function=embeddings)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        qa_chain = RetrievalQA.from_chain_type(llm, retriever=retriever)
        pdf_summary = qa_chain.run(f"Summarize key points about: {topic}")
    except:
        pdf_summary = "No local PDF data found."

    # 3. Final Summary with Gemini
    final_prompt = f"""
    You are an AI Research Assistant.
    Combine insights from web and local PDFs on the topic: "{topic}".
    Output structured research notes with key points, summary, and references.
    ---
    WEB INSIGHTS:
    {web_summary}
    ---
    PDF INSIGHTS:
    {pdf_summary}
    """
    final_answer = llm.invoke(final_prompt)
    return final_answer.content

# 🎨 Gradio UI
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 🧠 AI Research Assistant\nUpload research papers (PDF) and enter a topic to generate summaries automatically.")
    
    with gr.Row():
        pdf_input = gr.File(label="📄 Upload Research Paper (PDF)")
        upload_btn = gr.Button("Process PDF")

    status = gr.Textbox(label="Status", interactive=False)

    with gr.Row():
        topic = gr.Textbox(label="Enter Research Topic or Question")
        submit = gr.Button("🔍 Generate Research Summary")

    output = gr.Markdown(label="Research Summary")


    upload_btn.click(process_pdf, inputs=pdf_input, outputs=status)
    submit.click(research_agent, inputs=topic, outputs=output)

demo.launch()
