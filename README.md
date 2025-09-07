# Discovering Python and AI

This repository is a learning space for exploring **Python**, **Artificial Intelligence (AI)**, and **Cloud-based AI development**.  
It covers everything from foundational AI concepts to hands-on development with **Azure AI Foundry**, **RAG solutions**, **AI agents**, and modern frameworks like **LangChain**, **Semantic Kernel**, and **AutoGen**.

---

## 🌐 AI Ecosystem

### Popular AI Models & Providers
- **OpenAI ChatGPT**
- **Google Gemini**
- **Meta Llama**
- **Anthropic Claude Sonnet**
- **Perplexity Sonar**
- **Hugging Face / DeepSeek**
- **NVIDIA Nemotron**

### Research & Discovery
- [There’s an AI For That](https://theresanaiforthat.com)
- [Futurepedia](https://futurepedia.io)
- [Product Hunt](https://producthunt.com)
- [LMSYS.org Leaderboard](https://lmsys.org)

---

## 🛠️ AI Frameworks & Tooling
- **Microsoft AutoGen** – agentic AI framework
- **LangChain** – orchestration for LLM apps
- **CrewAI** – multi-agent collaboration
- **Semantic Kernel** – lightweight orchestration & plugins
- **Model Context Protocol (MCP)** – tool integration standard

---

## ☁️ Azure AI Services

### Core AI Capabilities
- Generative AI
- Agents
- Computer Vision
- Speech
- Natural Language Processing
- Information Extraction
- Decision Support

### Azure AI Services
- Azure OpenAI
- Azure AI Vision
- Azure AI Speech
- Azure AI Language
- Azure AI Translator
- Azure AI Face
- Azure AI Custom Vision
- Azure AI Document Intelligence
- Azure AI Content Understanding
- Azure AI Search

### Hosting & Infrastructure
- **Azure Container Apps (ACA)** – serverless containers
- **Azure App Service (Linux)** – semi-managed web hosting
- **Azure Kubernetes Service (AKS)** – full control
- **Azure Functions** – lightweight serverless

---

## 🤖 AI Agents

### Concepts
AI Agents combine **generative AI models**, **contextual data**, and **tools** to automate tasks.

### Development Options
- **Azure AI Foundry Agent Service** – enterprise-grade managed agents
- **Semantic Kernel Agent Framework** – multi-agent orchestration
- **Microsoft 365 Agents SDK** – channel delivery (Teams, Slack, Messenger)
- **Copilot Studio** – low-code/no-code agent builder

### Agent Elements
- **Model** – deployed LLM (e.g., GPT, Llama, Mistral)
- **Knowledge** – contextual data sources (Azure AI Search, Bing, custom docs)
- **Tools** – functions (code interpreter, Azure Functions, custom APIs)
- **Thread** – conversation state with history and assets

---

## 📚 Retrieval Augmented Generation (RAG)

### Workflow
1. **User Query** – input question
2. **Search Data** – vector/semantic search on indexed documents
3. **Augment Prompt** – add retrieved context
4. **Generate Response** – grounded output from the LLM

### Search Types
- Keyword
- Semantic
- Vector (embeddings)
- Hybrid (combination)

### Tools
- **Azure AI Search** (vector & hybrid indexing)
- **Databricks + Mosaic AI Vector Search**
- **Prompt Flow** – orchestrating RAG pipelines

---

## 🔬 Model Training & Fine-Tuning

- **Prompt Engineering** – improving results by careful prompt design
- **Fine-tuning** – retrain base models with domain-specific datasets
- **Embeddings** – represent semantic meaning for similarity search
- **Evaluation** – BLEU, ROUGE, METEOR, F1, coherence, fluency, groundedness

---

## 🛡️ Responsible AI

- Identify & mitigate harms
- Layered safety: Model → Safety System → Grounding → UX
- Red teaming for harmful content detection
- Transparency and user feedback loops
- Azure AI Content Safety integration

---

## 🗄️ Data & Storage

- **Azure Cosmos DB** – NoSQL, Graph, MongoDB API
- **Azure SQL Database** – relational
- **Azure Blob Storage** – unstructured
- **Data Lake Gen2 / OneLake (Fabric)** – analytics-ready storage
- **Delta Lake / Databricks DLT** – optimized big data pipelines

---

## 📊 Data Engineering & ML

- **Microsoft Fabric** – unified analytics platform (Dataflows, Pipelines, OneLake)
- **Databricks** – Spark-powered data science & ML
- **Delta Live Tables** – declarative ETL pipelines
- **EDA (Exploratory Data Analysis)** – correlation, PCA, handling missing data
- **ML Models** – classification, regression, clustering, forecasting

---

## 🎤 Multimodal AI

- **Azure AI Speech** – speech-to-text, text-to-speech, translation
- **Multimodal Models** – GPT-4o, Phi-4-multimodal-instruct
- **SSML** – markup for advanced speech synthesis

---

## 📦 Development Environment

### Python Setup
```bash
python -m venv .venv
source .venv/bin/activate   # Linux/Mac
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

### Azure CLI & Dev Tools
- [Azure CLI](https://learn.microsoft.com/en-au/cli/azure/)
- [AZD – Azure Developer CLI](https://learn.microsoft.com/en-au/azure/developer/azure-developer-cli/overview)

---

## 📌 Learning Resources

- [Azure AI Foundry](https://ai.azure.com)  
- [RAG with Databricks](https://learn.microsoft.com/en-au/training/modules/retrieval-augmented-generation-azure-databricks)  
- [AI Agents Fundamentals](https://learn.microsoft.com/en-au/training/modules/ai-agent-fundamentals/)  
- [Semantic Kernel Framework](https://learn.microsoft.com/en-us/semantic-kernel/frameworks/agent/?pivots=programming-language-python)  
- [AutoGen Framework](https://microsoft.github.io/autogen/stable/index.html)  
- [Azure AI Projects SDK](https://pypi.org/project/azure-ai-projects/)  

---

## 📝 Notes

- **Temperature** → controls creativity in generation  
- **MCP** → enables agent-to-tool integration  
- **Evaluation Metrics** → BLEU, ROUGE, METEOR, F1, groundedness, coherence, fluency  
- **GenAIOps** → modern ops for generative AI, shifting from MLOps focus on models to AI-driven content generation  

---

## 🔗 Useful Links
- [There’s an AI For That](https://theresanaiforthat.com)  
- [Futurepedia](https://futurepedia.io)  
- [Product Hunt](https://producthunt.com)  
- [LMSYS Leaderboard](https://lmsys.org)  

---

## 🎯 Project Goal

This repository is not a production app — it’s a **sandbox for exploration**.  
It combines **Python experiments**, **AI frameworks**, and **Azure AI cloud services** to understand the next generation of **Generative AI**, **RAG**, and **AI Agents**.

---
