# Installation Guide

## Prerequisites

Before installing MetaAgent, ensure you have:

- **Python 3.8 or higher**
- **Docker** (for Qdrant vector database)
- **Git** (for cloning the repository)
- **OpenAI API key** (optional - system works with mock LLM for testing)

## Step-by-Step Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/Metaprompting-mrtalearning.git
cd Metaprompting-mrtalearning
```

### 2. Set Up Python Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up Qdrant Vector Database

#### Option A: Using Docker (Recommended)
```bash
# Start Qdrant container with persistent storage
docker run -p 6333:6333 -p 6334:6334 \
  -v $(pwd)/qdrant_data:/qdrant/storage:z \
  qdrant/qdrant
```

#### Option B: Using Docker Compose
```bash
# If you prefer docker-compose
docker-compose up -d qdrant
```

### 5. Configure Environment Variables

#### Option A: Using .env file (Recommended)
```bash
# Copy example file
cp .env.example .env

# Edit .env file with your API key
echo "OPENAI_API_KEY=your-actual-api-key-here" > .env
```

#### Option B: Export environment variable
```bash
export OPENAI_API_KEY="your-actual-api-key-here"
```

### 6. Verify Installation

```bash
# Test with mock LLM (no API key required)
python example.py

# Test interactive chat
python interactive_chat.py
```

## Configuration Options

### OpenAI API Key

- **With API Key**: Full functionality with real OpenAI models
- **Without API Key**: Works with mock LLM for testing and development

### Docker Configuration

The system requires Qdrant running on port 6333. The Docker command above:
- Maps port 6333 for HTTP API
- Maps port 6334 for gRPC API  
- Creates persistent storage in `./qdrant_data/`

### Memory Configuration

Default settings in `meta_agent/hybrid_memory.py`:
- **Working memory size**: 100 strategies
- **Embedding dimensions**: Auto-detected (128 for mock, 1536 for OpenAI)
- **Collection name**: "meta_prompts"

## Troubleshooting

### Common Issues

#### "docker: command not found"
```bash
# Install Docker following official guide
# https://docs.docker.com/get-docker/
```

#### "No module named 'qdrant_client'"
```bash
# Make sure virtual environment is activated
source venv/bin/activate
pip install -r requirements.txt
```

#### "Connection refused" to Qdrant
```bash
# Check if Qdrant container is running
docker ps

# Restart Qdrant if needed
docker restart <container-id>
```

#### "Wrong input: Vector dimension error"
```bash
# Delete existing collection to reset dimensions
python -c "
from qdrant_client import QdrantClient
client = QdrantClient('localhost', port=6333)
client.delete_collection('meta_prompts')
"
```

### System Requirements

**Minimum:**
- 4GB RAM
- 1GB free disk space
- Internet connection (for OpenAI API)

**Recommended:**
- 8GB RAM
- 5GB free disk space
- SSD storage for better vector database performance

## Development Setup

For contributors and developers:

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install

# Run tests
python -m pytest tests/

# Run linting
flake8 meta_agent/ interactive_chat.py
```

## Next Steps

After installation:

1. **Start with mock LLM**: Run `python interactive_chat.py` to explore the system
2. **Add OpenAI key**: Configure real API key for full functionality  
3. **Read documentation**: Check `WORKFLOW_SISTEMA.md` for detailed system explanation
4. **Experiment**: Try different questions and see how the system learns

## Getting Help

- **GitHub Issues**: Report bugs and ask questions
- **Documentation**: Read `WORKFLOW_SISTEMA.md` for detailed explanations
- **Discord/Discussions**: Join community discussions (if available)

---

**Note**: This is an experimental system. If you encounter issues, please report them via GitHub Issues with detailed error messages and system information.