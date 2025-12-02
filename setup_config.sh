#!/bin/bash
echo "🚀 Setting up Cohere-based HR Assistant"

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install cohere mcp aiohttp pydantic python-dotenv

# Create project structure
mkdir -p server/client database

# Create .env file
cat > .env << 'EOF'
# Get your Cohere API key from: https://dashboard.cohere.com/
COHERE_API_KEY=your_cohere_api_key_here

# StaffGateway API (optional)
STAFFGATEWAY_API_KEY=your_staffgateway_key_here

# Application settings
DATABASE_PATH=hr_requests.db
EOF

echo "✅ Setup complete!"
echo "📝 1. Edit .env file with your Cohere API key"
echo "🚀 2. Run server: python server/main.py"
echo "💬 3. In another terminal: python client/cohere_client.py"