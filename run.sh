#!/bin/bash
# CardioSentinel - Complete Workflow Script

set -e

echo "================================"
echo "🏥 CardioSentinel Setup & Run"
echo "================================"
echo ""

# Step 1: Check Python
echo "✓ Checking Python..."
python --version

# Step 2: Install dependencies
echo ""
echo "📦 Installing dependencies..."
pip install -r requirements.txt -q

# Step 3: Run setup
echo ""
echo "⚙️  Running setup..."
python setup.py

# Step 4: Train model (optional)
echo ""
read -p "Train model now? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo ""
    echo "🤖 Training model..."
    python train.py
fi

# Step 5: Run server
echo ""
read -p "Start web server? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo ""
    echo "🌐 Starting Flask server..."
    echo "📍 Open browser: http://localhost:5000"
    python app.py
fi

echo ""
echo "✅ Complete!"
