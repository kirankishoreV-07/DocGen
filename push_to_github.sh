#!/bin/bash

# Manual GitHub Repository Push Script
# Use this if you've already created the repository on GitHub manually

echo "📤 Pushing to GitHub Repository"
echo "================================"

# Check if we're in a git repository
if [ ! -d ".git" ]; then
    echo "❌ Not in a Git repository. Please run from project root."
    exit 1
fi

# Check if origin remote exists
if ! git remote get-url origin &> /dev/null; then
    echo "⚠️  No origin remote found. Adding GitHub remote..."
    git remote add origin https://github.com/kirankishoreV-07/DocGen.git
fi

# Push to GitHub
echo "🚀 Pushing code to GitHub..."
git push -u origin main

if [ $? -eq 0 ]; then
    echo "✅ Code pushed successfully!"
    echo ""
    echo "🌐 Repository URL:"
    echo "   https://github.com/kirankishoreV-07/DocGen"
    echo ""
    echo "📋 Repository features:"
    echo "   ✓ Complete source code"
    echo "   ✓ Web interface"
    echo "   ✓ CLI tools"
    echo "   ✓ Documentation"
    echo "   ✓ License (MIT)"
    echo "   ✓ Setup instructions"
else
    echo "❌ Push failed. Please check:"
    echo "   1. Repository exists on GitHub"
    echo "   2. You have push permissions"
    echo "   3. Remote URL is correct"
    echo ""
    echo "Current remote:"
    git remote -v
fi
