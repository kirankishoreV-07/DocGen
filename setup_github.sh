#!/bin/bash

# GitHub Repository Setup Script for API Documentation Generator
# Run this script to create the GitHub repository and push your code

echo "🚀 Setting up GitHub Repository: api-documentation-generator"
echo "=================================================="

# Check if GitHub CLI is installed
if ! command -v gh &> /dev/null; then
    echo "❌ GitHub CLI (gh) is not installed."
    echo "   Please install it first:"
    echo "   - macOS: brew install gh"
    echo "   - Other: https://cli.github.com/"
    echo ""
    echo "📱 Alternative: Create repository manually at:"
    echo "   https://github.com/new"
    echo "   Repository name: api-documentation-generator"
    echo "   Description: AI-Powered API Documentation Generator using LLMs and semantic embeddings"
    echo "   Public repository"
    echo ""
    echo "Then run:"
    echo "   git push -u origin main"
    exit 1
fi

# Check if user is logged in to GitHub CLI
if ! gh auth status &> /dev/null; then
    echo "🔐 Please login to GitHub CLI first:"
    echo "   gh auth login"
    exit 1
fi

# Create the repository
echo "📁 Creating GitHub repository..."
gh repo create DocGen \
    --description "🚀 AI-Powered API Documentation Generator using LLMs and semantic embeddings for Python codebases" \
    --public \
    --source=. \
    --remote=origin \
    --push

if [ $? -eq 0 ]; then
    echo "✅ Repository created and code pushed successfully!"
    echo ""
    echo "🌐 Your repository is now available at:"
    echo "   https://github.com/kirankishoreV-07/DocGen"
    echo ""
    echo "🎯 Next steps:"
    echo "   1. Visit your repository on GitHub"
    echo "   2. Add topics/tags for better discoverability"
    echo "   3. Consider adding GitHub Actions for CI/CD"
    echo "   4. Share with the community!"
else
    echo "❌ Failed to create repository. Please try manual setup:"
    echo ""
    echo "📱 Manual steps:"
    echo "   1. Go to https://github.com/new"
    echo "   2. Repository name: api-documentation-generator"
    echo "   3. Description: AI-Powered API Documentation Generator using LLMs and semantic embeddings"
    echo "   4. Make it public"
    echo "   5. Don't initialize with README (we already have one)"
    echo "   6. Create repository"
    echo "   7. Run: git push -u origin main"
fi
