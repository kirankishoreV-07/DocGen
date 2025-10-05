#!/bin/bash

# Vercel Deployment Script for API Documentation Generator
echo "🚀 Deploying API Documentation Generator to Vercel"
echo "================================================="

# Check if Vercel CLI is installed
if ! command -v vercel &> /dev/null; then
    echo "❌ Vercel CLI not found. Installing..."
    npm install -g vercel
    
    if [ $? -ne 0 ]; then
        echo "❌ Failed to install Vercel CLI. Please install manually:"
        echo "   npm install -g vercel"
        exit 1
    fi
fi

# Check if user is logged in
echo "🔐 Checking Vercel authentication..."
if ! vercel whoami &> /dev/null; then
    echo "🔑 Please login to Vercel:"
    vercel login
    
    if [ $? -ne 0 ]; then
        echo "❌ Login failed. Please try again."
        exit 1
    fi
fi

# Deploy to Vercel
echo "🚀 Deploying to Vercel..."
vercel --prod

if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 Deployment Successful!"
    echo "========================="
    echo ""
    echo "✅ Your API Documentation Generator is now live!"
    echo ""
    echo "📋 What's deployed:"
    echo "   • Beautiful web interface"
    echo "   • File upload functionality" 
    echo "   • Basic Python parsing"
    echo "   • Demo documentation generation"
    echo ""
    echo "⚠️  Demo Limitations:"
    echo "   • No AI/LLM processing (requires local models)"
    echo "   • No semantic embeddings"
    echo "   • Basic parsing only"
    echo ""
    echo "🔗 Next Steps:"
    echo "   1. Test your deployed application"
    echo "   2. Share the URL with users"
    echo "   3. Monitor usage in Vercel dashboard"
    echo "   4. Consider custom domain setup"
    echo ""
    echo "📖 Full Documentation:"
    echo "   Local Installation: https://github.com/kirankishoreV-07/DocGen"
    echo "   Deployment Guide: ./VERCEL_DEPLOY.md"
    echo ""
    echo "🎯 Perfect for demos, presentations, and user feedback!"
else
    echo ""
    echo "❌ Deployment Failed"
    echo "==================="
    echo ""
    echo "Common solutions:"
    echo "   1. Check vercel.json configuration"
    echo "   2. Verify requirements.txt in web_app/"
    echo "   3. Ensure no large dependencies"
    echo "   4. Check function timeout limits"
    echo ""
    echo "📧 Need help? Create an issue:"
    echo "   https://github.com/kirankishoreV-07/DocGen/issues"
fi
