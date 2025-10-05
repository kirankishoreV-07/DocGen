# 🚀 Vercel Deployment Guide

## Quick Deploy to Vercel

### Option 1: One-Click Deploy
[![Deploy with Vercel](https://vercel.com/button)](https://vercel.com/new/clone?repository-url=https://github.com/kirankishoreV-07/DocGen)

### Option 2: Manual Deployment

1. **Install Vercel CLI**
   ```bash
   npm install -g vercel
   ```

2. **Login to Vercel**
   ```bash
   vercel login
   ```

3. **Deploy from project directory**
   ```bash
   cd /path/to/api-doc-generator
   vercel
   ```

4. **Follow the prompts:**
   - Set up and deploy? **Y**
   - Which scope? Select your account
   - Link to existing project? **N**
   - Project name: `api-doc-generator` or your preference
   - Directory: **./** (root directory)

## What's Deployed

### 🌐 Demo Version Features
- ✅ Beautiful web interface
- ✅ File upload functionality
- ✅ Basic AST parsing
- ✅ Mock documentation generation
- ✅ Responsive design

### ⚠️ Limitations on Vercel
- ❌ No AI/LLM processing (requires local models)
- ❌ No semantic embeddings (too large for serverless)
- ❌ No FAISS vector search
- ❌ Basic parsing only

### 🔧 Architecture Changes for Vercel
- **Simplified App**: `vercel_app.py` instead of full `app.py`
- **Lightweight Requirements**: Only Flask and essential packages
- **Mock Generator**: Demonstrates UI without heavy ML dependencies
- **Static Templates**: Same beautiful interface, demo functionality

## Environment Variables (Optional)

You can set these in Vercel dashboard:
```
FLASK_ENV=production
MAX_FILE_SIZE=5242880
```

## Custom Domain (Optional)

1. **In Vercel Dashboard:**
   - Go to your project settings
   - Add your custom domain
   - Configure DNS records

2. **Example Custom Domain:**
   - `docs.yourdomain.com`
   - `api-generator.yourdomain.com`

## Monitoring & Analytics

Vercel provides built-in:
- **Performance monitoring**
- **Error tracking** 
- **Usage analytics**
- **Function logs**

## Local Development vs Vercel

| Feature | Local | Vercel Demo |
|---------|-------|-------------|
| **Web Interface** | ✅ Full | ✅ Full |
| **File Upload** | ✅ Full | ✅ Basic |
| **AI Processing** | ✅ StarCoder2-3B | ❌ Mock only |
| **Embeddings** | ✅ BGE-small | ❌ Not available |
| **Context Retrieval** | ✅ FAISS | ❌ Not available |
| **Quality Metrics** | ✅ Full | ❌ Mock only |
| **File Size Limit** | 16MB+ | 5MB |
| **Processing Time** | 7s per function | Instant (mock) |

## Troubleshooting

### Common Issues

1. **Build Fails**
   ```bash
   # Check requirements.txt in web_app/
   # Ensure no heavy dependencies
   ```

2. **Function Timeout**
   ```bash
   # Vercel has 10s timeout for hobby plan
   # 30s for pro plan
   ```

3. **Memory Limit**
   ```bash
   # Serverless functions have memory limits
   # Keep dependencies minimal
   ```

### Debug Locally
```bash
cd web_app
python vercel_app.py
# Test at http://localhost:5001
```

## Upgrade to Full Version

For production use with full AI capabilities:

1. **Clone the repository**
2. **Install full requirements**
3. **Set up local models (Ollama + StarCoder2-3B)**
4. **Deploy on VPS/cloud server**

## Support

- 📧 **Issues**: [GitHub Issues](https://github.com/kirankishoreV-07/DocGen/issues)
- 📖 **Documentation**: [Repository README](https://github.com/kirankishoreV-07/DocGen)
- 🌐 **Live Demo**: Your Vercel URL after deployment

---

**🎯 Result**: Beautiful demo showcasing the interface and basic functionality, perfect for presentations and user feedback!
