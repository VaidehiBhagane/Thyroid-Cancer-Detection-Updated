# Deploying to Streamlit Cloud

## Prerequisites

1. **GitHub Account** - Create one at [github.com](https://github.com)
2. **Streamlit Cloud Account** - Sign up at [share.streamlit.io](https://share.streamlit.io)
3. **Hugging Face Account** - For model hosting (if your model is private)

## Step-by-Step Deployment Guide

### 1. Prepare Your Repository

#### Create `.gitignore` file
```
venv/
__pycache__/
*.pyc
*.pyo
logs/
.env
*.log
.DS_Store
```

#### Create `packages.txt` (for system dependencies)
```
libgl1-mesa-glx
libglib2.0-0
```

#### Verify `requirements.txt`
Make sure it contains all dependencies. Current file should have:
```
streamlit
tensorflow
pillow
numpy
huggingface-hub
opencv-python-headless
matplotlib
python-docx
fastapi
uvicorn
python-multipart
jinja2
```

### 2. Push to GitHub

```bash
# Initialize git (if not already done)
git init

# Add all files
git add .

# Commit
git commit -m "Initial commit for Streamlit deployment"

# Create repository on GitHub (via web interface)
# Then link and push:
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git branch -M main
git push -u origin main
```

### 3. Configure Secrets (for Hugging Face)

If your model repository is private, you'll need to add your Hugging Face token:

1. Go to [Hugging Face Settings](https://huggingface.co/settings/tokens)
2. Create a new token (Read access is sufficient)
3. Copy the token

### 4. Deploy on Streamlit Cloud

1. **Go to Streamlit Cloud**
   - Visit [share.streamlit.io](https://share.streamlit.io)
   - Sign in with GitHub

2. **Create New App**
   - Click "New app"
   - Select your repository
   - Choose branch: `main`
   - Main file path: `app_streamlit.py`

3. **Add Secrets** (if needed)
   - Click "Advanced settings"
   - Add secrets in TOML format:
   ```toml
   HF_TOKEN = "your_huggingface_token_here"
   ```

4. **Deploy**
   - Click "Deploy!"
   - Wait for deployment (usually 2-5 minutes)

### 5. Post-Deployment

Your app will be available at:
```
https://YOUR_APP_NAME.streamlit.app
```

## Troubleshooting

### Common Issues

**1. Module Import Errors**
- Ensure all dependencies are in `requirements.txt`
- Check that file paths are correct

**2. Model Loading Fails**
- Verify Hugging Face token is set correctly
- Check model repository permissions

**3. Memory Issues**
- Streamlit Cloud has memory limits
- Consider using a smaller model or optimizing

**4. OpenCV Issues**
- Use `opencv-python-headless` instead of `opencv-python`

## Environment Variables

If you need to set environment variables, add them in Streamlit Cloud secrets:

```toml
[secrets]
HF_TOKEN = "your_token"
REPO_ID = "your_repo_id"
MODEL_FILENAME = "your_model.h5"
```

Then access in code:
```python
import streamlit as st
token = st.secrets["HF_TOKEN"]
```

## Updating Your App

To update your deployed app:

```bash
git add .
git commit -m "Update description"
git push
```

Streamlit Cloud will automatically redeploy when it detects changes to your repository.

## Monitoring

- View logs in Streamlit Cloud dashboard
- Check app status and resource usage
- Monitor deployment history

## Additional Resources

- [Streamlit Cloud Documentation](https://docs.streamlit.io/streamlit-community-cloud)
- [Deployment Tutorial](https://docs.streamlit.io/streamlit-community-cloud/get-started)
- [Managing Secrets](https://docs.streamlit.io/streamlit-community-cloud/get-started/deploy-an-app/connect-to-data-sources/secrets-management)
