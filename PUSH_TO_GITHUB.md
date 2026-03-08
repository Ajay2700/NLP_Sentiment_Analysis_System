# Push to GitHub

Follow these steps to push this project to GitHub as **NLP_Sentiment_Analysis_System**.

## Step 1: Create the repository on GitHub

1. Go to [https://github.com/new](https://github.com/new)
2. Set **Repository name** to: `NLP_Sentiment_Analysis_System`
3. Add a description (optional): `Explainable NLP Sentiment Analysis System for Social Media`
4. Choose **Public**
5. **Do NOT** initialize with README, .gitignore, or license (we already have these)
6. Click **Create repository**

## Step 2: Add remote and push

In PowerShell, from the project root (`sentiment-analysis-ai`):

```powershell
# Replace YOUR_USERNAME with your GitHub username
git remote add origin https://github.com/YOUR_USERNAME/NLP_Sentiment_Analysis_System.git
git branch -M main
git push -u origin main
```

**Example** (replace `YOUR_USERNAME` with your GitHub username):

```powershell
git remote add origin https://github.com/YOUR_USERNAME/NLP_Sentiment_Analysis_System.git
git push -u origin main
```

## Step 3: Verify

Visit `https://github.com/YOUR_USERNAME/NLP_Sentiment_Analysis_System` to see your repo.

---

**Note:** If you use SSH instead of HTTPS:

```powershell
git remote add origin git@github.com:YOUR_USERNAME/NLP_Sentiment_Analysis_System.git
git push -u origin main
```
