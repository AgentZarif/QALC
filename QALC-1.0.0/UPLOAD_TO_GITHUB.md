# Uploading QALC 1.0.0 to GitHub

This archive contains the complete QALC 1.0.0 repository tree. Extract it before publishing; GitHub does not turn an uploaded ZIP file into repository contents.

## Recommended route (Windows)

1. Create a **public, empty** GitHub repository named `QALC` under `AgentZarif`: https://github.com/new
2. Extract this ZIP. Open PowerShell in the extracted `QALC-1.0.0` folder.
3. Make sure Git is installed and configure your Git author identity once, if needed:

   ```powershell
   git config --global user.name "Your Name"
   git config --global user.email "you@example.com"
   ```

4. Run the included publisher:

   ```powershell
   .\publish_to_github.ps1
   ```

The script commits the repository to `main`, pushes it to `https://github.com/AgentZarif/QALC`, and creates/pushes the `v1.0.0` tag. It refuses to replace a different existing `origin` remote. The GitHub repository must be empty for the initial push.

## Important

- Do not upload this ZIP as a single file and expect GitHub to unpack it. Extract it first.
- Do not add a README, license, or `.gitignore` when creating the GitHub repository; they are already included.
- GitHub Actions is configured for Python 3.10–3.13. Its hosted matrix will start running after the push.
