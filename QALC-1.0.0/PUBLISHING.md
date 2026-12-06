# Publishing QALC 1.0.0 to GitHub

The source archive is prepared for the public repository `AgentZarif/QALC`.

1. Create an **empty public repository** at <https://github.com/new> named `QALC`. Do not initialize it with a README, license, or `.gitignore`; those files are already included here.
2. Extract the source archive and open a terminal in this project directory.
3. Confirm Git is installed and your Git author identity is configured (`git config --global user.name` and `git config --global user.email`).
4. On Windows PowerShell, run:

   ```powershell
   .\publish_to_github.ps1
   ```

   On macOS/Linux, run the equivalent commands:

   ```bash
   git init --initial-branch=main
   git add --all
   git commit -m "Release QALC 1.0.0"
   git remote add origin https://github.com/AgentZarif/QALC.git
   git push --set-upstream origin main
   git tag -a v1.0.0 -m "QALC 1.0.0"
   git push origin v1.0.0
   ```

The remote repository must be empty before the first push. The workflow creates one truthful initial snapshot commit dated at publication time; it does not invent historical commit dates or intermediate development commits. Hosted GitHub Actions then runs the configured Python 3.10–3.13 test matrix.
