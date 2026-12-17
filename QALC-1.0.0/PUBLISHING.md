# Publishing a QALC release

This repository already exists at https://github.com/AgentZarif/QALC. These steps are for publishing a prepared release from an existing clone; they are not for initializing a new repository.

1. Pull the intended release commit and verify the working tree is clean:
   \`\`\`bash
   git switch main
   git pull --ff-only origin main
   git status --short
   \`\`\`
2. Confirm that VERSION, pyproject.toml, the CLI version, and CITATION.cff agree. Build and test the exact source:
   \`\`\`bash
   python -m pip install --upgrade build
   python -m build --sdist --wheel
   python test_qalc.py
   \`\`\`
3. After the release commit's GitHub Actions workflow passes, create and push the annotated tag:
   \`\`\`bash
   VERSION="$(cat VERSION)"
   git tag -a "v$VERSION" -m "QALC $VERSION"
   git push origin "v$VERSION"
   \`\`\`
   On Windows PowerShell, use:
   \`\`\`powershell
   $version = (Get-Content -Raw VERSION).Trim()
   git tag -a "v$version" -m "QALC $version"
   git push origin "v$version"
   \`\`\`
4. Create the GitHub release from that tag and attach the verified wheel and source archive from dist/.

The helper script publish_to_github.ps1 reads the version from VERSION, checks that it matches pyproject.toml, refuses to overwrite a tag pointing at another commit, and pushes the current main and version tag. Review its actions before running it.
